"""Provenance-preserving clean-logo catalog and tentative identity lookup."""

from __future__ import annotations

import csv
import hashlib
import io
import os
import sqlite3
import uuid
import zipfile
from pathlib import Path

from video_logo_masker.core.exceptions import ConfigurationError

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp"}
_SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
    id TEXT PRIMARY KEY, url TEXT NOT NULL, license_note TEXT NOT NULL,
    archive_sha256 TEXT NOT NULL, kind TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS assets (
    sha256 TEXT PRIMARY KEY, path TEXT NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS exemplars (
    source_id TEXT NOT NULL, original_name TEXT NOT NULL, identity TEXT NOT NULL,
    asset_sha256 TEXT NOT NULL, dhash TEXT NOT NULL,
    PRIMARY KEY (source_id, original_name),
    FOREIGN KEY (source_id) REFERENCES sources(id),
    FOREIGN KEY (asset_sha256) REFERENCES assets(sha256)
);
"""


def _hash_image(image) -> str:
    from PIL import Image

    rgba = image.convert("RGBA")
    background = Image.new("RGBA", rgba.size, "white")
    background.alpha_composite(rgba)
    values = list(background.convert("L").resize((9, 8), Image.Resampling.LANCZOS).get_flattened_data())
    bits = sum(int(values[row * 9 + col] > values[row * 9 + col + 1]) << (row * 8 + col)
               for row in range(8) for col in range(8))
    return f"{bits:016x}"


def import_kaggle_artwork(archive: Path, catalog: Path) -> dict[str, object]:
    """Import the fixed Kaggle CSV ZIP as identity exemplars, never mask evidence."""
    from PIL import Image, UnidentifiedImageError

    if not archive.is_file():
        raise ConfigurationError(f"Logo archive does not exist: {archive}")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    source_id = "popular-brand-logos-kaggle"
    catalog.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(catalog / "catalog.sqlite") as db:
        db.executescript(_SCHEMA)
        existing = db.execute("SELECT archive_sha256 FROM sources WHERE id=?", (source_id,)).fetchone()
        if existing:
            if existing[0] != digest:
                raise ConfigurationError("A different archive version is already registered")
            count = db.execute("SELECT count(*) FROM exemplars WHERE source_id=?", (source_id,)).fetchone()[0]
            return {"catalog": str(catalog), "source_id": source_id, "archive_sha256": digest,
                    "exemplars": count, "already_imported": True}
        try:
            bundle = zipfile.ZipFile(archive)
            rows = list(csv.DictReader(io.StringIO(bundle.read("LogoDatabase.csv").decode("utf-8-sig"))))
        except (OSError, KeyError, UnicodeError, zipfile.BadZipFile) as exc:
            raise ConfigurationError(f"Invalid Kaggle logo archive: {exc}") from exc
        named: dict[str, str] = {}
        ambiguous: set[str] = set()
        for row in rows:
            filename, identity = row.get("fileName", "").strip(), row.get("logoName", "").strip()
            if not filename or not identity:
                continue
            if filename in named and named[filename].casefold() != identity.casefold():
                ambiguous.add(filename)
            named[filename] = identity
        imported = skipped = 0
        db.execute("PRAGMA foreign_keys=ON")
        with bundle, db:
            db.execute("INSERT INTO sources VALUES (?,?,?,?,?)", (
                source_id,
                "https://www.kaggle.com/datasets/kkhandekar/popular-brand-logos-image-dataset",
                "Kaggle claims CC0; original artwork provenance requires review; academic research only",
                digest, "clean-logo-artwork",
            ))
            for member in bundle.infolist():
                path = Path(member.filename)
                if len(path.parts) != 2 or path.parts[0] != "Logos" or (
                    path.suffix.lower() not in _IMAGE_SUFFIXES or path.name in ambiguous
                    or path.name not in named or member.file_size > 20_000_000
                ):
                    skipped += 1
                    continue
                data = bundle.read(member)
                try:
                    with Image.open(io.BytesIO(data)) as image:
                        image.load()
                        if image.width < 4 or image.height < 4 or image.width * image.height > 40_000_000:
                            raise ValueError("image dimensions are out of range")
                        width, height, image_hash = image.width, image.height, _hash_image(image)
                except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError):
                    skipped += 1
                    continue
                asset_sha = hashlib.sha256(data).hexdigest()
                asset = db.execute("SELECT path FROM assets WHERE sha256=?", (asset_sha,)).fetchone()
                if asset is None:
                    relative = Path("assets") / asset_sha[:2] / f"{asset_sha}{path.suffix.lower()}"
                    destination = catalog / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
                    try:
                        temporary.write_bytes(data)
                        os.replace(temporary, destination)
                    finally:
                        temporary.unlink(missing_ok=True)
                    db.execute("INSERT INTO assets VALUES (?,?,?,?)",
                               (asset_sha, relative.as_posix(), width, height))
                db.execute("INSERT INTO exemplars VALUES (?,?,?,?,?)",
                           (source_id, path.name, named[path.name], asset_sha, image_hash))
                imported += 1
    return {"catalog": str(catalog), "source_id": source_id, "archive_sha256": digest,
            "exemplars": imported, "skipped": skipped, "ambiguous_names": len(ambiguous),
            "already_imported": False}


def suggest_identity(catalog: Path, image, *, limit: int = 3) -> list[dict[str, object]]:
    """Return uncalibrated visual hints; never use these to approve masking."""
    database = catalog / "catalog.sqlite"
    if not database.is_file():
        raise ConfigurationError(f"Logo identity catalog does not exist: {catalog}")
    probe = int(_hash_image(image), 16)
    best: dict[str, tuple[float, str]] = {}
    with sqlite3.connect(database) as db:
        for identity, fingerprint, source_id in db.execute(
            "SELECT identity,dhash,source_id FROM exemplars"
        ):
            similarity = 1 - (probe ^ int(fingerprint, 16)).bit_count() / 64
            if similarity > best.get(identity, (-1.0, ""))[0]:
                best[identity] = (similarity, source_id)
    return [{"identity": name, "visual_similarity": round(score, 4), "source_id": source}
            for name, (score, source) in sorted(best.items(), key=lambda row: row[1][0], reverse=True)[:limit]]
