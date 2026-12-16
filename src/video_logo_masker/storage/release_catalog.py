"""Read-only approved release selection for runtime inference."""

import hashlib
import json
from pathlib import Path

from video_logo_masker.core.exceptions import ConfigurationError


def _release_id(value: str) -> bool:
    return len(value) == 25 and value[8] == "T" and value[15] == "Z" and value[16] == "-" and (
        all(char.isdigit() for char in value[:8] + value[9:15])
    ) and all(char in "0123456789abcdef" for char in value[17:])


def load_release(releases: Path, release_id: str | None = None) -> tuple[Path, dict]:
    """Select and hash-check an approved immutable release before export."""
    if release_id is None:
        candidates = sorted(p for p in releases.iterdir() if p.is_dir() and not p.name.startswith(".")
                            ) if releases.is_dir() else []
        if not candidates:
            raise ConfigurationError("No approved release; train, evaluate, and approve one before export")
        path = candidates[-1]
    else:
        if not _release_id(release_id):
            raise ConfigurationError("Invalid release ID")
        path = releases / release_id
    try:
        manifest = json.loads((path / "release.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigurationError(f"Cannot read approved release {path}: {exc}") from exc
    if manifest.get("format_version") != 1 or manifest.get("status") != "APPROVED" or (
        manifest.get("release_id") != path.name
    ):
        raise ConfigurationError("Release is not approved")
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ConfigurationError("Release manifest has no file hashes")
    for name, digest in files.items():
        artifact = path / name
        if not artifact.resolve().is_relative_to(path.resolve()) or not artifact.is_file():
            raise ConfigurationError(f"Release artifact missing or changed: {name}")
        with artifact.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != digest:
            raise ConfigurationError(f"Release artifact missing or changed: {name}")
    return path, manifest
