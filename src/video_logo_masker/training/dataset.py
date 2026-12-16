"""Validate a one-class YOLO dataset and audit source-video leakage."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from video_logo_masker.core.exceptions import ConfigurationError
from video_logo_masker.training.artifacts import sha256_file

SPLITS = ("train", "val", "test")
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
TAGS = {"small", "transparent", "moving"}


@dataclass(frozen=True, slots=True)
class ImageRecord:
    image: str
    label: str
    split: str
    source_video: str
    logo_ids: tuple[str, ...] | None
    tags: tuple[str, ...]
    boxes: int
    image_sha256: str
    label_sha256: str


@dataclass(slots=True)
class Dataset:
    """Validated records and diagnostics for one dataset or unsplit corpus."""

    root: Path
    splits: tuple[str, ...]
    records: list[ImageRecord] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def require_valid(self) -> None:
        """Stop before model work or copying if validation found a problem."""
        if self.errors:
            raise ConfigurationError(f"Dataset validation failed ({len(self.errors)} errors): {self.errors[0]}")

    @property
    def fingerprint(self) -> str:
        """Hash the content, source identity, and split assignment of each record."""
        digest = hashlib.sha256()
        for record in self.records:
            digest.update(json.dumps(asdict(record), sort_keys=True).encode())
            digest.update(b"\n")
        return digest.hexdigest()

    def report(self) -> dict[str, object]:
        """Return counts, identity coverage, and validation errors."""
        return {
            "root": str(self.root), "valid": not self.errors, "errors": self.errors,
            "fingerprint": self.fingerprint if not self.errors else None,
            "splits": {
                split: {
                    "images": sum(entry.split == split for entry in self.records),
                    "boxes": sum(entry.boxes for entry in self.records if entry.split == split),
                    "source_videos": len({entry.source_video for entry in self.records if entry.split == split}),
                }
                for split in self.splits
            },
            "test_cohorts": {name: len(records) for name, records in self.cohorts("test").items()},
        }

    def cohorts(self, split: str) -> dict[str, list[ImageRecord]]:
        """Select tagged images and wholly unfamiliar positives for separate reports."""
        records = [entry for entry in self.records if entry.split == split]
        cohorts = {tag: [entry for entry in records if tag in entry.tags] for tag in sorted(TAGS)}
        train = [entry for entry in self.records if entry.split == "train" and entry.boxes]
        known_ids = {name for entry in train for name in (entry.logo_ids or ())}
        if train and all(entry.logo_ids is not None for entry in train):
            cohorts["unfamiliar"] = [
                entry for entry in records if entry.logo_ids and known_ids.isdisjoint(entry.logo_ids)
            ]
        return cohorts

    def yolo_config(self) -> dict[str, object]:
        """Construct explicit local paths for Ultralytics without download hooks."""
        return {"path": str(self.root), **{split: f"images/{split}" for split in SPLITS}, "names": {0: "logo"}}


def read_yaml(path: Path) -> dict:
    """Load one YAML mapping and give configuration errors a file location."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ConfigurationError(f"Cannot read {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigurationError(f"{path} must contain a YAML mapping")
    return data


def validate_labels(path: Path) -> int:
    """Validate normalized YOLO class-zero boxes and count unique rows."""
    rows = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        try:
            if len(parts) != 5 or parts[0] != "0":
                raise ValueError("expected 0 x_center y_center width height")
            x, y, width, height = map(float, parts[1:])
            if not all(math.isfinite(v) and 0 <= v <= 1 for v in (x, y, width, height)):
                raise ValueError("box values must be finite and normalized to [0, 1]")
            if width <= 0 or height <= 0:
                raise ValueError("box width and height must be positive")
            epsilon = 0.000001
            if min(x - width / 2, y - height / 2) < -epsilon or max(
                x + width / 2, y + height / 2
            ) > 1 + epsilon:
                raise ValueError("box extends outside the image")
            box = (x, y, width, height)
            if box in rows:
                raise ValueError("duplicate box")
            rows.add(box)
        except ValueError as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
    return len(rows)


def _metadata(path: Path) -> dict:
    def unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
        mapped: dict[str, object] = {}
        for key, value in pairs:
            if key in mapped:
                raise ValueError(f"duplicate source manifest key {key!r}")
            mapped[key] = value
        return mapped

    try:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_pairs)
    except (OSError, UnicodeError, ValueError) as exc:
        raise ConfigurationError(f"Cannot read source manifest {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigurationError(f"{path} must map relative image paths to source records")
    return data


def _source_record(record: object, boxes: int) -> tuple[str, tuple[str, ...] | None, tuple[str, ...]]:
    if not isinstance(record, dict) or not isinstance(source := record.get("source_video"), str) or not source.strip():
        raise ValueError("source manifest entry needs a nonempty source_video ID")
    logos = record.get("logo_ids")
    if logos is not None and (
        not isinstance(logos, list) or len(logos) != boxes
        or any(not isinstance(logo, str) or not logo.strip() for logo in logos)
    ):
        raise ValueError("logo_ids must contain one nonempty ID per annotation row")
    tags = record.get("tags", [])
    if not isinstance(tags, list) or any(not isinstance(tag, str) or tag not in TAGS for tag in tags):
        raise ValueError("tags must be drawn from small, transparent and moving")
    return source, None if logos is None else tuple(logos), tuple(sorted(set(tags)))


def inspect_images(root: Path, splits: tuple[str, ...]) -> Dataset:
    """Audit image/label pairing, decoding, content duplicates, and source membership."""
    root = root.resolve()
    try:
        from PIL import Image
    except ModuleNotFoundError as exc:
        raise ConfigurationError("Dataset tools require Pillow. Run uv sync --locked --extra dataset.") from exc

    dataset = Dataset(root, splits)
    metadata = _metadata(root / "sources.json")
    consumed: set[str] = set()
    pixel_hashes: dict[str, str] = {}
    video_splits: dict[str, str] = {}
    for split in splits:
        image_dir = root / "images" / ("" if split == "raw" else split)
        label_dir = root / "labels" / ("" if split == "raw" else split)
        pairs: set[Path] = set()
        images = sorted(path for path in image_dir.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)
        if not images:
            dataset.errors.append(f"No images in {image_dir}")
        for image in images:
            relative = image.relative_to(root).as_posix()
            consumed.add(relative)
            label = label_dir / image.relative_to(image_dir).with_suffix(".txt")
            if label in pairs:
                dataset.errors.append(f"Multiple images share label {label}")
                continue
            pairs.add(label)
            try:
                if not image.is_file() or not image.resolve().is_relative_to(root):
                    raise ValueError("image must be a regular file within the dataset root")
                if not label.is_file() or not label.resolve().is_relative_to(root):
                    raise ValueError(f"missing local label {label}")
                boxes = validate_labels(label)
                source, logo_ids, tags = _source_record(metadata.get(relative), boxes)
                with Image.open(image) as decoded:
                    rgb = decoded.convert("RGB")
                    digest = hashlib.sha256(f"{rgb.width}x{rgb.height}:".encode())
                    digest.update(rgb.tobytes())
                fingerprint = digest.hexdigest()
                if (earlier := pixel_hashes.setdefault(fingerprint, relative)) != relative:
                    dataset.errors.append(f"Duplicate image pixels: {earlier} and {relative}")
                if video_splits.setdefault(source, split) != split:
                    dataset.errors.append(f"Source video {source!r} appears in multiple splits")
                dataset.records.append(ImageRecord(
                    relative, label.relative_to(root).as_posix(), split, source, logo_ids,
                    tags, boxes, sha256_file(image), sha256_file(label),
                ))
            except (OSError, UnicodeError, ValueError, RuntimeError, Image.DecompressionBombError) as exc:
                dataset.errors.append(f"{relative}: {exc}")
        for extra in sorted(set(label_dir.rglob("*.txt")) - pairs):
            dataset.errors.append(f"Orphan label: {extra}")
    for extra in sorted(set(metadata) - consumed):
        dataset.errors.append(f"Source record has no image: {extra}")
    if splits == SPLITS:
        for split in SPLITS:
            if not any(record.boxes and record.split == split for record in dataset.records):
                dataset.errors.append(f"{split} split must include at least one annotated logo")
    return dataset


def inspect_dataset(path: Path) -> Dataset:
    """Read the project dataset layout and validate all three YOLO splits."""
    path = path.resolve()
    data = read_yaml(path)
    names, classes = data.get("names"), data.get("nc", 1)
    single_class = names == ["logo"] or (
        names == {0: "logo"} and type(next(iter(names))) is int
    )
    if not single_class or type(classes) is not int or classes != 1:
        raise ConfigurationError(f"{path} must define exactly one class, 0: logo")
    if not isinstance(data.get("path", "."), str):
        raise ConfigurationError(f"{path}: path must be a directory path")
    root = (path.parent / data.get("path", ".")).resolve()
    for split in SPLITS:
        value = data.get(split)
        if not isinstance(value, str) or (root / value).resolve() != root / "images" / split:
            raise ConfigurationError(f"{path}: {split} must point to images/{split}")
    return inspect_images(root, SPLITS)
