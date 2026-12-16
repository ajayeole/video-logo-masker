"""Create reproducible train, validation, and test splits by source video."""

import math
import random
import shutil
from pathlib import Path

import yaml

from video_logo_masker.core.exceptions import ConfigurationError
from video_logo_masker.training.artifacts import write_json
from video_logo_masker.training.dataset import SPLITS, inspect_images


def split_dataset(
    source: Path, output: Path, *, seed: int = 42, val_fraction: float = 0.2,
    test_fraction: float = 0.2, holdout_logos: tuple[str, ...] = (),
) -> dict[str, object]:
    """Copy validated pairs into a new dataset without splitting any source video."""
    if not all(math.isfinite(f) and 0 < f < 1 for f in (val_fraction, test_fraction)) or (
        val_fraction + test_fraction >= 1
    ):
        raise ConfigurationError("Validation and test fractions must be positive and sum to less than 1")
    source, output = source.resolve(), output.absolute()
    if any(output.resolve().is_relative_to(source / name) for name in ("images", "labels")):
        raise ConfigurationError("Split output must be outside the source images and labels directories")
    corpus = inspect_images(source, ("raw",))
    corpus.require_valid()
    holdouts = set(holdout_logos)
    if holdouts and any(record.boxes and record.logo_ids is None for record in corpus.records):
        raise ConfigurationError("Logo holdouts require an identity for every annotated box")
    known = {logo for record in corpus.records for logo in (record.logo_ids or ())}
    if holdouts - known:
        raise ConfigurationError(f"Unknown holdout logo IDs: {', '.join(sorted(holdouts - known))}")
    groups = {record.source_video for record in corpus.records}
    positive = {record.source_video for record in corpus.records if record.boxes}
    forced = {
        record.source_video for record in corpus.records
        if holdouts.intersection(record.logo_ids or ())
    }
    remaining = sorted(groups - forced)
    random.Random(seed).shuffle(remaining)
    assigned = {group: "test" for group in sorted(forced)}
    for split in SPLITS:
        if split in assigned.values():
            continue
        group = next((item for item in remaining if item in positive), None)
        if group is None:
            raise ConfigurationError("Need a separate annotated source video for each split after holdouts")
        assigned[group] = split
        remaining.remove(group)
    # Reserve the positive groups first, then distribute spare groups toward target counts.
    desired = {"test": round(len(groups) * test_fraction), "val": round(len(groups) * val_fraction)}
    for split, count in desired.items():
        extra = min(len(remaining), max(0, count - list(assigned.values()).count(split)))
        assigned.update(dict.fromkeys(remaining[:extra], split))
        del remaining[:extra]
    assigned.update(dict.fromkeys(remaining, "train"))

    manifest = {
        "seed": seed, "val_fraction": val_fraction, "test_fraction": test_fraction,
        "holdout_logos": sorted(holdouts), "source_fingerprint": corpus.fingerprint,
        "groups": dict(sorted(assigned.items())),
    }
    output.mkdir(parents=True, exist_ok=False)
    try:
        metadata = {}
        for record in corpus.records:
            split = assigned[record.source_video]
            image = Path("images") / split / Path(record.image).relative_to("images")
            label = Path("labels") / split / Path(record.label).relative_to("labels")
            for original, target in ((record.image, image), (record.label, label)):
                destination = output / target
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source / original, destination)
            metadata[image.as_posix()] = {
                "source_video": record.source_video, "logo_ids": record.logo_ids, "tags": record.tags,
            }
        write_json(output / "sources.json", metadata)
        prepared = inspect_images(output.resolve(), SPLITS)
        prepared.require_valid()
        manifest["dataset_fingerprint"] = prepared.fingerprint
        write_json(output / "split_manifest.json", manifest)
        (output / "data.yaml").write_text(yaml.safe_dump({
            "path": ".", **{split: f"images/{split}" for split in SPLITS}, "names": {0: "logo"},
        }), encoding="utf-8")
    except BaseException:
        shutil.rmtree(output)
        raise
    return {"dataset": str(output / "data.yaml"), **manifest}
