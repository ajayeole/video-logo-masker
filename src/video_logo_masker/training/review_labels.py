"""Export explicitly reviewed stationary overlay labels from sampled source frames."""

import hashlib
import json
import os
import shutil
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from video_logo_masker.core.exceptions import ConfigurationError, VideoError
from video_logo_masker.core.models import BoundingBox
from video_logo_masker.training.dataset import inspect_images
from video_logo_masker.training.review_library import ReviewLibrary, _hash
from video_logo_masker.video.metadata import probe_video


def _label(box: BoundingBox, width: int, height: int) -> str:
    center_x = (box.x1 + box.x2) / (2 * width)
    center_y = (box.y1 + box.y2) / (2 * height)
    box_width = (box.x2 - box.x1) / width
    box_height = (box.y2 - box.y1) / height
    return f"0 {center_x:.9f} {center_y:.9f} {box_width:.9f} {box_height:.9f}\n"


def _distinct_instances(active: list[tuple[BoundingBox, str]]) -> list[tuple[BoundingBox, str]]:
    """Keep the full approved box when a same-identity wordmark is nested inside it."""
    selected = []
    for index, (box, identity) in enumerate(active):
        nested = any(
            index != other and identity == other_identity and
            larger.x1 <= box.x1 and larger.y1 <= box.y1 and
            larger.x2 >= box.x2 and larger.y2 >= box.y2 and larger != box
            for other, (larger, other_identity) in enumerate(active)
        )
        if not nested and (box, identity) not in selected:
            selected.append((box, identity))
    return selected


def export_reviewed_labels(
    bundle: Path, library: ReviewLibrary, output: Path, *, sources: tuple[str, ...],
) -> dict[str, object]:
    """Publish a YOLO raw corpus only for fully reviewed sources and intervals."""
    if not sources or len(set(sources)) != len(sources):
        raise ConfigurationError("Choose at least one unique reviewed source video")
    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise ConfigurationError(f"Reviewed dataset output already exists: {output}")
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    images = json.loads((bundle / "sources.json").read_text(encoding="utf-8"))
    source_records = {item["source_video"]: item for item in manifest["sources"]}
    selections = {}
    review_records = {}
    for source_id in sources:
        item = source_records.get(source_id)
        if item is None:
            raise ConfigurationError(f"Source {source_id} is absent from the training bundle")
        reviewed = library.db.execute("SELECT reviewer FROM source_reviews WHERE source_id=?",
                                      (source_id,)).fetchone()
        if reviewed is None:
            raise ConfigurationError(f"Source {source_id} has no completed human review")
        stored = library.db.execute("SELECT * FROM sources WHERE id=?", (source_id,)).fetchone()
        if stored is None or stored["sha256"] != item["sha256"]:
            raise ConfigurationError(f"Source provenance differs for {source_id}")
        original = Path(stored["path"])
        if not original.is_file() or _hash(original) != stored["sha256"]:
            raise VideoError(f"Reviewed original source changed: {original}")
        metadata = probe_video(original)
        rows = library.db.execute("SELECT * FROM candidates WHERE source_id=?", (source_id,)).fetchall()
        if any(row["status"] == "needs_review" for row in rows):
            raise ConfigurationError(f"Source {source_id} contains unresolved candidates")
        positives = []
        review_records[source_id] = {
            "source_sha256": stored["sha256"], "reviewed_by": reviewed["reviewer"],
            "candidates": [
                {"id": row["id"], "status": row["status"], "identity": row["identity"],
                 "box": json.loads(row["box_json"]), "visible": json.loads(row["visible_json"]),
                 "reviewed_by": row["reviewed_by"]}
                for row in sorted(rows, key=lambda item: item["id"])
            ],
        }
        for row in rows:
            if row["status"] != "approved":
                continue
            intervals = [(Fraction(start), Fraction(end))
                         for start, end in json.loads(row["visible_json"])]
            if not intervals:
                raise ConfigurationError(
                    f"Approved candidate {row['id']} needs explicit visible intervals for training labels"
                )
            box = BoundingBox(**json.loads(row["box_json"]))
            positives.append((box, row["identity"], intervals))
        selections[source_id] = (metadata, positives, reviewed["reviewer"])
    output.parent.mkdir(parents=True, exist_ok=True)
    exported = {}
    count_boxes = 0
    with TemporaryDirectory(prefix=".reviewed-labels-", dir=output.parent) as temporary:
        stage = Path(temporary)
        for relative, record in sorted(images.items()):
            source_id = record["source_video"]
            if source_id not in selections:
                continue
            path = Path(relative)
            if path.is_absolute() or path.parts[0] != "images" or ".." in path.parts:
                raise ConfigurationError(f"Invalid training image path: {relative}")
            original = (bundle / path).resolve()
            if not original.is_file() or not original.is_relative_to((bundle / "images").resolve()):
                raise ConfigurationError(f"Training image missing or outside bundle: {relative}")
            metadata, positives, reviewer = selections[source_id]
            at = Fraction(record["source_pts_seconds"]) - (metadata.start_time or Fraction())
            active = _distinct_instances([
                (box, identity) for box, identity, intervals in positives
                if any(start <= at < end for start, end in intervals)
            ])
            image = stage / path
            image.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, image)
            label = stage / "labels" / path.relative_to("images").with_suffix(".txt")
            label.parent.mkdir(parents=True, exist_ok=True)
            label.write_text("".join(_label(box, metadata.width, metadata.height)
                                     for box, _ in active), encoding="utf-8")
            exported[path.as_posix()] = {
                "source_video": source_id, "logo_ids": [identity for _, identity in active],
                "tags": [], "reviewed_by": reviewer,
                "source_pts_seconds": record["source_pts_seconds"],
            }
            count_boxes += len(active)
        if not exported:
            raise ConfigurationError("No sampled frames from the selected reviewed sources")
        (stage / "sources.json").write_text(json.dumps(exported, indent=2) + "\n", encoding="utf-8")
        checked = inspect_images(stage, ("raw",))
        checked.require_valid()
        review_fingerprint = hashlib.sha256(
            json.dumps(review_records, sort_keys=True).encode()
        ).hexdigest()
        summary = {"images": len(exported), "boxes": count_boxes,
                   "source_videos": list(sources), "fingerprint": checked.fingerprint,
                   "review_fingerprint": review_fingerprint,
                   "hard_negative_candidates": sum(
                       row["status"] == "negative" for item in review_records.values()
                       for row in item["candidates"]
                   )}
        (stage / "review_export.json").write_text(
            json.dumps({**summary, "review": review_records}, indent=2) + "\n", encoding="utf-8"
        )
        os.rename(stage, output)
    return {"output": str(output), **summary}
