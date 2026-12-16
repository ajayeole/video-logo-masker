"""Measure decoded rectangle coverage and timing gaps independently of detector metrics."""

import json
import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from time import perf_counter

from video_logo_masker.core.exceptions import ConfigurationError, VideoError
from video_logo_masker.core.models import BoundingBox, VideoFrame, VideoMetadata


@dataclass(slots=True)
class _Timeline:
    last_index: int = -2
    consecutive: int = 0
    seconds: Fraction = Fraction()
    maximum_frames: int = 0
    maximum_seconds: Fraction = Fraction()
    previous_offset: tuple[float, float] | None = None
    jitter_sum: float = 0
    jitter_pairs: int = 0

    def observe(
        self, index: int, dropped: bool, duration: Fraction, offset: tuple[float, float] | None
    ) -> None:
        adjacent = index == self.last_index + 1
        if not adjacent or not dropped:
            self.consecutive, self.seconds = 0, Fraction()
        if dropped:
            self.consecutive += 1
            self.seconds += duration
            self.maximum_frames = max(self.maximum_frames, self.consecutive)
            self.maximum_seconds = max(self.maximum_seconds, self.seconds)
        if adjacent and offset is not None and self.previous_offset is not None:
            self.jitter_sum += math.dist(offset, self.previous_offset)
            self.jitter_pairs += 1
        self.last_index, self.previous_offset = index, offset


def _annotations(path: Path) -> list:
    try:
        frames = json.loads(path.read_text(encoding="utf-8"))["frames"]
    except (OSError, UnicodeError, ValueError, TypeError, KeyError) as exc:
        raise ConfigurationError(f"Cannot read mask annotations {path}: {exc}") from exc
    if not isinstance(frames, list) or not frames:
        raise ConfigurationError(f"{path} must contain a nonempty frames array")
    return frames


def _boxes(record: dict, frame: VideoFrame) -> dict[str, BoundingBox]:
    try:
        if type(record["frame_index"]) is not int or record["frame_index"] != frame.index:
            raise ValueError("frame indices must match the decoded timeline")
        timestamp = record["timestamp"]
        if (
            type(timestamp["pts"]) is not int or not isinstance(timestamp["time_base"], str)
            or Fraction(timestamp["time_base"]) <= 0
            or timestamp["pts"] * Fraction(timestamp["time_base"]) != frame.timestamp.seconds
        ):
            raise ValueError("annotation presentation time does not match the source")
        if not isinstance(record["logos"], list):
            raise ValueError("logos must be an array")
        boxes = {}
        for logo in record["logos"]:
            name = logo["name"]
            if not isinstance(name, str) or not name.strip() or name in boxes:
                raise ValueError("each frame needs unique nonempty logo identities")
            box = BoundingBox(**logo["bbox"])
            if box.clipped(frame.width, frame.height) != box:
                raise ValueError("expected a ground-truth box within the frame")
            boxes[name] = box
        return boxes
    except (KeyError, ValueError, TypeError, ZeroDivisionError) as exc:
        raise ConfigurationError(f"Invalid ground truth at frame {frame.index}: {exc}") from exc


def _duration(frame: VideoFrame, following: VideoFrame | None, metadata: VideoMetadata) -> Fraction:
    if following is not None:
        return following.timestamp.seconds - frame.timestamp.seconds
    if frame.timestamp.duration:
        return frame.timestamp.duration * frame.timestamp.time_base
    if metadata.start_time is not None and metadata.duration is not None:
        duration = metadata.start_time + metadata.duration - frame.timestamp.seconds
        if duration > 0:
            return duration
    raise VideoError("Cannot determine last frame duration for mask evaluation")


def evaluate_masks(
    source_path: Path, output_path: Path, annotations: Path, *, target: float = 0.98,
    white_threshold: int = 235, tolerance: Fraction = Fraction(1, 200),
) -> dict[str, object]:
    """Decode both clips, align their timelines and report visible mask quality."""
    if not 0 < target <= 1 or not 1 <= white_threshold <= 255 or tolerance < 0:
        raise ConfigurationError("Coverage target, white threshold, or timing tolerance is out of range")
    try:
        import numpy as np
        from video_logo_masker.video.decoder import PyAVVideoReader
    except ModuleNotFoundError as exc:
        raise ConfigurationError("Mask evaluation requires the media extra") from exc

    labels = _annotations(annotations)
    source, output = PyAVVideoReader(), PyAVVideoReader()
    start = perf_counter()
    rows = []
    timelines: dict[str, _Timeline] = {}
    coverage_sum = weighted_coverage = logo_seconds = 0.0
    observations = missed = outside = added = 0
    try:
        source.open(source_path)
        output.open(output_path)
        metadata = source.get_metadata()
        original = source.read_next()
        for index, label in enumerate(labels):
            processed = output.read_next()
            if original is None or processed is None:
                raise VideoError(f"Video ended before annotation frame {index}")
            if (
                (original.width, original.height) != (processed.width, processed.height)
                or abs(original.timestamp.seconds - processed.timestamp.seconds) > tolerance
            ):
                raise VideoError(f"Source and masked video geometry or timing differs at frame {index}")
            following = source.read_next()
            duration = _duration(original, following, metadata)
            boxes = _boxes(label, original)
            shape = (original.height, original.width, 3)
            before = (np.frombuffer(original.pixels, np.uint8).reshape(shape) >= white_threshold).all(axis=2)
            after = (np.frombuffer(processed.pixels, np.uint8).reshape(shape) >= white_threshold).all(axis=2)
            added_white = after & ~before
            expected = np.zeros(before.shape, dtype=bool)
            logo_rows = []
            for name, box in boxes.items():
                area = (slice(box.y1, box.y2), slice(box.x1, box.x2))
                expected[area] = True
                footprint = after[area]
                coverage = float(footprint.mean())
                ys, xs = np.where(footprint)
                offset = (
                    float(xs.mean() - (box.x2 - box.x1 - 1) / 2),
                    float(ys.mean() - (box.y2 - box.y1 - 1) / 2),
                ) if len(xs) else None
                dropped = coverage < target
                timelines.setdefault(name, _Timeline()).observe(index, dropped, duration, offset)
                missed += int(dropped)
                observations += 1
                coverage_sum += coverage
                weighted_coverage += coverage * float(duration)
                logo_seconds += float(duration)
                logo_rows.append({"name": name, "coverage": coverage, "offset_px": offset, "below_target": dropped})
            frame_added = int(added_white.sum())
            frame_excess = int((added_white & ~expected).sum())
            added += frame_added
            outside += frame_excess
            rows.append({
                "frame_index": index, "pts_seconds": str(original.timestamp.seconds),
                "duration_seconds": str(duration), "logos": logo_rows,
                "added_white_pixels": frame_added, "excess_white_pixels": frame_excess,
            })
            original = following
        if original is not None or output.read_next() is not None:
            raise VideoError("Videos contain frames beyond the annotation manifest")
    finally:
        output.close()
        source.close()
    return {
        "source": str(source_path), "video": str(output_path), "annotations": str(annotations),
        "target": target, "white_threshold": white_threshold, "frames_evaluated": len(rows),
        "logo_observations": observations, "observations_below_target": missed,
        "coverage_failure_rate": missed / observations if observations else None,
        "mean_coverage": coverage_sum / observations if observations else None,
        "time_weighted_coverage": weighted_coverage / logo_seconds if logo_seconds else None,
        "excess_mask_fraction": outside / added if added else None,
        "evaluation_seconds": perf_counter() - start,
        "timelines": {
            name: {
                "longest_gap_frames": timeline.maximum_frames,
                "longest_gap_seconds": float(timeline.maximum_seconds),
                "mean_overlap_centroid_jitter_px": (
                    timeline.jitter_sum / timeline.jitter_pairs if timeline.jitter_pairs else None
                ),
            } for name, timeline in timelines.items()
        },
        "frames": rows,
    }
