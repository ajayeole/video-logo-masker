"""Collect reviewable overlay candidates without choosing or masking a winner."""

from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from math import ceil
from pathlib import Path

from video_logo_masker.core.exceptions import ConfigurationError, VideoError
from video_logo_masker.core.interfaces import LogoDetector
from video_logo_masker.core.models import BoundingBox, VideoMetadata
from video_logo_masker.detection.candidate_roles import CandidateRoles
from video_logo_masker.detection.corner_discovery import _region_targets, _sample_regions
from video_logo_masker.detection.validation import validate_detections
from video_logo_masker.tracking.geometry import iou
from video_logo_masker.video.decoder import sample_frames
from video_logo_masker.video.metadata import probe_video


@dataclass(frozen=True, slots=True)
class OverlayCandidate:
    box: BoundingBox
    seed_time: Fraction
    supporting_frames: int
    frames_sampled: int
    strategies: tuple[str, ...]
    strength: float
    sample_times: tuple[Fraction, ...]


def _tile_regions(source: VideoMetadata) -> list[tuple[str, BoundingBox]]:
    tile_width, tile_height = ceil(source.width / 3), ceil(source.height / 3)
    overlap_x, overlap_y = ceil(tile_width * 0.06), ceil(tile_height * 0.06)
    tiles = []
    for row in range(3):
        for column in range(3):
            box = BoundingBox(
                max(0, column * tile_width - overlap_x), max(0, row * tile_height - overlap_y),
                min(source.width, (column + 1) * tile_width + overlap_x),
                min(source.height, (row + 1) * tile_height + overlap_y),
            )
            strategy = "center-tile" if row == column == 1 else (
                "high-resolution-border" if row in (0, 2) or column in (0, 2) else "full-frame-tile"
            )
            tiles.append((strategy, box))
    return tiles


def _wordmark_regions(source: VideoMetadata) -> list[BoundingBox]:
    width, height = ceil(source.width * 0.6), ceil(source.height * 0.14)
    xs = (0, (source.width - width) // 2, source.width - width)
    return list(dict.fromkeys(
        BoundingBox(x, y, x + width, y + height)
        for y in (0, source.height - height) for x in xs
    ))


def _merge(candidates: list[OverlayCandidate]) -> list[OverlayCandidate]:
    """Merge spatial duplicates while retaining every scan that supported them."""
    ranked = sorted(
        candidates,
        key=lambda item: (item.supporting_frames / item.frames_sampled, item.strength),
        reverse=True,
    )
    unique: list[OverlayCandidate] = []
    for candidate in ranked:
        for index, existing in enumerate(unique):
            if iou(candidate.box, existing.box) >= 0.5:
                times = tuple(dict.fromkeys((*existing.sample_times, *candidate.sample_times)))
                unique[index] = replace(
                    existing,
                    strategies=tuple(dict.fromkeys((*existing.strategies, *candidate.strategies))),
                    sample_times=times,
                    supporting_frames=min(
                        existing.frames_sampled,
                        max(existing.supporting_frames, candidate.supporting_frames, len(times)),
                    ),
                )
                break
        else:
            unique.append(candidate)
    return unique


def analyze_overlays(
    input_path: Path, *, sample_count: int = 32, detector: LogoDetector | None = None,
    reference_library: Path | None = None, identity_catalog: Path | None = None,
) -> dict[str, object]:
    """Return candidate evidence for review, including weak and excluded matches.

    Candidates are never automatically eligible for masking based on persistence alone.
    The caller explicitly loads and closes an optional detector.
    """
    if not 8 <= sample_count <= 48:
        raise ConfigurationError("Overlay analysis requires 8–48 timeline samples")
    source = probe_video(input_path)
    if source.duration is None or source.duration <= 0:
        raise ConfigurationError("Overlay analysis needs a positive video duration")
    if source.width < 32 or source.height < 32:
        raise ConfigurationError("Overlay analysis needs frame dimensions of at least 32 pixels")
    roles = CandidateRoles(source)
    candidates: list[OverlayCandidate] = []

    tiles = _tile_regions(source)
    stamps, patches = _sample_regions(source, sample_count, [region for _, region in tiles])
    if not stamps:
        raise VideoError(f"No video frames could be sampled from {input_path}")
    for (strategy, region), frames in zip(tiles, patches, strict=True):
        for target in _region_targets(
            stamps, frames, region, min_background_change=0,
        ):
            candidates.append(OverlayCandidate(
                target.box, target.pts, target.supporting_samples, target.samples,
                (strategy,), target.strength, target.sample_pts,
            ))

    wordmark_regions = _wordmark_regions(source)
    stamps, patches = _sample_regions(source, sample_count, wordmark_regions, long_edge=1024)
    for region, frames in zip(wordmark_regions, patches, strict=True):
        for target in _region_targets(stamps, frames, region, wordmarks=True):
            if 3 * target.supporting_samples >= 2 * target.samples:
                candidates.append(OverlayCandidate(
                    target.box, target.pts, target.supporting_samples, target.samples,
                    ("high-resolution-wordmark",), target.strength, target.sample_pts,
                ))

    if detector is not None:
        start = source.start_time or Fraction()
        times = (start + source.duration * Fraction(index, sample_count) for index in range(sample_count))
        for frame in sample_frames(source, times):
            for detection in validate_detections(frame, detector.detect(frame)):
                candidates.append(OverlayCandidate(
                    detection.bbox, frame.timestamp.seconds, 1, sample_count,
                    ("generic-detector",), detection.confidence,
                    (frame.timestamp.seconds,),
                ))

    if reference_library is not None:
        import hashlib
        import json

        from video_logo_masker.detection.reference import ReferenceMatcher
        from video_logo_masker.tracking.optical_flow import grayscale

        manifest = json.loads((reference_library / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("format_version") != 1 or not isinstance(manifest.get("references"), list):
            raise ConfigurationError("Expected a frozen approved reference library")
        matchers = []
        for item in manifest["references"]:
            crop = reference_library / item["path"]
            if not crop.is_file():
                raise ConfigurationError(f"Reference crop missing or changed: {crop}")
            with crop.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != item["sha256"]:
                raise ConfigurationError(f"Reference crop missing or changed: {crop}")
            matchers.append((item["identity"], ReferenceMatcher(
                crop, minimum_scale=0.5, maximum_scale=2, scale_steps=9,
                ambiguity_margin=0.04,
            )))
        start = source.start_time or Fraction()
        times = (start + source.duration * Fraction(index, sample_count)
                 for index in range(sample_count))
        for frame in sample_frames(source, times):
            gray = grayscale(frame)
            for identity, matcher in matchers:
                match = matcher.global_search(gray, 0.88)
                if match is None:
                    continue
                candidates.append(OverlayCandidate(
                    match.bbox, frame.timestamp.seconds, 1, sample_count,
                    (f"approved-reference:{identity}",), match.confidence,
                    (frame.timestamp.seconds,),
                ))

    records = []
    for index, candidate in enumerate(_merge(candidates), 1):
        excluded = roles.excludes(candidate.box, candidate.sample_times)
        records.append({
            "id": f"candidate-{index:03d}", "box": asdict(candidate.box),
            "seed_time_seconds": str(candidate.seed_time),
            "supporting_frames": candidate.supporting_frames,
            "frames_sampled": candidate.frames_sampled,
            "strategies": candidate.strategies,
            "strength": candidate.strength,
            "status": "excluded" if excluded else "needs_review",
            "reason": (
                "Recognized contextual text, excluded from branding review."
                if excluded else "Stationary edge or detector evidence; appearance and digital-overlay status need review."
            ),
        })
    if identity_catalog is not None:
        import numpy as np
        from PIL import Image

        from video_logo_masker.identity.catalog import suggest_identity

        for record in records:
            if record["status"] == "excluded":
                continue
            frame = next(sample_frames(source, iter((Fraction(record["seed_time_seconds"]),))), None)
            if frame is None:
                continue
            box = BoundingBox(**record["box"]).clipped(frame.width, frame.height)
            if box is None:
                continue
            pixels = np.frombuffer(frame.pixels, dtype=np.uint8).reshape(frame.height, frame.width, 3)
            crop = Image.fromarray(pixels[box.y1:box.y2, box.x1:box.x2])
            record["identity_suggestions"] = suggest_identity(identity_catalog, crop)
            record["identity_evidence"] = "uncalibrated-clean-artwork-similarity"
    return {
        "input": str(input_path), "width": source.width, "height": source.height,
        "frames_sampled": len(stamps), "candidates": records, **roles.report(),
    }
