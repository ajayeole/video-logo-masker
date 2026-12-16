"""Discover stationary graphics along frame borders at higher resolution."""

from dataclasses import dataclass
from fractions import Fraction
from math import ceil, floor

import cv2
import numpy as np

from video_logo_masker.core.enums import ScreenCorner
from video_logo_masker.core.exceptions import ModelError
from video_logo_masker.core.models import BoundingBox, VideoMetadata
from video_logo_masker.detection.candidate_roles import CandidateRoles
from video_logo_masker.detection.discovery import TargetNotFound
from video_logo_masker.detection.visibility import LogoEdges
from video_logo_masker.tracking.geometry import iou
from video_logo_masker.tracking.optical_flow import Gray, grayscale
from video_logo_masker.video.decoder import sample_frames

MIN_CORNER_EDGE_SCORE = 0.55


@dataclass(frozen=True, slots=True)
class CornerTarget:
    """A stationary box and the surrounding area used to verify it."""

    box: BoundingBox
    evidence_box: BoundingBox
    evidence: LogoEdges
    pts: Fraction
    samples: int
    supporting_samples: int
    strength: float
    sample_pts: tuple[Fraction, ...]


def discover_in_corner(
    source: VideoMetadata, sample_count: int, corner: ScreenCorner, roles: CandidateRoles | None = None,
) -> CornerTarget:
    """Use persistent edge direction at a higher working resolution than the global scan."""
    width, height = ceil(source.width / 4), ceil(source.height / 4)
    x = source.width - width if corner in {ScreenCorner.TOP_RIGHT, ScreenCorner.BOTTOM_RIGHT} else 0
    y = source.height - height if corner in {ScreenCorner.BOTTOM_LEFT, ScreenCorner.BOTTOM_RIGHT} else 0
    region = BoundingBox(x, y, x + width, y + height)
    stamps, patches = _sample_regions(source, sample_count, [region])
    targets = _region_targets(stamps, patches[0], region)
    if not targets:
        raise TargetNotFound(f"No persistent graphic found in the {corner} corner")
    return _unique_target(targets, f"in the {corner} corner", roles)


def discover_on_border(
    source: VideoMetadata, sample_count: int, roles: CandidateRoles | None = None,
) -> CornerTarget:
    """Retry automatic discovery on overlapping tiles along all four frame edges."""
    width, height = ceil(source.width * 0.4), ceil(source.height * 0.4)
    xs = (0, (source.width - width) // 2, source.width - width)
    ys = (0, (source.height - height) // 2, source.height - height)
    regions = list(dict.fromkeys(
        BoundingBox(x, y, x + width, y + height)
        for row, y in enumerate(ys) for column, x in enumerate(xs)
        if (row, column) != (1, 1)
    ))
    stamps, patches = _sample_regions(source, sample_count, regions)
    targets = [
        candidate
        for region, frames in zip(regions, patches, strict=True)
        for candidate in _region_targets(stamps, frames, region)
    ]
    if not targets:
        raise TargetNotFound("No persistent screen graphic found after full-frame and high-resolution border scans")
    return _unique_target(targets, "along the frame border", roles, support_margin=0.65)


def discover_wordmark(
    source: VideoMetadata, sample_count: int, roles: CandidateRoles | None = None,
) -> CornerTarget:
    """Look for stable wide lettering in overlapping top and bottom strips."""
    width, height = ceil(source.width * 0.60), ceil(source.height * 0.14)
    xs = (0, (source.width - width) // 2, source.width - width)
    regions = list(dict.fromkeys(
        BoundingBox(x, y, x + width, y + height) for y in (0, source.height - height) for x in xs
    ))
    stamps, patches = _sample_regions(source, sample_count, regions, long_edge=1024)
    targets = [
        candidate
        for region, frames in zip(regions, patches, strict=True)
        for candidate in _region_targets(stamps, frames, region, wordmarks=True)
        if 3 * candidate.supporting_samples >= 2 * candidate.samples
    ]
    if not targets:
        raise TargetNotFound("No persistent screen graphic found after full-frame, border, and wordmark scans")
    return _unique_target(targets, "in the wordmark search", roles)


def _unique_target(
    targets: list[CornerTarget], location: str, roles: CandidateRoles | None, *, support_margin: float = 0.8,
) -> CornerTarget:
    ranked = sorted(targets, key=lambda target: (target.supporting_samples, target.strength), reverse=True)
    remaining = iter(ranked)

    def eligible(target: CornerTarget) -> bool:
        return roles is None or not roles.excludes(target.box, target.sample_pts)

    best = next((target for target in remaining if eligible(target)), None)
    if best is None:
        raise TargetNotFound(f"No eligible logo after contextual text exclusions {location}")
    competing = next((other for other in remaining
                      if other.supporting_samples >= support_margin * best.supporting_samples
                      and iou(other.box, best.box) < 0.45 and eligible(other)), None)
    if competing is not None:
        boxes = ", ".join(
            f"({box.x1}, {box.y1}, {box.x2}, {box.y2})" for box in (best.box, competing.box)
        )
        raise ModelError(f"Several persistent graphics found {location}: {boxes}. Select the target with a hint or box.")
    return best


def _sample_regions(
    source: VideoMetadata, sample_count: int, regions: list[BoundingBox], *, long_edge: int = 640,
) -> tuple[list[Fraction], list[list[Gray]]]:
    if source.duration is None or source.duration <= 0:
        raise ModelError("Border discovery needs MP4 video duration metadata")
    sizes = []
    for box in regions:
        width, height = box.x2 - box.x1, box.y2 - box.y1
        ratio = min(1.0, long_edge / max(width, height))
        sizes.append((max(1, round(width * ratio)), max(1, round(height * ratio))))
    origin = source.start_time or Fraction()
    times = (origin + source.duration * Fraction(index, sample_count) for index in range(sample_count))
    patches: list[list[Gray]] = [[] for _ in regions]
    stamps = []
    for frame in sample_frames(source, times):
        gray = grayscale(frame)
        for box, size, frames in zip(regions, sizes, patches, strict=True):
            patch = gray[box.y1:box.y2, box.x1:box.x2]
            frames.append(np.asarray(cv2.resize(patch, size, interpolation=cv2.INTER_AREA), dtype=np.uint8))
        stamps.append(frame.timestamp.seconds)
    return stamps, patches


def _region_targets(
    stamps: list[Fraction], frames: list[Gray], region: BoundingBox, *, wordmarks: bool = False,
    min_background_change: float = 15,
) -> list[CornerTarget]:
    if len(frames) < 4:
        return []
    low, high = np.percentile(frames, (10, 90), axis=0)
    if np.median(high - low) < min_background_change:
        return []
    h, w = frames[0].shape
    size = (w, h)
    blurred = [cv2.GaussianBlur(frame, (3, 3), 0) for frame in frames]
    dx = np.median([cv2.Sobel(frame, cv2.CV_32F, 1, 0) for frame in blurred], axis=0)
    dy = np.median([cv2.Sobel(frame, cv2.CV_32F, 0, 1) for frame in blurred], axis=0)
    magnitude = np.hypot(dx, dy)
    edges = (magnitude >= (50 if wordmarks else 35)).astype(np.uint8)
    for shape in ((1, 32), (32, 1)):
        lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, np.ones(shape, np.uint8))
        edges[lines > 0] = 0
    occupied = cv2.dilate(edges, np.ones((5, 31) if wordmarks else (9, 17), np.uint8))
    _, labels, regions, _ = cv2.connectedComponentsWithStats(occupied)

    ranked: list[tuple[float, BoundingBox]] = []
    for label, (x, y, w, h, _) in enumerate(regions[1:], start=1):
        area = (slice(y, y + h), slice(x, x + w))
        component = (edges[area] > 0) & (labels[area] == label)
        sy, sx = np.where(component)
        if len(sy) < 24:
            continue
        box = BoundingBox(int(x + sx.min()), int(y + sy.min()), int(x + sx.max() + 1), int(y + sy.max() + 1))
        box_width, box_height = box.x2 - box.x1, box.y2 - box.y1
        aspect = box_width / box_height
        valid_aspect = 4 < aspect <= 14 if wordmarks else 0.2 <= aspect <= 5
        if min(box_width, box_height) < 8 or not valid_aspect:
            continue
        if box_width * box_height >= size[0] * size[1] / 3:
            continue
        ranked.append((float(np.minimum(magnitude[area][component], 100).sum()), box))
    targets = []
    for strength, box in ranked:
        # Include both sides of stable edges for the per-frame contrast check.
        left, top = max(0, box.x1 - 3), max(0, box.y1 - 3)
        right, bottom = min(size[0], box.x2 + 3), min(size[1], box.y2 + 3)
        bounded = (slice(top, bottom), slice(left, right))
        stable = edges[bounded] > 0
        lengths = magnitude[bounded][stable]
        evidence = LogoEdges(dx[bounded][stable] / lengths, dy[bounded][stable] / lengths, stable)
        scores = [evidence.score(sample[bounded]) for sample in frames]
        support = sum(score >= MIN_CORNER_EDGE_SCORE for score in scores)
        if support < 4:
            continue
        strongest = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:3]
        targets.append(CornerTarget(
            _project(box, region, size),
            _project(BoundingBox(left, top, right, bottom), region, size),
            evidence, stamps[strongest[0]], len(frames), support, strength,
            tuple(stamps[index] for index in strongest),
        ))
    return targets


def _project(box: BoundingBox, region: BoundingBox, size: tuple[int, int]) -> BoundingBox:
    width, height = region.x2 - region.x1, region.y2 - region.y1
    return BoundingBox(
        region.x1 + floor(box.x1 * width / size[0]), region.y1 + floor(box.y1 * height / size[1]),
        region.x1 + ceil(box.x2 * width / size[0]), region.y1 + ceil(box.y2 * height / size[1]),
    )
