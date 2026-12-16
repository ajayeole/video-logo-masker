"""Discover a single persistent screen graphic from the source video."""

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, floor

import cv2
import numpy as np
from numpy.typing import NDArray

from video_logo_masker.core.exceptions import ModelError
from video_logo_masker.core.models import BoundingBox, VideoMetadata
from video_logo_masker.detection.candidate_roles import CandidateRoles
from video_logo_masker.tracking.geometry import iou
from video_logo_masker.tracking.optical_flow import Gray, grayscale
from video_logo_masker.video.decoder import sample_frames

_EDGE_NEIGHBORHOOD = np.ones((3, 3), np.uint8)
_GROUP_NEIGHBORHOOD = np.ones((15, 13), np.uint8)


class TargetNotFound(ModelError):
    """The scan found insufficient evidence for a target."""


@dataclass(frozen=True, slots=True)
class DiscoveredTarget:
    box: BoundingBox
    pts: Fraction
    crop: NDArray[np.uint8]
    samples: int
    supporting_samples: int


@dataclass(frozen=True, slots=True)
class _Sample:
    pts: Fraction
    image: Gray
    edges: NDArray[np.bool_]
    nearby_edges: NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class _Candidate:
    box: BoundingBox
    sample: int
    strength: int


def _describe(pts: Fraction, image: Gray) -> _Sample:
    edges = np.asarray(cv2.Canny(image, 35, 90), dtype=np.uint8)
    for shape in ((1, 32), (32, 1)):
        line = cv2.morphologyEx(edges, cv2.MORPH_OPEN, np.ones(shape, np.uint8))
        edges[line > 0] = 0
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1)
    orientation = ((cv2.phase(gx, gy, angleInDegrees=True) + 22.5) // 45).astype(np.uint8) % 4
    directed = (edges > 0) & (orientation == np.arange(4, dtype=np.uint8)[:, None, None])
    nearby = np.stack([cv2.dilate(layer.astype(np.uint8), _EDGE_NEIGHBORHOOD) > 0 for layer in directed])
    return _Sample(pts, image, directed, nearby)


def _votes(anchor: _Sample, others: list[_Sample]) -> Gray:
    votes = np.zeros(anchor.image.shape, np.uint8)
    for other in others:
        if other is anchor:
            continue
        change = cv2.absdiff(anchor.image, other.image)
        if change.mean() < 13:
            continue
        recurring = (anchor.edges & other.nearby_edges).any(axis=0)
        votes += recurring & (cv2.blur(change, (31, 31)) >= 13)
    return votes


def _candidates(anchor: _Sample, votes: Gray, index: int) -> list[_Candidate]:
    recurring = votes >= 2
    groups = cv2.dilate(recurring.astype(np.uint8), _GROUP_NEIGHBORHOOD)
    _, labels, regions, _ = cv2.connectedComponentsWithStats(groups)
    height, width = votes.shape
    candidates = []
    for label, (x, y, w, h, _) in enumerate(regions[1:], start=1):
        if not 14 <= w <= 0.28 * width + 12 or not 12 <= h <= 0.28 * height + 14:
            continue
        rows = slice(y, y + h)
        columns = slice(x, x + w)
        sy, sx = np.where(recurring[rows, columns] & (labels[rows, columns] == label))
        if len(sy) < 24:
            continue
        box = BoundingBox(int(x + sx.min()), int(y + sy.min()), int(x + sx.max() + 1), int(y + sy.max() + 1))
        box_width, box_height = box.x2 - box.x1, box.y2 - box.y1
        if (box_width > 0.28 * width or box_height > 0.28 * height or box_width * box_height < 130
                or max(box_width / box_height, box_height / box_width) > 4):
            continue
        rows = slice(box.y1, box.y2)
        columns = slice(box.x1, box.x2)
        if len(sy) < 0.55 * np.count_nonzero(anchor.edges[:, rows, columns]):
            continue
        strength = int(np.minimum(votes[rows, columns], 6).sum())
        candidates.append(_Candidate(box, index, strength))
    return candidates


def _select(
    candidates: list[_Candidate], excluded: Callable[[list[_Candidate]], bool],
) -> list[_Candidate]:
    groups: list[list[_Candidate]] = []
    for candidate in sorted(candidates, key=lambda item: -item.strength):
        for group in groups:
            if iou(candidate.box, group[0].box) >= 0.4:
                if all(member.sample != candidate.sample for member in group):
                    group.append(candidate)
                break
        else:
            groups.append([candidate])
    ranked = []
    for group in groups:
        indices = sorted(item.sample for item in group)
        if len(indices) >= 4 and any(last - first <= 3 for first, last in zip(indices, indices[2:])):
            ranked.append((sum(item.strength for item in group), group))
    ranked.sort(key=lambda item: -item[0])
    remaining = iter(ranked)
    best = next(((score, group) for score, group in remaining if not excluded(group)), None)
    if best is None:
        raise TargetNotFound("No persistent screen graphic found across changing backgrounds")
    score, group = best
    if any(weight >= 0.65 * score and not excluded(other) for weight, other in remaining):
        raise ModelError("Several persistent screen graphics found with similar evidence. Provide --box to select one.")
    return group


def _consensus_box(samples: list[_Sample], group: list[_Candidate]) -> tuple[int, BoundingBox]:
    members = [samples[item.sample] for item in group]
    coordinates = np.array([(item.box.x1, item.box.y1, item.box.x2, item.box.y2) for item in group])
    x1, y1, x2, y2 = np.median(coordinates, axis=0).astype(int)
    consensus = BoundingBox(int(x1), int(y1), int(x2), int(y2))
    rows, columns = slice(y1, y2), slice(x1, x2)
    votes = [_votes(sample, members)[rows, columns] for sample in members]
    # Prefer a sharp reference frame whose edges recur in the other supporting samples.
    best = max(range(len(group)), key=lambda index: int(np.minimum(votes[index], 6).sum()))
    core = (np.stack(votes) >= 2).sum(axis=0) >= max(2, ceil(len(group) * 0.35))
    sy, sx = np.where(core)
    if len(sy) >= 24:
        consensus = BoundingBox(
            int(x1 + sx.min()), int(y1 + sy.min()), int(x1 + sx.max() + 1), int(y1 + sy.max() + 1),
        )
    return group[best].sample, consensus


def _reference_crop(
    crop: Gray, box: BoundingBox, source: VideoMetadata, small_width: int, small_height: int,
    members: list[_Sample],
) -> NDArray[np.uint8]:
    """Exclude varying background pixels when a stable interior spans the discovered rectangle."""
    x1 = floor(box.x1 * small_width / source.width)
    y1 = floor(box.y1 * small_height / source.height)
    x2 = ceil(box.x2 * small_width / source.width)
    y2 = ceil(box.y2 * small_height / source.height)
    patches = np.stack([sample.image[y1:y2, x1:x2] for sample in members])
    low, high = np.percentile(patches, (10, 90), axis=0)
    stable = (high - low <= 20).astype(np.uint8)
    _, _, w, h = cv2.boundingRect(stable)
    if w < 0.82 * stable.shape[1] or h < 0.82 * stable.shape[0] or stable.mean() < 0.35:
        return crop
    opacity = cv2.resize(stable, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST) * 255
    if crop[opacity > 0].std() < 4:
        return crop
    return np.dstack((crop, crop, crop, opacity))


def discover_target(
    source: VideoMetadata, sample_count: int, roles: CandidateRoles | None = None,
) -> DiscoveredTarget:
    """Find one stationary overlay without a model, reference image, or hardcoded position."""
    if source.duration is None or source.duration <= 0:
        raise ModelError("Automatic discovery needs MP4 video duration metadata")
    ratio = min(1.0, 640 / max(source.width, source.height))
    width, height = max(1, round(source.width * ratio)), max(1, round(source.height * ratio))
    origin = source.start_time or Fraction()
    times = (origin + source.duration * Fraction(index, sample_count) for index in range(sample_count))
    samples: list[_Sample] = []
    for frame in sample_frames(source, times):
        small = np.asarray(cv2.resize(grayscale(frame), (width, height), interpolation=cv2.INTER_AREA),
                           dtype=np.uint8)
        samples.append(_describe(frame.timestamp.seconds, small))
    candidates = [
        candidate
        for index, anchor in enumerate(samples)
        for candidate in _candidates(anchor, _votes(anchor, samples), index)
    ]
    def project(box: BoundingBox) -> BoundingBox:
        return BoundingBox(
            max(0, floor((box.x1 - 1) * source.width / width)),
            max(0, floor((box.y1 - 1) * source.height / height)),
            min(source.width, ceil((box.x2 + 1) * source.width / width)),
            min(source.height, ceil((box.y2 + 1) * source.height / height)),
        )

    def excluded(group: list[_Candidate]) -> bool:
        return roles is not None and roles.excludes(
            project(group[0].box), tuple(samples[item.sample].pts for item in group[:3]),
        )

    group = _select(candidates, excluded)
    index, consensus = _consensus_box(samples, group)
    pts = samples[index].pts
    box = project(consensus)
    frames = sample_frames(source, iter((pts,)))
    try:
        selected = next(frames, None)
        if selected is None or selected.timestamp.seconds != pts:
            raise ModelError("Could not decode the frame chosen for automatic discovery")
        crop = grayscale(selected)[box.y1:box.y2, box.x1:box.x2].copy()
    finally:
        frames.close()
    crop = _reference_crop(crop, box, source, width, height, [samples[item.sample] for item in group])
    return DiscoveredTarget(box, pts, crop, len(samples), len(group))
