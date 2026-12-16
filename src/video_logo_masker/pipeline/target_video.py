"""Process one explicitly identified target using a bounded frame pipeline."""

from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from time import perf_counter
from typing import cast

from video_logo_masker.core.enums import ScreenCorner
from video_logo_masker.core.exceptions import ConfigurationError, ModelError
from video_logo_masker.core.models import BoundingBox, VideoFrame, VideoMetadata
from video_logo_masker.core.interfaces import Masker
from video_logo_masker.tracking.gap_bridge import MaskObservation, bridge_short_gaps
from video_logo_masker.tracking.geometry import iou
from video_logo_masker.video.decoder import sample_frames
from video_logo_masker.video.roundtrip import round_trip


@dataclass(frozen=True, slots=True)
class ReferenceSearch:
    minimum_scale: float = 0.5
    maximum_scale: float = 2.0
    scale_steps: int = 9
    confidence: float = 0.82
    ambiguity_margin: float = 0.04
    samples: int = 8
    global_every: int = 5
    features: bool = True
    bridge_gap_ms: int = 0

    def __post_init__(self) -> None:
        if not 0.05 <= self.minimum_scale <= self.maximum_scale <= 20:
            raise ConfigurationError("Reference scales must be ordered and in [0.05, 20]")
        if not 2 <= self.scale_steps <= 32 or not 0 <= self.samples <= 32 or self.global_every < 1:
            raise ConfigurationError("Use 2–32 scale steps, 0–32 samples and a positive global interval")
        if not 0.5 <= self.confidence <= 1 or not 0 <= self.ambiguity_margin <= 0.2:
            raise ConfigurationError("Use confidence in [0.5, 1] and ambiguity margin in [0, 0.2]")
        if self.bridge_gap_ms < 0:
            raise ConfigurationError("The mask gap duration must be nonnegative")


def process_reference(
    input_path: Path,
    output_path: Path,
    *,
    reference: Path | None,
    search: ReferenceSearch,
    masker: Masker,
    tolerance: Fraction,
    scene_threshold: float,
    discovery_samples: int = 32,
    search_region: ScreenCorner | None = None,
) -> dict[str, object]:
    """Locate and mask at most one region per frame from trusted reference pixels."""
    import cv2
    import numpy as np

    from video_logo_masker.detection.candidate_roles import CandidateRoles
    from video_logo_masker.detection.corner_discovery import (
        MIN_CORNER_EDGE_SCORE,
        CornerTarget,
        discover_in_corner,
        discover_on_border,
        discover_wordmark,
    )
    from video_logo_masker.detection.discovery import (
        DiscoveredTarget,
        TargetNotFound,
        discover_target,
    )
    from video_logo_masker.detection.reference import ReferenceMatch, ReferenceMatcher
    from video_logo_masker.detection.visibility import LogoEdges, Visibility
    from video_logo_masker.tracking.lifecycle import LogoLifecycle
    from video_logo_masker.tracking.optical_flow import Gray, grayscale, scene_signature

    started = perf_counter()
    discovery_report: dict[str, object] = {}
    matcher: ReferenceMatcher | None = None
    corner_target: CornerTarget | None = None
    anchors: list[tuple[Fraction, BoundingBox]] = []
    sampled_pts: set[Fraction] = set()
    initial_seconds = local_seconds = global_seconds = 0.0
    global_searches = local_searches = frames_processed = masked_frames = feature_frames = 0
    bridged_frames = 0
    held_frames = 0
    states: Counter[str] = Counter()
    visibility_frames: Counter[str] = Counter()
    lifecycle = LogoLifecycle()

    def prepare(source: VideoMetadata) -> None:
        nonlocal initial_seconds, matcher, corner_target
        before = perf_counter()
        image: Path | Gray
        if reference is None:
            if not 8 <= discovery_samples <= 48:
                raise ConfigurationError("Use 8–48 discovery samples for automatic target discovery")
            if not search.minimum_scale <= 1 <= search.maximum_scale:
                raise ConfigurationError("Automatic discovery requires the scale range to include 1")
            discovery: DiscoveredTarget | CornerTarget
            roles = CandidateRoles(source)
            if search_region is not None:
                corner_target = discovery = discover_in_corner(source, discovery_samples, search_region, roles)
                discovery_report["strategy"] = "corner"
            else:
                try:
                    discovery = discover_target(source, discovery_samples, roles)
                    discovery_report["strategy"] = "full-frame"
                except TargetNotFound:
                    try:
                        discovery = discover_on_border(source, discovery_samples, roles)
                        discovery_report["strategy"] = "high-resolution-border"
                    except TargetNotFound:
                        discovery = discover_wordmark(source, discovery_samples, roles)
                        discovery_report["strategy"] = "high-resolution-wordmark"
                if 3 * discovery.supporting_samples < 2 * discovery.samples:
                    try:
                        wordmark = discover_wordmark(source, discovery_samples, roles)
                    except TargetNotFound:
                        pass
                    else:
                        if wordmark.supporting_samples >= discovery.supporting_samples + 3:
                            discovery = wordmark
                            discovery_report["strategy"] = "high-resolution-wordmark"
            discovery_report.update(roles.report())
            discovery_report.update({
                "seed_box": asdict(discovery.box), "seed_pts_seconds": str(discovery.pts),
                "frames_sampled": discovery.samples, "supporting_frames": discovery.supporting_samples,
            })
            strategy = discovery_report["strategy"]
            if strategy == "full-frame":
                reason = (
                    "Recurring edges at this location appeared across changing backgrounds; "
                    "the strongest eligible group had no similarly strong competing group."
                )
            elif strategy == "high-resolution-wordmark":
                reason = (
                    "A wide graphic on a border strip persisted in at least two thirds of samples; "
                    "it was the strongest eligible wordmark candidate."
                )
            elif strategy == "corner":
                reason = (
                    "Recurring edges in the requested corner had the strongest eligible "
                    "sample support without a comparable competing candidate."
                )
            else:
                reason = (
                    "Recurring edges in a high-resolution border tile had the strongest eligible "
                    "sample support without a comparable competing candidate."
                )
            discovery_report["selection_reason"] = reason
            if search_region is not None:
                discovery_report["search_region"] = search_region.value
            if isinstance(discovery, CornerTarget):
                corner_target = discovery
                initial_seconds = perf_counter() - before
                return
            image = discovery.crop
            anchors.append((discovery.pts, discovery.box))
        else:
            image = reference
        matcher = ReferenceMatcher(
            image, minimum_scale=search.minimum_scale, maximum_scale=search.maximum_scale,
            scale_steps=search.scale_steps, ambiguity_margin=search.ambiguity_margin, features=search.features,
        )
        if source.duration is not None and source.duration > 0 and search.samples:
            start = source.start_time or Fraction()
            for phase in (0, 1):
                times = (
                    start + source.duration * Fraction(2 * index + phase, 2 * search.samples)
                    for index in range(search.samples)
                )
                for frame in sample_frames(source, times):
                    pts = frame.timestamp.seconds
                    if pts in sampled_pts:
                        continue
                    sampled_pts.add(pts)
                    candidate = matcher.global_search(grayscale(frame), search.confidence)
                    if candidate is not None:
                        anchors.append((pts, candidate.bbox))
                if len(anchors) >= 2:
                    break
        initial_seconds = perf_counter() - before

    def locate(frames: Iterator[VideoFrame]) -> Iterator[MaskObservation]:
        nonlocal global_searches, local_searches, frames_processed, feature_frames
        nonlocal local_seconds, global_seconds, held_frames
        assert matcher is not None or corner_target is not None
        signature = None
        last_search = -search.global_every
        last_box: BoundingBox | None = None
        last_seen: Fraction | None = None
        stable_hits = contradictions = 0

        def render(frame: VideoFrame, match: ReferenceMatch | None) -> MaskObservation:
            nonlocal last_box, last_seen, stable_hits, contradictions, held_frames
            if match is not None:
                stable_hits = (stable_hits + 1 if last_box is not None and iou(last_box, match.bbox) >= 0.85 else 1)
                last_box = match.bbox if match.unclipped is None or match.unclipped == match.bbox else None
                last_seen = frame.timestamp.seconds
                contradictions = 0
                visibility_frames["present"] += 1
                return MaskObservation(frame, match.bbox)

            status = Visibility.UNCERTAIN
            if (last_box is not None and last_seen is not None and stable_hits >= 2
                    and frame.timestamp.seconds - last_seen <= Fraction(5, 4)):
                region = corner_target.evidence_box if corner_target is not None else last_box
                shape = (region.x2 - region.x1, region.y2 - region.y1)
                edges: LogoEdges | None
                if corner_target is not None:
                    edges = corner_target.evidence
                else:
                    assert matcher is not None
                    edges = matcher.visibility_edges(*shape)
                if edges is not None:
                    pixels = np.frombuffer(frame.pixels, np.uint8).reshape(frame.height, frame.width, 3)
                    crop = cast(Gray, cv2.cvtColor(
                        pixels[region.y1:region.y2, region.x1:region.x2], cv2.COLOR_RGB2GRAY,
                    ))
                    status = edges.visibility(crop)
            contradictions = contradictions + 1 if status is Visibility.CONTRADICTED else 0
            if contradictions >= 3:
                stable_hits = 0
                visibility_frames["confirmed_absent"] += 1
                return MaskObservation(frame, None, breaks_bridge=True)
            if status in {Visibility.PRESENT, Visibility.FAINT}:
                held_frames += 1
                visibility_frames["held"] += 1
                return MaskObservation(frame, last_box, held=True)
            visibility_frames["uncertain"] += 1
            return MaskObservation(frame, None)

        for frame in frames:
            before = perf_counter()
            rgb = np.frombuffer(frame.pixels, np.uint8).reshape(frame.height, frame.width, 3)
            if corner_target is not None:
                box = corner_target.evidence_box
                crop = cast(Gray, cv2.cvtColor(rgb[box.y1:box.y2, box.x1:box.x2], cv2.COLOR_RGB2GRAY))
                score = corner_target.evidence.score(crop)
                match = ReferenceMatch(corner_target.box, score) if score >= MIN_CORNER_EDGE_SCORE else None
                local_seconds += perf_counter() - before
                local_searches += 1
                states[lifecycle.update(match).value] += 1
                frames_processed += 1
                yield render(frame, match)
                continue
            assert matcher is not None
            step_y, step_x = max(1, frame.height // 96), max(1, frame.width // 144)
            thumbnail = cast(Gray, cv2.cvtColor(rgb[::step_y, ::step_x], cv2.COLOR_RGB2GRAY))
            current = scene_signature(thumbnail)
            cut = signature is not None and (
                np.abs(current.astype(np.int16) - signature).mean() / 255 >= scene_threshold
            )
            signature = current
            prior = lifecycle.last
            match = None
            if not cut and prior is not None and prior.unclipped is None:
                box = prior.bbox
                crop = cast(Gray, cv2.cvtColor(rgb[box.y1:box.y2, box.x1:box.x2], cv2.COLOR_RGB2GRAY))
                match = matcher.verify_fixed(crop, box, max(0.5, search.confidence - 0.04))
            image = None
            if not cut and prior is not None:
                local_searches += 1
                if match is None:
                    image = grayscale(frame)
                    box = prior.unclipped or prior.bbox
                    match = matcher.local(image, box, max(0.5, search.confidence - 0.04))
                    if match is None:
                        match = matcher.feature_search(image, box)
            if not cut and match is None and prior is None and anchors:
                image = grayscale(frame)
                timestamp = frame.timestamp.seconds
                _, box = min(anchors, key=lambda anchor: abs(anchor[0] - timestamp))
                local_searches += 1
                match = matcher.local(image, box, search.confidence, wide=True)
                if match is None:
                    match = matcher.feature_search(image, box)
            local_seconds += perf_counter() - before
            if match is None and (cut or prior is not None or frame.index - last_search >= search.global_every):
                before = perf_counter()
                if image is None:
                    image = grayscale(frame)
                match = matcher.global_search(image, search.confidence)
                global_seconds += perf_counter() - before
                last_search = frame.index
                global_searches += 1

            states[lifecycle.update(match).value] += 1
            frames_processed += 1
            if match is not None:
                feature_frames += int(match.feature_based)
            yield render(frame, match)

    def transform(frames: Iterator[VideoFrame]) -> Iterator[VideoFrame]:
        nonlocal masked_frames, bridged_frames
        for frame, box, bridged in bridge_short_gaps(
            locate(frames), Fraction(search.bridge_gap_ms, 1000), output_path.absolute().parent,
        ):
            masked_frames += int(box is not None)
            bridged_frames += int(bridged)
            yield masker.apply(frame, box) if box is not None else frame
        if reference is None and not masked_frames:
            raise ModelError("The discovered graphic could not be verified in the output timeline")

    source = round_trip(input_path, output_path, tolerance=tolerance, transform_frames=transform, prepare=prepare)
    elapsed = perf_counter() - started
    return {
        "frames_processed": frames_processed,
        "masked_frames": masked_frames,
        "bridged_frames": bridged_frames,
        "visibility_held_frames": held_frames,
        "visibility_frames": dict(visibility_frames),
        "feature_matched_frames": feature_frames,
        "target_found": bool(masked_frames),
        "state_frames": dict(states),
        "samples_checked": len(sampled_pts),
        "sample_matches": len(anchors),
        "global_searches": global_searches,
        "local_searches": local_searches,
        "initial_detection_seconds": initial_seconds,
        "local_verification_seconds": local_seconds,
        "global_redetection_seconds": global_seconds,
        "elapsed_seconds": elapsed,
        "media_pipeline_seconds": elapsed - initial_seconds - local_seconds - global_seconds,
        "media_seconds": float(source.duration) if source.duration is not None else None,
        **({"discovery": discovery_report} if reference is None else {}),
    }


def process_manual(
    input_path: Path,
    output_path: Path,
    *,
    box: BoundingBox,
    intervals: tuple[tuple[Fraction, Fraction], ...],
    masker: Masker,
    tolerance: Fraction,
) -> dict[str, object]:
    """Mask a supplied original-frame box for the requested presentation intervals."""
    started = perf_counter()
    frames_processed = masked_frames = 0

    def prepare(source: VideoMetadata) -> None:
        if box.clipped(source.width, source.height) is None:
            raise ConfigurationError("The manual box falls completely outside the source frame")

    def transform(frames: Iterator[VideoFrame]) -> Iterator[VideoFrame]:
        nonlocal frames_processed, masked_frames
        origin = None
        for frame in frames:
            if origin is None:
                origin = frame.timestamp.seconds
            time = frame.timestamp.seconds - origin
            frames_processed += 1
            if not intervals or any(start <= time < end for start, end in intervals):
                masked_frames += 1
                yield masker.apply(frame, box)
            else:
                yield frame

    source = round_trip(input_path, output_path, tolerance=tolerance, transform_frames=transform, prepare=prepare)
    return {
        "frames_processed": frames_processed,
        "masked_frames": masked_frames,
        "elapsed_seconds": perf_counter() - started,
        "media_seconds": float(source.duration) if source.duration is not None else None,
    }
