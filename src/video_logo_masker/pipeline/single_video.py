"""Run logo detection and masking on every frame of one MP4."""

from collections.abc import Callable, Iterator
from fractions import Fraction
from pathlib import Path
from time import perf_counter

from video_logo_masker.config.settings import TrackingSettings
from video_logo_masker.core.exceptions import ConfigurationError, ModelError, VideoError
from video_logo_masker.core.interfaces import JobContext, LogoDetector, LogoSegmenter, LogoTracker, Masker
from video_logo_masker.core.models import ProcessingMetrics, VideoFrame
from video_logo_masker.detection.validation import validate_detections
from video_logo_masker.monitoring.overlays import write_overlay
from video_logo_masker.tracking.scheduler import DetectionScheduler
from video_logo_masker.video.roundtrip import round_trip


def process_video(
    input_path: Path,
    output_path: Path,
    *,
    detector: LogoDetector,
    masker: Masker,
    expected_frames: int | None = None,
    tolerance: Fraction = Fraction(1, 200),
    debug_dir: Path | None = None,
    debug_every: int = 10,
    tracker: LogoTracker | None = None,
    tracking_settings: TrackingSettings = TrackingSettings(),
    verify_frame: Callable[[VideoFrame], None] | None = None,
    job_context: JobContext | None = None,
    segmenter: LogoSegmenter | None = None,
    segmentation_max_gap: int = 3,
) -> ProcessingMetrics:
    """Apply all validated detections from a loaded detector and publish a validated MP4."""
    if segmenter is not None and (tracker is None or segmentation_max_gap < 1):
        raise ConfigurationError("Prompted recovery requires tracking and a positive frame limit")
    if debug_every <= 0:
        raise VideoError("Debug frame interval must be positive")
    if debug_dir is not None:
        try:
            debug_path = debug_dir.resolve()
            output = output_path.resolve()
        except (OSError, RuntimeError) as exc:
            raise VideoError(f"Cannot resolve the debug directory or output path: {exc}") from exc
        if debug_path == output or debug_path in output.parents:
            raise VideoError("Debug directory cannot contain or coincide with the output path")
    started = perf_counter()
    frames_processed = count = detector_calls = emergency_calls = losses = 0
    segmentation_attempts = segmentation_recoveries = 0
    lost_ids: set[int] = set()
    scheduler = DetectionScheduler(tracking_settings)

    def mask_frames(frames: Iterator[VideoFrame]) -> Iterator[VideoFrame]:
        nonlocal frames_processed, count, detector_calls, emergency_calls, losses, lost_ids
        nonlocal segmentation_attempts, segmentation_recoveries
        if tracker is not None:
            tracker.reset()
        if debug_dir is not None:
            try:
                debug_dir.mkdir(parents=True, exist_ok=False)
            except OSError as exc:
                raise VideoError(f"Cannot create new debug directory {debug_dir}: {exc}") from exc
        for frame in frames:
            if verify_frame is not None:
                verify_frame(frame)
            tracks = ()
            emergency = False
            if tracker is not None:
                tracker.update(frame)
                tracks = tuple(tracker.get_active_tracks())
                emergency = tracker.needs_redetection()
            detections = ()
            ran_detection = tracker is None or scheduler.due(frame, tracks, emergency)
            if ran_detection:
                detections = validate_detections(frame, detector.detect(frame))
                detector_calls += 1
                emergency_calls += int(emergency)
                if tracker is not None:
                    scheduler.record_detection(frame)
                    tracker.update(frame, detections)
            if tracker is not None:
                tracks = tuple(tracker.get_active_tracks())
                scheduler.record_frame(frame, tracks)
                lost_tracks = tracker.get_lost_tracks()
                now_lost = {track.id for track in lost_tracks}
                losses += len(now_lost - lost_ids)
                lost_ids = now_lost
            if debug_dir is not None and frame.index % debug_every == 0:
                write_overlay(debug_dir, frame, detections, tracks)
            boxes = [item.bbox for item in (detections if tracker is None else tracks)]
            if segmenter is not None and tracker is not None and ran_detection:
                recent = [
                    track for track in lost_tracks
                    if frame.index - track.last_detection_frame <= segmentation_max_gap
                ]
                for track in sorted(recent, key=lambda track: (-track.last_detection_frame, track.id))[:2]:
                    segmentation_attempts += 1
                    recovered = segmenter.refine_bbox(frame, track.bbox)
                    if recovered is not None:
                        boxes.append(recovered)
                        segmentation_recoveries += 1
            masked = masker.apply_many(frame, boxes)
            count += len(detections)
            frames_processed += 1
            yield masked
        if expected_frames is not None and expected_frames != frames_processed:
            raise ModelError(f"Expected annotations for {frames_processed} frames, found {expected_frames}")

    try:
        source = round_trip(
            input_path, output_path, tolerance=tolerance, transform_frames=mask_frames,
            job_context=job_context, prepare=segmenter.initialize_video if segmenter else None,
        )
    finally:
        if segmenter is not None:
            segmenter.reset()
    return ProcessingMetrics(
        elapsed_seconds=perf_counter() - started,
        media_seconds=None if source.duration is None else float(source.duration),
        detections=count,
        frames_processed=frames_processed,
        detector_calls=detector_calls,
        redetections=max(0, detector_calls - 1) if tracker is not None else 0,
        emergency_redetections=emergency_calls,
        lost_tracks=losses,
        segmentation_attempts=segmentation_attempts,
        segmentation_recoveries=segmentation_recoveries,
    )
