"""Validate detections against the frame they will be applied to."""

from collections.abc import Sequence
from dataclasses import replace

from video_logo_masker.core.models import LogoDetection, VideoFrame


def validate_detections(
    frame: VideoFrame, detections: Sequence[LogoDetection]
) -> tuple[LogoDetection, ...]:
    """Keep generic logo detections for this frame and clip them to the image."""
    valid = []
    for detection in detections:
        if detection.frame_index != frame.index or detection.class_id != 0:
            continue
        clipped = detection.bbox.clipped(frame.width, frame.height)
        if clipped is not None:
            valid.append(replace(detection, bbox=clipped))
    return tuple(valid)
