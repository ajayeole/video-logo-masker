"""Deterministically replay per-frame fixture annotations as mock detections."""

import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from video_logo_masker.core.exceptions import ModelError
from video_logo_masker.core.models import BoundingBox, LogoDetection, ValidationReport, VideoFrame


@dataclass(frozen=True, slots=True)
class _AnnotatedFrame:
    time: Fraction
    detections: tuple[LogoDetection, ...]


def _parse_frame(record: dict[str, Any], index: int) -> _AnnotatedFrame:
    frame_index = record["frame_index"]
    if type(frame_index) is not int or frame_index != index:
        raise ValueError("mock frame indices must be contiguous and start at zero")
    timestamp = record["timestamp"]
    pts, units = timestamp["pts"], timestamp["time_base"]
    if type(pts) is not int or not isinstance(units, str):
        raise ValueError("mock timestamp needs integer PTS and a rational time-base string")
    time_base = Fraction(units)
    if time_base <= 0:
        raise ValueError("mock timestamp needs integer PTS and a positive time base")
    logos = record["logos"]
    if not isinstance(logos, list):
        raise ValueError("logos must be an array")
    detections = tuple(
        LogoDetection(index, BoundingBox(**logo["bbox"]), confidence=1.0, source="mock")
        for logo in logos
    )
    return _AnnotatedFrame(pts * time_base, detections)


class MockLogoDetector:
    """Replay the supplied timestamped JSON without inspecting pixels."""

    def __init__(self, annotations: Path) -> None:
        self._path = annotations
        self._frames: tuple[_AnnotatedFrame, ...] | None = None

    def load(self) -> None:
        """Read and validate the fixture manifest before processing."""
        self._frames = None
        try:
            frames = json.loads(self._path.read_text(encoding="utf-8"))["frames"]
            if not isinstance(frames, list) or not frames:
                raise ValueError("frames must be a nonempty array")
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise ModelError(f"Cannot load mock detections from {self._path}: {exc}") from exc
        parsed = []
        for index, record in enumerate(frames):
            try:
                frame = _parse_frame(record, index)
                if parsed and frame.time <= parsed[-1].time:
                    raise ValueError("mock timestamps must increase")
                parsed.append(frame)
            except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
                raise ModelError(f"Invalid mock detection frame {index} in {self._path}: {exc}") from exc
        self._frames = tuple(parsed)

    @property
    def frame_count(self) -> int:
        """Return the exact number of annotated frames."""
        if self._frames is None:
            raise ModelError("Mock detector is not loaded")
        return len(self._frames)

    def validate_frame(self, frame: VideoFrame) -> None:
        """Verify manifest alignment even on frames where detection is skipped."""
        if self._frames is None:
            raise ModelError("Mock detector is not loaded")
        if frame.index >= len(self._frames):
            raise ModelError(f"Missing mock detections for frame {frame.index}")
        annotation = self._frames[frame.index]
        if frame.timestamp.seconds != annotation.time:
            raise ModelError(f"Mock detection timestamp does not match video at frame {frame.index}")

    def detect(self, frame: VideoFrame) -> tuple[LogoDetection, ...]:
        """Return the fixture boxes after matching the frame index and PTS."""
        self.validate_frame(frame)
        assert self._frames is not None
        return self._frames[frame.index].detections

    def health_check(self) -> ValidationReport:
        """Report whether fixture annotations are loaded."""
        return ValidationReport(errors=("Mock detector is not loaded",) if self._frames is None else ())

    def close(self) -> None:
        """Release the loaded annotations."""
        self._frames = None
