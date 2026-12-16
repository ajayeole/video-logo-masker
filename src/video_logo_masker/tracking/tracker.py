"""Track lifecycle, one-to-one association, and recovery between detector calls."""

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from video_logo_masker.config.settings import TrackingSettings
from video_logo_masker.core.enums import TrackState
from video_logo_masker.core.exceptions import VideoError
from video_logo_masker.core.models import BoundingBox, LogoDetection, Track, VideoFrame
from video_logo_masker.tracking.geometry import box_at, iou
from video_logo_masker.tracking.kalman import BoxFilter, State, measurement
from video_logo_masker.tracking.optical_flow import Gray, estimate_motion, grayscale, scene_signature

_MASKABLE = {TrackState.NEW, TrackState.ACTIVE, TrackState.RECOVERY}


@dataclass(slots=True)
class _Track:
    id: int
    bbox: BoundingBox
    region: State
    filter: BoxFilter
    last_detection_frame: int
    state: TrackState
    confidence: float


def _unique(detections: Sequence[LogoDetection]) -> list[LogoDetection]:
    unique: list[LogoDetection] = []
    for item in sorted(detections, key=lambda detection: -detection.confidence):
        if all(iou(item.bbox, seen.bbox) < 0.85 for seen in unique):
            unique.append(item)
    return unique


class OpticalFlowTracker:
    """Use supported local flow for live masks and Kalman predictions for recovery."""

    def __init__(self, settings: TrackingSettings) -> None:
        self._settings = settings
        self.reset()

    def reset(self) -> None:
        """Forget all tracks and frame history before starting another video."""
        self._tracks: dict[int, _Track] = {}
        self._previous: Gray | None = None
        self._signature: Gray | None = None
        self._last_pts: Fraction | None = None
        self._index = -1
        self._next_id = 1
        self._redetection = False

    def initialize(self, frame: VideoFrame, detections: Sequence[LogoDetection]) -> None:
        """Start a new sequence using detections from its first frame."""
        self.reset()
        self.update(frame, detections)

    def update(self, frame: VideoFrame, detections: Sequence[LogoDetection] | None = None) -> None:
        """Advance temporal state once. An update on the same frame may supply fresh detections."""
        pts = frame.timestamp.seconds
        if frame.index == self._index and pts == self._last_pts and detections is not None:
            self._associate(detections)
            return
        if frame.index <= self._index or (self._last_pts is not None and pts <= self._last_pts):
            raise VideoError("Tracking requires increasing frame indices and presentation timestamps")

        current = grayscale(frame)
        signature = scene_signature(current)
        scene_cut = self._signature is not None and (
            np.abs(signature.astype(np.int16) - self._signature).mean() / 255
            >= self._settings.scene_threshold
        )
        self._redetection = bool(scene_cut)
        self._index = frame.index
        if scene_cut:
            self._tracks.clear()
        elif self._previous is not None and self._last_pts is not None:
            self._advance(frame, self._previous, current, float(pts - self._last_pts))
        self._previous, self._signature, self._last_pts = current, signature, pts
        if detections is not None:
            self._associate(detections)

    def _advance(self, frame: VideoFrame, previous: Gray, current: Gray, elapsed: float) -> None:
        for track in tuple(self._tracks.values()):
            if track.state is TrackState.COMPLETED:
                del self._tracks[track.id]
                continue
            age = frame.index - track.last_detection_frame
            if age > self._settings.max_missing_frames:
                self._redetection |= track.state in _MASKABLE
                track.state = TrackState.COMPLETED
                continue
            predicted = track.filter.predict(elapsed)
            motion = (
                estimate_motion(previous, current, track.bbox) if track.state in _MASKABLE else None
            )
            supported = motion is not None and motion.confidence >= self._settings.confidence_threshold
            if supported and motion is not None:
                observed = track.region + np.array([motion.dx, motion.dy, 0, 0], dtype=np.float32)
                observed[2:] *= motion.scale
                predicted = track.filter.correct(observed)
                track.confidence = motion.confidence
            box = box_at(*predicted, frame.width, frame.height)
            if box is not None:
                track.bbox, track.region = box, predicted
            if supported and box is not None and age < self._settings.max_missing_frames:
                track.state = TrackState.ACTIVE
            elif track.state in _MASKABLE:
                track.state = TrackState.UNCERTAIN
                track.confidence = 0.0
                self._redetection = True
            if box is None:
                track.state = TrackState.LOST

    def _associate(self, detections: Sequence[LogoDetection]) -> None:
        candidates = _unique(detections)
        matches = []
        for track in self._tracks.values():
            if track.state is TrackState.COMPLETED:
                continue
            for index, detection in enumerate(candidates):
                overlap = iou(track.bbox, detection.bbox)
                if overlap >= self._settings.association_iou:
                    matches.append((-overlap, track.id, index))
        used_tracks: set[int] = set()
        used_detections: set[int] = set()
        for _, track_id, index in sorted(matches):
            if track_id in used_tracks or index in used_detections:
                continue
            track, detection = self._tracks[track_id], candidates[index]
            recovered = track.state in {TrackState.UNCERTAIN, TrackState.LOST}
            track.state = TrackState.RECOVERY if recovered else TrackState.ACTIVE
            track.bbox = detection.bbox
            track.region = measurement(detection.bbox)
            if recovered:
                track.filter = BoxFilter(detection.bbox)
            else:
                track.filter.predict(0.0)
                track.filter.correct(track.region)
            track.confidence, track.last_detection_frame = detection.confidence, self._index
            used_tracks.add(track_id)
            used_detections.add(index)
        for track in self._tracks.values():
            if track.state is TrackState.UNCERTAIN:
                track.state = TrackState.LOST
        for index, detection in enumerate(candidates):
            if index not in used_detections:
                box = detection.bbox
                self._tracks[self._next_id] = _Track(
                    self._next_id, box, measurement(box), BoxFilter(box), self._index,
                    TrackState.NEW, detection.confidence,
                )
                self._next_id += 1
        self._redetection = False

    def get_active_tracks(self) -> tuple[Track, ...]:
        """Return only tracks with evidence sufficient to mask this frame."""
        return self._snapshots(_MASKABLE)

    def get_lost_tracks(self) -> tuple[Track, ...]:
        """Return track candidates still eligible for recovery."""
        return self._snapshots({TrackState.UNCERTAIN, TrackState.LOST})

    def _snapshots(self, states: set[TrackState]) -> tuple[Track, ...]:
        return tuple(
            Track(track.id, track.bbox, track.state, track.confidence, self._index, track.last_detection_frame)
            for track in self._tracks.values() if track.state in states
        )

    def needs_redetection(self) -> bool:
        """Flag a scene cut, weak flow, or expired detection support."""
        return self._redetection
