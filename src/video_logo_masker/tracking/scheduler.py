"""Schedule detection using frame counts, presentation times, and observed motion."""

from fractions import Fraction

from video_logo_masker.config.settings import TrackingSettings
from video_logo_masker.core.models import Track, VideoFrame


def _edge_motion(current: Track, previous: Track) -> int:
    a, b = current.bbox, previous.bbox
    return max(abs(a.x1 - b.x1), abs(a.y1 - b.y1), abs(a.x2 - b.x2), abs(a.y2 - b.y2))


class DetectionScheduler:
    """Detect immediately on emergencies and cap gaps by both frames and media time."""

    def __init__(self, settings: TrackingSettings) -> None:
        self._settings = settings
        self._last_detection: tuple[int, Fraction] | None = None
        self._previous_time: Fraction | None = None
        self._previous_tracks: dict[int, Track] = {}

    def due(self, frame: VideoFrame, tracks: tuple[Track, ...], emergency: bool) -> bool:
        """Decide whether to detect before masking the current frame."""
        if emergency or self._last_detection is None:
            return True
        index, time = self._last_detection
        now = frame.timestamp.seconds
        if now - time >= Fraction(self._settings.max_detection_interval_ms, 1000):
            return True
        if self._settings.fixed_interval is not None:
            return frame.index - index >= self._settings.fixed_interval
        interval = self._settings.initial_interval
        if tracks and self._previous_time is not None:
            elapsed = float(now - self._previous_time)
            moving = any(
                _edge_motion(track, self._previous_tracks[track.id]) > self._settings.motion_threshold * elapsed
                for track in tracks if track.id in self._previous_tracks
            )
            interval = self._settings.moving_interval if moving else self._settings.stable_interval
        return frame.index - index >= interval

    def record_detection(self, frame: VideoFrame) -> None:
        """Record the most recent detector invocation."""
        self._last_detection = frame.index, frame.timestamp.seconds

    def record_frame(self, frame: VideoFrame, tracks: tuple[Track, ...]) -> None:
        """Save final track positions for the next motion comparison."""
        self._previous_time = frame.timestamp.seconds
        self._previous_tracks = {track.id: track for track in tracks}
