from fractions import Fraction

import pytest

from video_logo_masker.config.settings import TrackingSettings
from video_logo_masker.core.enums import TrackState
from video_logo_masker.core.models import BoundingBox, LogoDetection, Track, VideoFrame, VideoTimestamp
from video_logo_masker.tracking.geometry import iou
from video_logo_masker.tracking.scheduler import DetectionScheduler


def _frame(index: int, box: BoundingBox | None = None, *, pts: int | None = None, bg: int = 20) -> VideoFrame:
    width, height = 96, 64
    pixels = bytearray([bg]) * (width * height * 3)
    if box is not None:
        for row in range(box.y1, box.y2):
            start = (row * width + box.x1) * 3
            pixels[start:start + 3 * (box.x2 - box.x1)] = bytes((255, 150, 75)) * (box.x2 - box.x1)
    timestamp = VideoTimestamp(index * 40 if pts is None else pts, Fraction(1, 1000))
    return VideoFrame(index, width, height, timestamp, bytes(pixels))


def test_flow_propagates_moving_box_and_keeps_identity_on_detection():
    pytest.importorskip("cv2")
    from video_logo_masker.tracking.tracker import OpticalFlowTracker

    tracker = OpticalFlowTracker(TrackingSettings())
    start, moved = BoundingBox(16, 20, 40, 39), BoundingBox(22, 23, 46, 42)
    tracker.initialize(_frame(0, start), [LogoDetection(0, start, 1.0)])
    first, = tracker.get_active_tracks()
    assert first.state is TrackState.NEW
    tracker.update(_frame(1, moved, pts=60))
    carried, = tracker.get_active_tracks()
    assert carried.id == first.id
    assert carried.state is TrackState.ACTIVE
    assert iou(carried.bbox, moved) > 0.75
    assert not tracker.needs_redetection()

    tracker.update(_frame(1, moved, pts=60), [LogoDetection(1, moved, 0.9), LogoDetection(1, moved, 0.7)])
    refreshed, = tracker.get_active_tracks()
    assert refreshed.id == first.id
    assert refreshed.bbox == moved
    assert refreshed.last_detection_frame == 1


def test_lost_track_suppresses_mask_recovers_and_eventually_expires():
    pytest.importorskip("cv2")
    from video_logo_masker.tracking.tracker import OpticalFlowTracker

    tracker = OpticalFlowTracker(TrackingSettings(max_missing_frames=2))
    bbox = BoundingBox(16, 20, 40, 39)
    tracker.initialize(_frame(0, bbox), [LogoDetection(0, bbox, 1.0)])
    first, = tracker.get_active_tracks()

    tracker.update(_frame(1))
    assert tracker.needs_redetection()
    assert not tracker.get_active_tracks()
    assert tracker.get_lost_tracks()[0].state is TrackState.UNCERTAIN
    tracker.update(_frame(1), ())
    assert tracker.get_lost_tracks()[0].state is TrackState.LOST

    tracker.update(_frame(2, bbox), [LogoDetection(2, bbox, 1.0)])
    recovered, = tracker.get_active_tracks()
    assert recovered.id == first.id
    assert recovered.state is TrackState.RECOVERY
    for i in (3, 4, 5):
        tracker.update(_frame(i), ())
    assert not tracker.get_active_tracks()
    assert not tracker.get_lost_tracks()
    tracker.update(_frame(6, bbox), [LogoDetection(6, bbox, 1.0)])
    assert tracker.get_active_tracks()[0].id != first.id


def test_scene_cut_discards_old_tracks_and_requests_same_frame_detection():
    pytest.importorskip("cv2")
    from video_logo_masker.tracking.tracker import OpticalFlowTracker

    tracker = OpticalFlowTracker(TrackingSettings())
    bbox = BoundingBox(16, 20, 40, 39)
    tracker.initialize(_frame(0, bbox), [LogoDetection(0, bbox, 1.0)])
    old, = tracker.get_active_tracks()
    cut = _frame(1, bbox, bg=210)
    tracker.update(cut)
    assert tracker.needs_redetection()
    assert not tracker.get_active_tracks()
    assert not tracker.get_lost_tracks()
    tracker.update(cut, [LogoDetection(1, bbox, 1.0)])
    assert tracker.get_active_tracks()[0].id != old.id
    assert not tracker.needs_redetection()


def test_scheduler_distinguishes_motion_stability_and_vfr_deadline():
    settings = TrackingSettings(stable_interval=5, moving_interval=2, max_detection_interval_ms=200)
    scheduler = DetectionScheduler(settings)
    stationary = BoundingBox(10, 10, 22, 24)
    moved = BoundingBox(18, 10, 30, 24)
    track = Track(1, stationary, TrackState.ACTIVE, 1.0, 0)
    assert scheduler.due(_frame(0), (), False)
    scheduler.record_detection(_frame(0))
    scheduler.record_frame(_frame(1), (track,))

    assert not scheduler.due(_frame(2), (track,), False)
    assert scheduler.due(_frame(2), (Track(1, moved, TrackState.ACTIVE, 1.0, 2),), False)
    assert scheduler.due(_frame(2, pts=240), (track,), False)
    assert scheduler.due(_frame(2), (track,), True)
