from fractions import Fraction

import pytest

from video_logo_masker.core.models import BoundingBox, LogoDetection, VideoFrame, VideoTimestamp


def test_box_clipping_uses_exclusive_right_and_bottom():
    assert BoundingBox(-2, 3, 10, 12).clipped(8, 9) == BoundingBox(0, 3, 8, 9)
    assert BoundingBox(8, 3, 10, 7).clipped(8, 9) is None
    with pytest.raises(ValueError, match="positive width and height"):
        BoundingBox(3, 3, 3, 4)


def test_frame_has_exact_presentation_time_and_rgb_storage():
    timestamp = VideoTimestamp(1001, Fraction(1, 30_000), duration=1001)
    frame = VideoFrame(0, 2, 3, timestamp, bytes(18))

    assert frame.timestamp.seconds == Fraction(1001, 30_000)
    assert frame.timestamp.duration == 1001
    with pytest.raises(ValueError, match="time base must be positive"):
        VideoTimestamp(0, Fraction(0))
    with pytest.raises(ValueError, match="RGB bytes"):
        VideoFrame(0, 2, 3, timestamp, bytes(17))


def test_unknown_logo_identity_is_valid_and_confidence_is_checked():
    bbox = BoundingBox(0, 0, 1, 1)
    assert LogoDetection(0, bbox, 0.5).logo_name is None
    with pytest.raises(ValueError, match="confidence"):
        LogoDetection(0, bbox, float("nan"))
