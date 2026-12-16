import json
from fractions import Fraction

import pytest

from video_logo_masker.core.exceptions import ModelError
from video_logo_masker.core.models import BoundingBox, LogoDetection, VideoFrame, VideoTimestamp
from video_logo_masker.detection.mock import MockLogoDetector
from video_logo_masker.detection.validation import validate_detections


def test_generic_detections_are_clipped_and_filtered_for_current_frame():
    frame = VideoFrame(2, 6, 5, VideoTimestamp(80, Fraction(1, 1000)), bytes(90))
    detections = [
        LogoDetection(2, BoundingBox(-1, 0, 3, 2), 1.0),
        LogoDetection(2, BoundingBox(6, 0, 9, 2), 1.0),
        LogoDetection(1, BoundingBox(0, 0, 2, 2), 1.0),
        LogoDetection(2, BoundingBox(0, 0, 2, 2), 1.0, class_id=1),
    ]

    result = validate_detections(frame, detections)
    assert len(result) == 1
    assert result[0].bbox == BoundingBox(0, 0, 3, 2)
    assert result[0].logo_name is None


def test_masking_fills_overlapping_boxes_and_preserves_every_other_pixel():
    pytest.importorskip("numpy")
    from video_logo_masker.masking.rectangle import WhiteRectangleMasker

    timestamp = VideoTimestamp(0, Fraction(1, 25))
    original_color = bytes((12, 34, 56))
    frame = VideoFrame(0, 6, 5, timestamp, original_color * 30)
    masker = WhiteRectangleMasker(padding_pixels=0)
    result = masker.apply_many(frame, (BoundingBox(-1, 0, 3, 2), BoundingBox(2, 1, 5, 3)))
    expected = (
        "###...",
        "#####.",
        "..###.",
        "......",
        "......",
    )
    white = b"\xff\xff\xff"
    assert result.pixels == b"".join(
        white if pixel == "#" else original_color for row in expected for pixel in row
    )
    assert frame.pixels == original_color * 30
    assert result.timestamp is timestamp
    assert masker.apply(frame, BoundingBox(6, 0, 9, 3)) is frame


def test_padding_uses_clipped_box_size_and_rounds_outward():
    pytest.importorskip("numpy")
    from video_logo_masker.masking.rectangle import WhiteRectangleMasker

    frame = VideoFrame(0, 12, 9, VideoTimestamp(0, Fraction(1, 25)), bytes(12 * 9 * 3))
    result = WhiteRectangleMasker(1, 25.5).apply(frame, BoundingBox(4, 3, 20, 5))
    # The clipped width is 8 and height is 2. Padding adds 4 horizontally and 2 vertically.
    for y in range(frame.height):
        row = result.pixels[y * 36:(y + 1) * 36]
        assert row == (b"\xff" if 1 <= y < 7 else b"\x00") * 36


def test_mask_modes_and_color_validation():
    np = pytest.importorskip("numpy")
    from video_logo_masker.masking.rectangle import RectangleMasker, parse_color

    pixels = np.zeros((36, 48, 3), dtype=np.uint8)
    pixels[:, :24] = (240, 10, 30)
    pixels[:, 24:] = (10, 80, 220)
    pixels[::2, ::2] = (50, 170, 90)
    frame = VideoFrame(0, 48, 36, VideoTimestamp(0, Fraction(1, 25)), pixels.tobytes())
    box = BoundingBox(8, 6, 40, 30)
    assert parse_color("#12Ab34") == (18, 171, 52)
    assert parse_color((1, 2, 3)) == (1, 2, 3)
    for invalid in ("#12345", "chartreuse", (0, 256, 0), (True, 0, 0)):
        with pytest.raises(ValueError, match="Color must"):
            parse_color(invalid)
    for mask_type in ("solid", "blur", "pixelize"):
        masked = RectangleMasker(0, color="#12ab34", mask_type=mask_type).apply(frame, box)
        result = np.frombuffer(masked.pixels, np.uint8).reshape(36, 48, 3)
        assert np.array_equal(result[:6], pixels[:6])
        assert np.array_equal(result[:, :8], pixels[:, :8])
        assert np.array_equal(result[:, 40:], pixels[:, 40:])
        assert not np.array_equal(result[6:30, 8:40], pixels[6:30, 8:40])
        if mask_type == "solid":
            assert np.all(result[6:30, 8:40] == (18, 171, 52))
        assert masked.timestamp is frame.timestamp
    with pytest.raises(ValueError, match="valid MaskType"):
        RectangleMasker(mask_type="noise")


def test_mock_detector_rejects_zero_area_and_releases_annotations(tmp_path):
    labels = tmp_path / "labels.json"
    record = {
        "frame_index": 0,
        "timestamp": {"pts": 0, "time_base": "1/1000"},
        "logos": [{"bbox": {"x1": 0, "y1": 0, "x2": 2, "y2": 2}}],
    }
    labels.write_text(json.dumps({"frames": [record]}), encoding="utf-8")
    detector = MockLogoDetector(labels)
    detector.load()
    assert detector.health_check().valid
    assert detector.frame_count == 1
    frame = VideoFrame(0, 2, 2, VideoTimestamp(0, Fraction(1, 25)), bytes(12))
    assert len(detector.detect(frame)) == 1
    detector.close()
    assert not detector.health_check().valid

    record["logos"][0]["bbox"]["x2"] = 0
    labels.write_text(json.dumps({"frames": [record]}), encoding="utf-8")
    with pytest.raises(ModelError, match="positive width and height"):
        detector.load()
    assert not detector.health_check().valid
    with pytest.raises(ModelError, match="not loaded"):
        detector.detect(frame)
