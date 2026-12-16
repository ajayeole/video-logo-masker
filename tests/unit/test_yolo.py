import sys
from fractions import Fraction
from types import SimpleNamespace

import pytest

from video_logo_masker.config.settings import DetectionSettings
from video_logo_masker.core.exceptions import ModelError
from video_logo_masker.core.models import BoundingBox, VideoFrame, VideoTimestamp
from video_logo_masker.detection.yolo import YoloLogoDetector, checkpoint_sha256


def test_adapter_converts_rgb_and_clips_exclusive_source_boxes(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    checkpoint = tmp_path / "fixture.pt"
    checkpoint.write_bytes(b"fake model for an injected backend")
    frame = VideoFrame(4, 4, 2, VideoTimestamp(0, Fraction(1, 1000)), bytes([1, 2, 3] * 8))
    rows = [
        [-0.2, 0.4, 3.2, 2.9, 0.91, 0],
        [1, 1, 1, 2, 0.99, 0],
        [1, 1, 2, 2, 0.95, 1],
        [1, 1, 2, 2, 0.1, 0],
        [float("nan"), 0, 2, 2, 0.99, 0],
        [4, 0, 5, 2, 0.98, 0],
    ]
    data = SimpleNamespace(detach=lambda: data, cpu=lambda: data, tolist=lambda: rows)

    class FakeYOLO:
        task = "detect"
        names = {0: "logo"}

        def __init__(self, filename, *, task):
            assert filename == str(checkpoint)
            assert task == "detect"

        def predict(self, *, source, **kwargs):
            assert source.flags.c_contiguous
            assert source[0, 0].tolist() == [3, 2, 1]
            assert kwargs == {
                "device": "cpu", "imgsz": 640, "conf": 0.25, "quantize": None, "verbose": False,
            }
            return [SimpleNamespace(orig_shape=(2, 4), boxes=SimpleNamespace(data=data))]

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace()))
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=FakeYOLO))
    detector = YoloLogoDetector(DetectionSettings("yolo", "cpu", checkpoint))
    assert not detector.health_check().valid
    detector.load()
    detections = detector.detect(frame)
    assert [(item.frame_index, item.bbox) for item in detections] == [(4, BoundingBox(0, 0, 4, 2))]
    assert detector.health_check().valid
    detector.close()
    assert not detector.health_check().valid


def test_changed_queued_checkpoint_is_rejected_before_deserialization(tmp_path):
    checkpoint = tmp_path / "queued.pt"
    checkpoint.write_bytes(b"original")
    sha256 = checkpoint_sha256(checkpoint)
    checkpoint.write_bytes(b"changed")
    detector = YoloLogoDetector(DetectionSettings("yolo", "cpu", checkpoint), sha256)
    with pytest.raises(ModelError, match="changed since submission"):
        detector.load()
