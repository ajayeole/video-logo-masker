"""Check multi-candidate evidence on a decoded, synthetic MP4."""

import json
import shutil
from fractions import Fraction

import pytest

from video_logo_masker.cli.commands import main
from video_logo_masker.core.models import (
    BoundingBox, LogoDetection, ValidationReport, VideoFrame, VideoMetadata, VideoTimestamp,
)

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")
pytest.importorskip("av")

from video_logo_masker.video.encoder import PyAVVideoWriter
from video_logo_masker.detection.overlay_candidates import analyze_overlays

pytestmark = [
    pytest.mark.cpu_integration,
    pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
                       reason="Overlay analysis requires FFmpeg and ffprobe"),
]


def test_analysis_reports_distinct_center_and_corner_overlays_without_masking(tmp_path, capsys,
                                                                              monkeypatch):
    source, report_path = tmp_path / "source.mp4", tmp_path / "candidates.json"
    writer = PyAVVideoWriter()
    writer.open(source, VideoMetadata(
        source, 640, 360, 0, Fraction(1, 1000), average_frame_rate=Fraction(25),
    ))
    try:
        for index in range(20):
            pixels = np.full((360, 640, 3), (20, 75, 135, 190)[index % 4], dtype=np.uint8)
            x = (index * 35) % 500
            cv2.rectangle(pixels, (x, 220), (x + 80, 310), (180, 25, 80), -1)
            cv2.putText(pixels, "NEWS", (510, 65), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(pixels, "WM", (280, 195), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (255, 255, 255), 3, cv2.LINE_AA)
            writer.write_frame(VideoFrame(
                index, 640, 360, VideoTimestamp(index * 40, Fraction(1, 1000), 40), pixels.tobytes(),
            ))
        writer.close()
    finally:
        writer.abort()
    source_bytes = source.read_bytes()

    assert main(["analyze-overlays", "--input", str(source), "--report", str(report_path),
                 "--samples", "12"]) == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert json.loads(capsys.readouterr().out)["candidates"] == report["candidates"]
    assert len(report["candidates"]) >= 2
    assert any(candidate["box"]["x1"] < 320 < candidate["box"]["x2"]
               and "center-tile" in candidate["strategies"] for candidate in report["candidates"])
    assert any(candidate["box"]["x1"] >= 500
               and "high-resolution-border" in candidate["strategies"] for candidate in report["candidates"])
    assert all(candidate["status"] in {"needs_review", "excluded"} for candidate in report["candidates"])
    assert source.read_bytes() == source_bytes

    class Detector:
        def load(self):
            pass

        def detect(self, frame):
            return (LogoDetection(frame.index, BoundingBox(20, 20, 50, 50), 0.9),)

        def health_check(self):
            return ValidationReport()

        def close(self):
            pass

    combined = analyze_overlays(source, sample_count=12, detector=Detector())
    assert any("generic-detector" in candidate["strategies"]
               and candidate["supporting_frames"] == 12 for candidate in combined["candidates"])
    import video_logo_masker.identity.catalog as identity_catalog

    monkeypatch.setattr(identity_catalog, "suggest_identity", lambda *_args, **_kwargs: [
        {"identity": "example", "visual_similarity": 0.91, "source_id": "fixture"},
    ])
    named = analyze_overlays(source, sample_count=12, identity_catalog=tmp_path / "catalog")
    assert len(named["candidates"]) == len(report["candidates"])
    assert any(row.get("identity_suggestions", [{}])[0].get("identity") == "example"
               for row in named["candidates"] if row["status"] != "excluded")
    assert all(row["status"] in {"needs_review", "excluded"} for row in named["candidates"])
