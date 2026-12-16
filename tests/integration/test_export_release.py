"""Export control flow with a mock detector and real decoded MP4 output."""

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from video_logo_masker.core.models import BoundingBox, LogoDetection
from video_logo_masker.cli.commands import main
from video_logo_masker.pipeline import export_video
from video_logo_masker.video.decoder import PyAVVideoReader
from video_logo_masker.video.synthetic import generate_synthetic


def _args(tmp_path, **changes):
    values = {
        "input": None, "input_dir": None, "manifest": None, "first": None, "all": False,
        "output_dir": tmp_path / "output", "releases": tmp_path / "releases",
        "release": None, "mask_type": "solid", "color": "white",
        "area_profile": "default", "device": "cpu",
    }
    values.update(changes)
    return SimpleNamespace(**values)


def _release(monkeypatch, tmp_path, *, candidates, detections):
    release = tmp_path / "release"
    (release / "evidence").mkdir(parents=True)
    (release / "library").mkdir()
    (release / "model.pt").write_bytes(b"mock checkpoint")
    (release / "library" / "manifest.json").write_text(
        json.dumps({"format_version": 1, "references": [], "version": "fixture"}),
    )
    (release / "evidence" / "rules.json").write_text(
        json.dumps({"version": 1, "minimum_sample_hits": 3, "padding_pixels": 0}),
    )
    (release / "evidence" / "profiles.json").write_text(
        json.dumps({"version": 1, "profiles": {
            "default": {"allowed": [], "excluded": [[40, 40, 70, 70]]},
        }}),
    )
    monkeypatch.setattr(export_video, "load_release",
                        lambda *_: (release, {"release_id": "fixture", "model_sha256": "mock"}))
    monkeypatch.setattr(export_video, "analyze_overlays",
                        lambda *_args, **_kwargs: {"candidates": candidates})

    class Detector:
        def __init__(self, *_args, **_kwargs):
            pass

        def load(self):
            pass

        def close(self):
            pass

        def detect(self, frame):
            return tuple(LogoDetection(frame.index, box, 0.95) for box in detections)

    monkeypatch.setattr(export_video, "YoloLogoDetector", Detector)


def _candidate(name, box, strategies):
    return {"id": name, "box": vars(box) if hasattr(box, "__dict__") else
            {"x1": box.x1, "y1": box.y1, "x2": box.x2, "y2": box.y2},
            "status": "needs_review", "strategies": strategies}


def test_two_regions_publish_in_one_validated_encode(monkeypatch, tmp_path):
    source = tmp_path / "source.mp4"
    generate_synthetic(source, width=128, height=96, vfr=True, audio=True)
    first = BoundingBox(2, 2, 18, 18)
    second = BoundingBox(105, 72, 125, 92)
    physical = BoundingBox(42, 42, 60, 60)
    _release(monkeypatch, tmp_path, candidates=[
        _candidate("corner", first, ["generic-detector"]),
        _candidate("center", second, ["generic-detector"]),
        _candidate("physical", physical, ["center-tile"]),
    ], detections=[first, second])
    report, code = export_video.export_videos(
        _args(tmp_path, input=source), database=tmp_path / "jobs.sqlite",
    )
    assert code == 0 and report["published"] == 1 and report["held"] == 0
    output = Path(report["videos"][0]["output"])
    reader = PyAVVideoReader()
    reader.open(output)
    try:
        frame = reader.read_next()
    finally:
        reader.close()
    pixels = np.frombuffer(frame.pixels, np.uint8).reshape(96, 128, 3)
    assert pixels[8, 8].min() >= 235
    assert pixels[80, 112].min() >= 235
    assert pixels[50, 50].min() < 235
    with sqlite3.connect(tmp_path / "jobs.sqlite") as db:
        assert db.execute("SELECT status FROM export_attempts").fetchone()[0] == "PUBLISHED"


def test_no_verified_overlay_holds_unless_manifest_allows_copy(monkeypatch, tmp_path):
    source = tmp_path / "source.mp4"
    generate_synthetic(source, width=128, height=96, vfr=True)
    _release(monkeypatch, tmp_path, candidates=[], detections=[])
    report, code = export_video.export_videos(
        _args(tmp_path, input=source), database=tmp_path / "jobs.sqlite",
    )
    assert code == 1 and report["held"] == 1
    assert not (tmp_path / "output" / "source_masked.mp4").exists()

    manifest = tmp_path / "selected.json"
    manifest.write_text(json.dumps({"version": 1, "videos": [
        {"input": "source.mp4", "allow_unmasked": True},
    ]}))
    report, code = export_video.export_videos(
        _args(tmp_path, manifest=manifest, output_dir=tmp_path / "handover"),
        database=tmp_path / "jobs.sqlite",
    )
    assert code == 0 and report["videos"][0]["mode"] == "approved_unmasked_copy"
    assert (tmp_path / "handover" / "source_masked.mp4").read_bytes() == source.read_bytes()


def test_first_n_uses_stable_filename_order(tmp_path):
    folder = tmp_path / "input"
    folder.mkdir()
    for name in ("z.webm", "b.mkv", "a.mp4", "other.txt"):
        (folder / name).write_bytes(b"fixture")
    items = export_video.select_inputs(_args(tmp_path, input_dir=folder, first=2))
    assert [item.source.name for item in items] == ["a.mp4", "b.mkv"]


def test_one_bad_manifest_item_does_not_block_other_videos(monkeypatch, tmp_path):
    source = tmp_path / "good.mp4"
    generate_synthetic(source, width=128, height=96, vfr=True)
    _release(monkeypatch, tmp_path, candidates=[], detections=[])
    manifest = tmp_path / "selected.json"
    manifest.write_text(json.dumps({"version": 1, "videos": [
        {"input": "missing.mp4"},
        {"input": "good.mp4", "allow_unmasked": True},
    ]}))
    report, code = export_video.export_videos(
        _args(tmp_path, manifest=manifest), database=tmp_path / "jobs.sqlite",
    )
    assert code == 1
    assert [row["status"] for row in report["videos"]] == ["HELD", "PUBLISHED"]
    assert "Cannot open input" in report["videos"][0]["reason"]


def test_weak_model_candidate_is_held_without_publication(monkeypatch, tmp_path):
    source = tmp_path / "source.mp4"
    generate_synthetic(source, width=128, height=96)
    _release(monkeypatch, tmp_path, candidates=[
        _candidate("weak", BoundingBox(2, 2, 18, 18), ["generic-detector"]),
    ], detections=[])
    report, code = export_video.export_videos(
        _args(tmp_path, input=source), database=tmp_path / "jobs.sqlite",
    )
    assert code == 1 and report["held"] == 1
    assert "Uncertain candidate" in report["videos"][0]["reason"]
    assert not Path(report["videos"][0]["output"]).exists()


def test_many_raw_proposals_are_filtered_before_export(monkeypatch, tmp_path):
    source = tmp_path / "source.mp4"
    generate_synthetic(source, width=128, height=96)
    logo = BoundingBox(2, 2, 18, 18)
    clutter = [BoundingBox(25 + (index % 7) * 12, 5 + (index // 7) * 15,
                           31 + (index % 7) * 12, 11 + (index // 7) * 15)
               for index in range(35)]
    _release(monkeypatch, tmp_path, candidates=[
        _candidate("logo", logo, ["generic-detector"]),
        *[_candidate(f"clutter-{index}", box, ["high-resolution-border"])
          for index, box in enumerate(clutter)],
    ], detections=[logo])
    (tmp_path / "release" / "evidence" / "profiles.json").write_text(json.dumps({
        "version": 1, "profiles": {"default": {"allowed": [], "excluded": []}},
    }))
    report, code = export_video.export_videos(
        _args(tmp_path, input=source), database=tmp_path / "jobs.sqlite",
    )
    assert code == 0 and report["published"] == 1
    assert report["videos"][0]["evidence"]["candidates"] == 36
    assert report["videos"][0]["evidence"]["verified"] == 1


def test_cli_refuses_export_without_approved_release(tmp_path, capsys):
    output = tmp_path / "handover"
    code = main(["export", "--input", str(tmp_path / "source.mp4"),
                 "--output-dir", str(output), "--releases", str(tmp_path / "none")])
    assert code == 1
    assert "No approved release" in capsys.readouterr().err
    assert not output.exists()
