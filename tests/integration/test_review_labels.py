"""Reviewed source signoff gates YOLO label export."""

import json
from fractions import Fraction
from pathlib import Path

import pytest

from video_logo_masker.core.exceptions import ConfigurationError
from video_logo_masker.training.clips import prepare_training_clips
from video_logo_masker.training.dataset import inspect_images
from video_logo_masker.training.review_labels import export_reviewed_labels
from video_logo_masker.training.review_library import ReviewLibrary

pytest.importorskip("av")
pytest.importorskip("cv2")

from video_logo_masker.video.synthetic import generate_synthetic

pytestmark = pytest.mark.cpu_integration


def test_reviewed_training_labels_require_complete_source(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    generate_synthetic(source)
    bundle = tmp_path / "bundle"
    prepare_training_clips([source], bundle, frame_every_seconds=1)
    report = tmp_path / "candidates.json"
    report.write_text(json.dumps({
        "input": str(source), "width": 128, "height": 96,
        "candidates": [
            {"id": "logo", "box": {"x1": 4, "y1": 4, "x2": 20, "y2": 20},
             "status": "needs_review"},
            {"id": "physical", "box": {"x1": 30, "y1": 30, "x2": 50, "y2": 50},
             "status": "needs_review"},
        ],
    }), encoding="utf-8")
    with ReviewLibrary(tmp_path / "reviews.sqlite") as library:
        imported = library.import_report(report)
        source_id = imported["source_video"]
        first, second = imported["candidate_ids"]
        with pytest.raises(ConfigurationError, match="no completed human review"):
            export_reviewed_labels(bundle, library, tmp_path / "labels", sources=(source_id,))
        library.decide(first, "approved", "reviewer", identity="logo-a")
        library.decide(second, "negative", "reviewer")
        with pytest.raises(ConfigurationError, match="needs visible intervals"):
            library.complete_source(source_id, "reviewer")
        library.decide(first, "approved", "reviewer", identity="logo-a",
                       visible=((Fraction(), Fraction(1)),))
        library.complete_source(source_id, "reviewer")
        result = export_reviewed_labels(bundle, library, tmp_path / "labels", sources=(source_id,))
        assert result["images"] > 0
        assert result["boxes"] > 0
        assert result["hard_negative_candidates"] == 1
        review_manifest = json.loads((tmp_path / "labels" / "review_export.json").read_text())
        assert review_manifest["review_fingerprint"] == result["review_fingerprint"]
        checked = inspect_images(tmp_path / "labels", ("raw",))
        checked.require_valid()
        assert sum(record.boxes for record in checked.records) == result["boxes"]
        metadata = json.loads((tmp_path / "labels" / "sources.json").read_text())
        assert {row["source_video"] for row in metadata.values()} == {source_id}
        assert all(set(row["logo_ids"]) <= {"logo-a"} for row in metadata.values())
        with pytest.raises(ConfigurationError, match="already exists"):
            export_reviewed_labels(bundle, library, tmp_path / "labels", sources=(source_id,))
        with monkeypatch.context() as patch:
            patch.chdir(tmp_path)
            relative_result = export_reviewed_labels(bundle, library, Path("relative-labels"),
                                                     sources=(source_id,))
            assert relative_result["images"] == result["images"]
            inspect_images(Path("relative-labels"), ("raw",)).require_valid()
        library.decide(second, "rejected", "reviewer")
        with pytest.raises(ConfigurationError, match="no completed human review"):
            export_reviewed_labels(bundle, library, tmp_path / "after-edit", sources=(source_id,))
        library.complete_source(source_id, "reviewer")
        changed = export_reviewed_labels(bundle, library, tmp_path / "after-edit", sources=(source_id,))
        assert changed["fingerprint"] == result["fingerprint"]
        assert changed["review_fingerprint"] != result["review_fingerprint"]
        assert changed["hard_negative_candidates"] == 0


def test_nested_approved_wordmark_uses_full_logo_box_once(tmp_path):
    source = tmp_path / "source.mp4"
    generate_synthetic(source)
    bundle = tmp_path / "bundle"
    prepare_training_clips([source], bundle, frame_every_seconds=1)
    report = tmp_path / "report.json"
    report.write_text(json.dumps({
        "input": str(source), "width": 128, "height": 96,
        "candidates": [
            {"id": "text", "box": {"x1": 10, "y1": 20, "x2": 50, "y2": 35},
             "status": "needs_review"},
            {"id": "full", "box": {"x1": 8, "y1": 8, "x2": 55, "y2": 40},
             "status": "needs_review"},
        ],
    }), encoding="utf-8")
    with ReviewLibrary(tmp_path / "reviews.sqlite") as library:
        imported = library.import_report(report)
        for candidate in imported["candidate_ids"]:
            library.decide(candidate, "approved", "reviewer", identity="same-brand",
                           visible=((Fraction(), Fraction(2)),))
        library.complete_source(imported["source_video"], "reviewer")
        output = tmp_path / "labels"
        result = export_reviewed_labels(bundle, library, output,
                                        sources=(imported["source_video"],))
        assert result["boxes"] == result["images"]
        metadata = json.loads((output / "sources.json").read_text())
        assert all(row["logo_ids"] == ["same-brand"] for row in metadata.values())
