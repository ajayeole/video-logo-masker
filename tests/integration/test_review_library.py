"""Reviewed references must come from approved, unchanged source footage."""

import json
import shutil
from fractions import Fraction

import pytest

from video_logo_masker.core.exceptions import ConfigurationError, VideoError
from video_logo_masker.core.models import BoundingBox
from video_logo_masker.training.review_library import ReviewLibrary

pytest.importorskip("av")
pytest.importorskip("cv2")

from video_logo_masker.video.synthetic import generate_synthetic

pytestmark = pytest.mark.cpu_integration


def _report(path, source):
    report = {
        "input": str(source), "width": 128, "height": 96,
        "candidates": [
            {"id": "candidate-001", "box": {"x1": 2, "y1": 3, "x2": 20, "y2": 22},
             "status": "needs_review", "strategies": ["center-tile"]},
            {"id": "candidate-002", "box": {"x1": 30, "y1": 20, "x2": 55, "y2": 40},
             "status": "excluded", "reason": "contextual text"},
        ],
    }
    path.write_text(json.dumps(report), encoding="utf-8")


def test_only_approved_source_crop_enters_frozen_library(tmp_path):
    source = tmp_path / "source.mp4"
    generate_synthetic(source)
    report = tmp_path / "candidates.json"
    _report(report, source)
    with ReviewLibrary(tmp_path / "reviews.sqlite") as library:
        imported = library.import_report(report)
        assert library.import_report(report) == imported  # safe reimport
        first, second = imported["candidate_ids"]
        missed = library.add_manual(imported["source_video"], BoundingBox(70, 5, 90, 24),
                                    "reviewer", "missed corner overlay")
        assert len(library.list_candidates(imported["source_video"])["candidates"]) == 3
        assert missed["candidate_id"] != first
        with pytest.raises(ConfigurationError, match="explicitly approved"):
            library.add_reference(first, Fraction(), "reviewer")
        library.decide(second, "negative", "reviewer")
        with pytest.raises(ConfigurationError, match="explicitly approved"):
            library.add_reference(second, Fraction(), "reviewer")
        decision = library.decide(first, "approved", "reviewer", identity="brand-a",
                                  box=BoundingBox(2, 3, 20, 22),
                                  visible=((Fraction(), Fraction(1)),))
        assert decision["decision"] == "approved"
        with pytest.raises(ConfigurationError, match="outside approved visible"):
            library.add_reference(first, Fraction(2), "reviewer")
        reference = library.add_reference(first, Fraction(), "reviewer")
        with pytest.raises(ConfigurationError, match="cannot be changed"):
            library.decide(first, "rejected", "reviewer")
        duplicate = library.add_manual(imported["source_video"], BoundingBox(2, 3, 20, 22),
                                       "reviewer", "same logo on same frame")
        library.decide(duplicate["candidate_id"], "approved", "reviewer", identity="brand-a")
        with pytest.raises(ConfigurationError, match="must confirm merge"):
            library.add_reference(duplicate["candidate_id"], Fraction(), "reviewer")
        assert library.add_reference(duplicate["candidate_id"], Fraction(), "reviewer",
                                     confirm_merge=True)["merged"] is True
        assert reference["source_video"] == imported["source_video"]
        from PIL import Image

        with Image.open(reference["path"]) as crop:
            assert crop.size == (18, 19)
        frozen = library.freeze(tmp_path / "frozen")
        manifest = json.loads((tmp_path / "frozen" / "manifest.json").read_text())
        assert frozen["references"] == len(manifest["references"]) == 1
        assert manifest["references"][0]["source_video"] == imported["source_video"]
        assert (tmp_path / "frozen" / manifest["references"][0]["path"]).is_file()
        with pytest.raises(ConfigurationError, match="already exists"):
            library.freeze(tmp_path / "frozen")
        held_out = library.freeze(tmp_path / "held-out", exclude_sources=(imported["source_video"],))
        assert held_out["references"] == 0
        assert library.db.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 7


def test_changed_source_and_invalid_review_do_not_enter_library(tmp_path):
    source = tmp_path / "source.mp4"
    generate_synthetic(source)
    report = tmp_path / "candidates.json"
    _report(report, source)
    with ReviewLibrary(tmp_path / "reviews.sqlite") as library:
        candidate = library.import_report(report)["candidate_ids"][0]
        with pytest.raises(ConfigurationError, match="need an identity"):
            library.decide(candidate, "approved", "reviewer")
        with pytest.raises(ConfigurationError, match="outside"):
            library.decide(candidate, "approved", "reviewer", identity="brand-a",
                           box=BoundingBox(0, 0, 200, 200))
        library.decide(candidate, "approved", "reviewer", identity="brand-a")
        source.write_bytes(source.read_bytes() + b"changed")
        with pytest.raises(VideoError, match="missing or changed"):
            library.add_reference(candidate, Fraction(), "reviewer")


def test_source_relocation_requires_identical_bytes(tmp_path):
    source = tmp_path / "source.mp4"
    generate_synthetic(source)
    report = tmp_path / "candidates.json"
    _report(report, source)
    with ReviewLibrary(tmp_path / "reviews.sqlite") as library:
        source_id = library.import_report(report)["source_video"]
        moved = tmp_path / "moved.mp4"
        source.rename(moved)
        assert library.relocate_source(source_id, moved, "reviewer")["path"] == str(moved)
        assert library.list_candidates(source_id)["candidates"][0]["source_path"] == str(moved)
        assert library.db.execute("SELECT COUNT(*) FROM source_events").fetchone()[0] == 1
        changed = tmp_path / "changed.mp4"
        changed.write_bytes(moved.read_bytes() + b"changed")
        with pytest.raises(VideoError, match="hash"):
            library.relocate_source(source_id, changed, "reviewer")


def test_reference_snapshot_survives_database_directory_move(tmp_path):
    source = tmp_path / "source.mp4"
    generate_synthetic(source)
    report = tmp_path / "candidates.json"
    _report(report, source)
    original = tmp_path / "review-store"
    with ReviewLibrary(original / "reviews.sqlite") as library:
        candidate = library.import_report(report)["candidate_ids"][0]
        library.decide(candidate, "approved", "reviewer", identity="logo-a")
        library.add_reference(candidate, Fraction(), "reviewer")
    moved = tmp_path / "moved-review-store"
    shutil.move(original, moved)
    with ReviewLibrary(moved / "reviews.sqlite") as library:
        assert library.freeze(tmp_path / "moved-snapshot")["references"] == 1
