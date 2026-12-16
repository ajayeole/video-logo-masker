"""Pre-review proposals are scored against complete human review, including misses."""

import json
from fractions import Fraction

import pytest

from video_logo_masker.core.exceptions import ConfigurationError
from video_logo_masker.core.models import BoundingBox
from video_logo_masker.training.candidate_quality import evaluate_candidates, write_candidate_report
from video_logo_masker.training.review_library import ReviewLibrary

pytest.importorskip("av")

from video_logo_masker.video.synthetic import generate_synthetic

pytestmark = pytest.mark.cpu_integration


def test_candidate_score_uses_original_boxes_and_manual_misses(tmp_path):
    source = tmp_path / "source.mp4"
    generate_synthetic(source)
    report_path = tmp_path / "proposals.json"
    report_path.write_text(json.dumps({
        "input": str(source), "width": 128, "height": 96,
        "candidates": [
            {"id": "hit", "box": {"x1": 2, "y1": 2, "x2": 20, "y2": 20},
             "status": "needs_review"},
            {"id": "false", "box": {"x1": 40, "y1": 40, "x2": 60, "y2": 60},
             "status": "needs_review"},
            {"id": "excluded", "box": {"x1": 80, "y1": 70, "x2": 100, "y2": 90},
             "status": "excluded"},
        ],
    }), encoding="utf-8")
    with ReviewLibrary(tmp_path / "reviews.sqlite") as library:
        imported = library.import_report(report_path)
        source_id = imported["source_video"]
        with pytest.raises(ConfigurationError, match="not fully reviewed"):
            evaluate_candidates(library, (source_id,))
        hit, false, excluded = imported["candidate_ids"]
        library.decide(hit, "approved", "reviewer", identity="design-a",
                       box=BoundingBox(3, 3, 21, 21),
                       visible=((Fraction(), Fraction(1)),))
        library.decide(false, "rejected", "reviewer")
        library.decide(excluded, "negative", "reviewer")
        manual = library.add_manual(source_id, BoundingBox(70, 10, 90, 30),
                                    "reviewer", "missed digital mark")
        library.decide(manual["candidate_id"], "approved", "reviewer", identity="design-b",
                       visible=((Fraction(), Fraction(1)),))
        library.complete_source(source_id, "reviewer")
        scored = evaluate_candidates(library, (source_id,))
        assert (scored["true_positives"], scored["false_positives"],
                scored["false_negatives"]) == (1, 1, 1)
        assert (scored["precision"], scored["recall"]) == (0.5, 0.5)
        assert scored["sources"][0]["false_positive_ids"] == [false]
        assert scored["sources"][0]["missed_ids"] == [manual["candidate_id"]]
        assert scored["meets_precision_95_recall_90"] is False
        assert scored["release_eligible"] is False
        path = tmp_path / "score.json"
        write_candidate_report(path, scored)
        assert json.loads(path.read_text())["precision"] == 0.5
        with pytest.raises(ConfigurationError, match="already exists"):
            write_candidate_report(path, scored)
