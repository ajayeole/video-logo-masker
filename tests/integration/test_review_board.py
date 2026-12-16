"""Offline source previews and explicit reviewer decision import."""

import json

import pytest

from video_logo_masker.core.exceptions import ConfigurationError
from video_logo_masker.training.review_board import apply_review_file, write_review_board
from video_logo_masker.training.review_library import ReviewLibrary
from video_logo_masker.training.workbench import run_workbench

pytest.importorskip("av")
pytest.importorskip("cv2")

from video_logo_masker.video.synthetic import generate_synthetic

pytestmark = pytest.mark.cpu_integration


def test_board_contains_source_preview_and_preflights_decisions(tmp_path):
    source = tmp_path / "source.mp4"
    generate_synthetic(source)
    report = tmp_path / "report.json"
    report.write_text(json.dumps({
        "input": str(source), "width": 128, "height": 96,
        "candidates": [
            {"id": "one", "box": {"x1": 2, "y1": 3, "x2": 20, "y2": 22},
             "seed_time_seconds": "0", "status": "needs_review"},
            {"id": "two", "box": {"x1": 30, "y1": 20, "x2": 50, "y2": 40},
             "seed_time_seconds": "0", "status": "needs_review"},
        ],
    }), encoding="utf-8")
    with ReviewLibrary(tmp_path / "reviews.sqlite") as library:
        imported = library.import_report(report)
        first, second = imported["candidate_ids"]
        board = tmp_path / "review.html"
        result = write_review_board(library, imported["source_video"], board)
        page = board.read_text(encoding="utf-8")
        assert result["candidates"] == 2
        assert first in page and second in page
        assert page.count("data:image/jpeg;base64,") == 4
        assert "review-apply" in page
        assert "Reject all pending candidates" in page
        with pytest.raises(ConfigurationError, match="already exists"):
            write_review_board(library, imported["source_video"], board)
        decisions = tmp_path / "decisions.json"
        actions = [
            {"type": "decision", "candidate": first, "decision": "approved",
             "identity": "brand", "reviewer": "human", "box": [2, 3, 20, 22],
             "visible": [["0", "1"]]},
            {"type": "decision", "candidate": second, "decision": "negative",
             "identity": "", "reviewer": "human", "box": [30, 20, 50, 40], "visible": []},
        ]
        decisions.write_text(json.dumps({"format_version": 1, "actions": [
            actions[0], {**actions[1], "candidate": "unknown"}]}), encoding="utf-8")
        with pytest.raises(ConfigurationError, match="Unknown candidate"):
            apply_review_file(library, decisions)
        assert all(row["status"] == "needs_review" for row in
                   library.list_candidates(imported["source_video"])["candidates"])
        decisions.write_text(json.dumps({"format_version": 1, "actions": actions}), encoding="utf-8")
        assert apply_review_file(library, decisions)["applied"] == 2
        assert [row["status"] for row in library.list_candidates(imported["source_video"])["candidates"]] == [
            "approved", "negative"]


def test_workbench_resume_refreshes_existing_board_after_review(tmp_path, monkeypatch):
    first, second = tmp_path / "first.mp4", tmp_path / "second.mp4"
    generate_synthetic(first, audio=False)
    generate_synthetic(second, audio=True)
    config = tmp_path / "workflow.yaml"
    (tmp_path / "fit.yaml").write_text("dataset: dataset.yaml\nmodel: model.pt\noutput: fit\ndevice: cpu\n")
    config.write_text(
        "version: 1\nworkspace: workbench\ntraining_config: fit.yaml\n"
        "sources: [first.mp4, second.mp4]\n", encoding="utf-8",
    )

    def candidates(source):
        return {"input": str(source), "width": 128, "height": 96,
                "candidates": [{"id": "candidate-001", "box": {
                    "x1": 2, "y1": 3, "x2": 20, "y2": 22,
                }, "seed_time_seconds": "0", "status": "needs_review"}]}

    import video_logo_masker.detection.overlay_candidates as detector
    monkeypatch.setattr(detector, "analyze_overlays", candidates)
    initial = run_workbench(config)
    assert initial["status"] == "REVIEW_REQUIRED"
    run = tmp_path / "workbench" / "runs" / initial["run_id"]
    with ReviewLibrary(run / "reviews.sqlite") as review:
        source_id = review.db.execute("SELECT id FROM sources WHERE path=?", (str(first),)).fetchone()[0]
        candidate_id = review.db.execute("SELECT id FROM candidates WHERE source_id=?", (source_id,)).fetchone()[0]
    board = run / f"{source_id}-review.html"
    assert "Needs review" in board.read_text()
    decisions = tmp_path / "decisions.json"
    decisions.write_text(json.dumps({"format_version": 1, "actions": [{
        "type": "decision", "candidate": candidate_id, "decision": "approved",
        "identity": "brand", "reviewer": "person", "box": [2, 3, 20, 22],
        "visible": [["0", "1"]],
    }]}), encoding="utf-8")
    resumed = run_workbench(config, resume=initial["run_id"], review_file=decisions,
                            reviewer="person", dry_run=True)
    assert resumed["status"] == "REVIEW_REQUIRED"
    assert source_id not in resumed["pending_sources"]
    assert 'data-stored="approved"' in board.read_text()
