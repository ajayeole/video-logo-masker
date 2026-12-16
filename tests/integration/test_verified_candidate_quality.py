"""Held-out acceptance scores only runtime-verified overlay regions."""

import json
from fractions import Fraction

from video_logo_masker.core.exceptions import VideoError
from video_logo_masker.core.models import BoundingBox
from video_logo_masker.training.artifacts import sha256_file
from video_logo_masker.training.candidate_quality import evaluate_heldout_inference
from video_logo_masker.training.review_library import ReviewLibrary
from video_logo_masker.video.synthetic import generate_synthetic


def test_heldout_quality_separates_raw_proposals_from_export_acceptance(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    generate_synthetic(source, width=128, height=96)
    proposal = tmp_path / "proposal.json"
    proposal.write_text(json.dumps({
        "input": str(source), "width": 128, "height": 96,
        "candidates": [{"id": "logo", "box": {"x1": 2, "y1": 2, "x2": 18, "y2": 18},
                        "status": "needs_review"}],
    }))
    database = tmp_path / "reviews.sqlite"
    with ReviewLibrary(database) as review:
        imported = review.import_report(proposal)
        source_id, candidate_id = imported["source_video"], imported["candidate_ids"][0]
        review.decide(candidate_id, "approved", "human", identity="brand",
                      visible=((Fraction(), Fraction(1)),))
        review.complete_source(source_id, "human")

    run = tmp_path / "run"
    (run / "split").mkdir(parents=True)
    model = run / "model.pt"
    model.write_bytes(b"mock checkpoint")
    (run / "run.json").write_text(json.dumps({
        "status": "EVALUATION_REQUIRED",
        "best_checkpoint": {"path": str(model), "sha256": sha256_file(model)},
    }))
    (run / "split" / "split_manifest.json").write_text(json.dumps({
        "groups": {"training-source": "train", source_id: "test"},
        "dataset_fingerprint": "fixture",
    }))
    (run / "rules.json").write_text(json.dumps({"version": 1, "minimum_sample_hits": 3}))
    (run / "profiles.json").write_text(json.dumps({"version": 1, "profiles": {
        "default": {"allowed": [], "excluded": []},
    }}))
    library = run / "library"
    library.mkdir()
    (library / "manifest.json").write_text(json.dumps({
        "format_version": 1, "version": "fixture", "references": [],
    }))

    class Detector:
        def __init__(self, *_args, **_kwargs):
            pass

        def load(self):
            pass

        def close(self):
            pass

    import video_logo_masker.detection.overlay_candidates as overlay
    import video_logo_masker.detection.yolo as yolo
    import video_logo_masker.pipeline.export_video as exporter

    monkeypatch.setattr(yolo, "YoloLogoDetector", Detector)
    monkeypatch.setattr(overlay, "analyze_overlays", lambda *_args, **_kwargs: {
        "candidates": [{"id": "logo", "box": {"x1": 2, "y1": 2, "x2": 18, "y2": 18},
                        "status": "needs_review"},
                       *[{"id": f"clutter-{index}", "box": {
                           "x1": 30, "y1": 30, "x2": 40, "y2": 40,
                       }, "status": "needs_review"} for index in range(35)]],
    })
    monkeypatch.setattr(exporter, "_verified_targets", lambda *_args, **_kwargs: (
        [{"candidate_id": "logo", "box": BoundingBox(2, 2, 18, 18)}],
        {"candidates": 36, "verified": 1},
    ))
    scored = evaluate_heldout_inference(run, library, database, run / "accepted.json")
    assert scored["candidate_stage"] == "verified_for_export"
    assert (scored["precision"], scored["recall"]) == (1.0, 1.0)
    assert scored["sources"][0]["proposal_diagnostic"]["count"] == 36
    assert len(scored["sources"][0]["proposal_diagnostic"]["false_positive_ids"]) == 35

    def hold(*_args, **_kwargs):
        raise VideoError("Uncertain candidate evidence requires review: clutter-0")

    monkeypatch.setattr(exporter, "_verified_targets", hold)
    held = evaluate_heldout_inference(run, library, database, run / "held.json")
    assert held["recall"] == 0.0
    assert held["sources"][0]["held_reason"].startswith("Uncertain candidate evidence")
