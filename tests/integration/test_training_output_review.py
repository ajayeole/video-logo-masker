"""Held-out preview and reviewer-board checks with real decoded video."""

import json
from fractions import Fraction

import pytest

from video_logo_masker.core.models import BoundingBox, LogoDetection
from video_logo_masker.training.artifacts import sha256_file
from video_logo_masker.training.output_review import evaluate_run_outputs
from video_logo_masker.training.workbench import _reference_snapshot
from video_logo_masker.training.review_library import ReviewLibrary
from video_logo_masker.video.synthetic import generate_synthetic

pytest.importorskip("av")
pytest.importorskip("cv2")


def test_training_renders_and_scores_sample_before_human_approval(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    generate_synthetic(source, width=128, height=96, vfr=True, audio=True)
    proposal = tmp_path / "proposal.json"
    box = BoundingBox(2, 2, 18, 18)
    proposal.write_text(json.dumps({
        "input": str(source), "width": 128, "height": 96,
        "candidates": [{"id": "one", "box": {"x1": 2, "y1": 2, "x2": 18, "y2": 18},
                        "status": "needs_review"}],
    }), encoding="utf-8")
    database = tmp_path / "reviews.sqlite"
    with ReviewLibrary(database) as review:
        imported = review.import_report(proposal)
        source_id = imported["source_video"]
        review.decide(imported["candidate_ids"][0], "approved", "person",
                      identity="sample", visible=((Fraction(), Fraction(2)),))
        review.complete_source(source_id, "person")

    run = tmp_path / "run"
    (run / "split").mkdir(parents=True)
    (run / "split" / "split_manifest.json").write_text(json.dumps({
        "groups": {"train": "train", "val": "val", source_id: "test"},
        "dataset_fingerprint": "fixture",
    }))
    model = run / "model.pt"
    model.write_bytes(b"mock checkpoint")
    (run / "run.json").write_text(json.dumps({
        "status": "EVALUATION_REQUIRED",
        "best_checkpoint": {"path": str(model), "sha256": sha256_file(model)},
    }))
    library = run / "library"
    library.mkdir()
    (library / "manifest.json").write_text(json.dumps({
        "format_version": 1, "version": "fixture", "references": [],
    }))
    rules = run / "rules.json"
    rules.write_text(json.dumps({"version": 1, "padding_pixels": 0,
                                 "minimum_sample_hits": 3}))
    profiles = run / "profiles.json"
    profiles.write_text(json.dumps({"version": 1, "profiles": {
        "default": {"allowed": [], "excluded": []},
    }}))

    def candidate_evaluation(_run, _library, _database, output, *, device,
                             rules_path=None, profiles_path=None):
        report = {"precision": 1.0, "recall": 1.0}
        output.write_text(json.dumps(report))
        return report

    class Detector:
        def __init__(self, *_args, **_kwargs):
            pass

        def load(self):
            pass

        def close(self):
            pass

        def detect(self, frame):
            return (LogoDetection(frame.index, box, 0.95),)

    import video_logo_masker.training.output_review as module

    monkeypatch.setattr(module, "evaluate_heldout_inference", candidate_evaluation)
    monkeypatch.setattr(module, "YoloLogoDetector", Detector)
    monkeypatch.setattr(module, "_verified_targets",
                        lambda *_args, **_kwargs: ([{"box": box, "identity": None}],
                                                  {"verified": 1}))
    result = evaluate_run_outputs(run, database, library, rules, profiles, device="cpu")
    mask = json.loads((run / "heldout-masks.json").read_text())
    assert mask["evaluation_status"] == "decoded_held_out"
    assert mask["sources"][0]["source_video"] == source_id
    assert mask["sources"][0]["per_frame_coverage"] >= 0.98
    assert mask["absent_masked_frames"] == 0
    board = (run / "sample-output-review.html").read_text()
    assert "Approve output" in board and source_id in board
    assert result["sample_board"].endswith("sample-output-review.html")


def test_workbench_freezes_only_non_test_approved_source_crops(tmp_path):
    sources = []
    database = tmp_path / "reviews.sqlite"
    with ReviewLibrary(database) as review:
        for index, with_audio in enumerate((False, True)):
            source = tmp_path / f"source-{index}.mp4"
            generate_synthetic(source, width=128, height=96, audio=with_audio)
            proposal = tmp_path / f"proposal-{index}.json"
            proposal.write_text(json.dumps({
                "input": str(source), "width": 128, "height": 96,
                "candidates": [{"id": "logo", "box": {
                    "x1": 2, "y1": 2, "x2": 18, "y2": 18,
                }, "status": "needs_review"}],
            }))
            imported = review.import_report(proposal)
            source_id = imported["source_video"]
            review.decide(imported["candidate_ids"][0], "approved", "person",
                          identity=f"brand-{index}", visible=((Fraction(), Fraction(1)),))
            review.complete_source(source_id, "person")
            sources.append(source_id)
    split = tmp_path / "split"
    split.mkdir()
    (split / "split_manifest.json").write_text(json.dumps({
        "groups": {sources[0]: "train", sources[1]: "test"},
    }))
    frozen = _reference_snapshot(tmp_path, database, split, (), "person")
    manifest = json.loads((frozen / "manifest.json").read_text())
    assert manifest["excluded_sources"] == [sources[1]]
    assert manifest["references"]
    assert all(row["source_video"] == sources[0] for row in manifest["references"])
