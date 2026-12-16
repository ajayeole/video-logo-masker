"""CPU-only contract checks for review and release boundaries."""

import json
from pathlib import Path

import pytest

from video_logo_masker.core.exceptions import ConfigurationError
from video_logo_masker.training.artifacts import sha256_file
from video_logo_masker.training.release import load_release, promote_release
from video_logo_masker.training.workbench import _config
from video_logo_masker.training.workbench import _fork_reviewed_inputs
from video_logo_masker.training.workbench import run_workbench
from video_logo_masker.training.review_library import ReviewLibrary


def _put(path: Path, value: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _evidence(root: Path):
    run = root / "run"
    model = run / "model" / "fit" / "best.pt"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"mock checkpoint; not a real model")
    digest = sha256_file(model)
    _put(run / "run.json", {"status": "EVALUATION_REQUIRED"})
    _put(run / "model" / "run.json", {
        "status": "COMPLETED", "best_checkpoint": {"path": str(model), "sha256": digest},
    })
    _put(run / "split" / "split_manifest.json", {
        "groups": {"source-train": "train", "source-val": "val", "source-test": "test"},
        "dataset_fingerprint": "fixture",
    })
    library = root / "library"
    _put(library / "manifest.json", {"version": "fixture", "references": []})
    common = {"checkpoint_sha256": digest, "sources": [{"source_video": "source-test"}]}
    candidate = _put(run / "heldout-candidates.json", {
        **common, "sources": [{"source_video": "source-test", "true_positives": 171,
                               "false_positives": 9, "false_negatives": 19}],
        "evaluation_status": "held_out_inference", "iou_threshold": 0.5,
        "candidate_stage": "verified_for_export",
        "precision": 0.95, "recall": 0.90, "reference_version": "fixture",
        "dataset_fingerprint": "fixture",
    })
    sample_video = root / "sample.mp4"
    sample_video.write_bytes(b"mock video")
    mask = _put(run / "heldout-masks.json", {
        **common, "sources": [{"source_video": "source-test", "per_frame_coverage": 0.98,
                               "absent_masked_frames": 0, "video": str(sample_video),
                               "sha256": sha256_file(sample_video)}],
        "evaluation_status": "decoded_held_out", "per_frame_coverage": 0.98,
        "absent_masked_frames": 0, "dataset_fingerprint": "fixture",
    })
    sample = _put(run / "sample-review.json", {
        "status": "approved", "reviewer": "tester",
        "sources": [{"source_video": "source-test", "video": str(sample_video),
                     "sha256": sha256_file(sample_video), "decision": "approved"}],
    })
    rules = _put(root / "rules.json", {"version": 1})
    profiles = _put(root / "profiles.json", {"version": 1})
    return run, library, candidate, mask, sample, rules, profiles, root / "releases"


def test_release_refuses_diagnostic_and_no_release(tmp_path):
    paths = _evidence(tmp_path)
    candidate = paths[2]
    data = json.loads(candidate.read_text())
    data["evaluation_status"] = "diagnostic_only"
    _put(candidate, data)
    with pytest.raises(ConfigurationError, match="held-out model inference"):
        promote_release(*paths, "reviewer")
    with pytest.raises(ConfigurationError, match="No approved release"):
        load_release(paths[-1])


def test_release_refuses_source_leakage(tmp_path):
    paths = _evidence(tmp_path)
    library = paths[1]
    _put(library / "manifest.json", {
        "version": "fixture", "references": [{
            "source_video": "source-test", "path": "references/test.png", "sha256": "00",
        }],
    })
    with pytest.raises(ConfigurationError, match="Held-out sources"):
        promote_release(*paths, "reviewer")


def test_release_refuses_held_or_legacy_candidate_reports(tmp_path):
    paths = _evidence(tmp_path)
    candidate = paths[2]
    report = json.loads(candidate.read_text())
    report["sources"][0]["held_reason"] = "Uncertain candidate evidence"
    _put(candidate, report)
    with pytest.raises(ConfigurationError, match="held by runtime candidate verification"):
        promote_release(*paths, "reviewer")
    report["sources"][0].pop("held_reason")
    report.pop("candidate_stage")
    _put(candidate, report)
    with pytest.raises(ConfigurationError, match="held-out model inference"):
        promote_release(*paths, "reviewer")


def test_approved_release_is_hashed_and_tampering_is_rejected(tmp_path):
    paths = _evidence(tmp_path)
    record = promote_release(*paths, "reviewer")
    folder, manifest = load_release(paths[-1])
    assert manifest["release_id"] == record["release_id"]
    (folder / "model.pt").write_bytes(b"changed")
    with pytest.raises(ConfigurationError, match="changed"):
        load_release(paths[-1])


def test_workbench_requires_distinct_existing_sources(tmp_path):
    source = tmp_path / "one.mp4"
    source.write_bytes(b"fixture")
    config = tmp_path / "workflow.yaml"
    config.write_text(
        "version: 1\nworkspace: runs\ntraining_config: fit.yaml\n"
        "sources: [one.mp4, one.mp4]\n", encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="distinct"):
        _config(config)


def test_new_iteration_preserves_decisions_and_resets_reference_crops(tmp_path):
    parent, child = tmp_path / "prior", tmp_path / "next"
    (parent / "clips").mkdir(parents=True)
    (parent / "clips" / "manifest.json").write_text("{}")
    (parent / "clips" / "frame.png").write_bytes(b"sampled frame")
    with ReviewLibrary(parent / "reviews.sqlite") as review:
        with review.db:
            review.db.execute("INSERT INTO sources VALUES (?,?,?,?,?)",
                              ("source-x", "source.mp4", "abc", 128, 96))
            review.db.execute("""INSERT INTO candidates
                (id,source_id,proposal_id,box_json,status,identity,visible_json,evidence_json,reviewed_by)
                VALUES (?,?,?,?,?,?,?,?,?)""", (
                    "source-x:candidate-001", "source-x", "candidate-001", "{}",
                    "approved", "brand", "[[0,1]]", "{}", "person",
                ))
            review.db.execute("INSERT INTO source_reviews(source_id,reviewer) VALUES (?,?)",
                              ("source-x", "person"))
            review.db.execute("""INSERT INTO reference_crops
                (id,candidate_id,identity,source_pts,path,sha256) VALUES (?,?,?,?,?,?)""",
                ("crop", "source-x:candidate-001", "brand", "0", "crop.png", "hash"))
    child.mkdir()
    _fork_reviewed_inputs(parent, child)
    with ReviewLibrary(parent / "reviews.sqlite") as prior:
        assert prior.db.execute("SELECT COUNT(*) FROM reference_crops").fetchone()[0] == 1
    with ReviewLibrary(child / "reviews.sqlite") as current:
        assert current.db.execute("SELECT status FROM candidates").fetchone()[0] == "approved"
        assert current.db.execute("SELECT COUNT(*) FROM source_reviews").fetchone()[0] == 1
        assert current.db.execute("SELECT COUNT(*) FROM reference_crops").fetchone()[0] == 0
        assert current.db.execute("SELECT action FROM source_events").fetchone()[0] == "iteration_copy"
    assert (child / "clips" / "frame.png").read_bytes() == b"sampled frame"


def test_train_resume_applies_output_review_and_promotes(monkeypatch, tmp_path):
    from video_logo_masker.training.clips import _source_id

    source = tmp_path / "source.mp4"
    source.write_bytes(b"fixture source")
    source_id = _source_id(sha256_file(source))
    workspace = tmp_path / "workspace"
    run = workspace / "runs" / "saved"
    (run / "clips").mkdir(parents=True)
    (run / "reviewed-raw").mkdir()
    (run / "split").mkdir()
    (run / "model").mkdir()
    (run / "clips" / "manifest.json").write_text(json.dumps({
        "sources": [{"source_video": source_id, "path": str(source),
                     "sha256": sha256_file(source)}],
    }))
    (run / f"{source_id}-review.html").write_text("reviewed")
    (run / "sample-output-review.html").write_text("sample board")
    (run / "heldout-masks.json").write_text("{}")
    (run / "heldout-candidates.json").write_text("{}")
    (run / "model" / "run.json").write_text(json.dumps({
        "status": "COMPLETED", "best_checkpoint": {"path": "model.pt", "sha256": "mock"},
    }))
    with ReviewLibrary(run / "reviews.sqlite") as review:
        with review.db:
            review.db.execute("INSERT INTO sources VALUES (?,?,?,?,?)",
                              (source_id, str(source), sha256_file(source), 128, 96))
            review.db.execute("INSERT INTO source_reviews(source_id,reviewer) VALUES (?,?)",
                              (source_id, "human"))
    config = tmp_path / "workflow.yaml"
    training = tmp_path / "fit.yaml"
    training.write_text("dataset: data.yaml\nmodel: starting.pt\noutput: run\ndevice: cpu\n")
    config.write_text(f"version: 1\nworkspace: {workspace}\ntraining_config: {training}\n"
                      f"sources: [{source}]\n")
    (run / "run.json").write_text(json.dumps({
        "format_version": 1, "run_id": "saved", "config": str(config.resolve()),
        "sources": [str(source)], "status": "OUTPUT_REVIEW_REQUIRED",
    }))
    sample = tmp_path / "sample.json"
    sample.write_text(json.dumps({"status": "approved", "reviewer": "human",
                                  "sources": [{"source_video": source_id}]}))
    import video_logo_masker.training.workbench as module
    import video_logo_masker.training.release as release_module

    monkeypatch.setattr(module, "_reference_snapshot", lambda *_args, **_kwargs: run / "library")
    monkeypatch.setattr(release_module, "promote_release",
                        lambda *_args, **_kwargs: {"release_id": "approved-fixture"})
    result = run_workbench(config, resume="saved", sample_review=sample, reviewer="human")
    assert result["status"] == "APPROVED"
    assert result["release"]["release_id"] == "approved-fixture"
    assert json.loads((run / "run.json").read_text())["status"] == "APPROVED"


def test_train_records_failed_heldout_candidate_gate_before_rendering(monkeypatch, tmp_path):
    from video_logo_masker.training.clips import _source_id
    import video_logo_masker.training.workbench as module
    import video_logo_masker.training.output_review as output_review

    source = tmp_path / "source.mp4"
    source.write_bytes(b"fixture source")
    source_id = _source_id(sha256_file(source))
    run = tmp_path / "workspace" / "runs" / "saved"
    for name in ("clips", "reviewed-raw", "split", "model"):
        (run / name).mkdir(parents=True)
    _put(run / "clips" / "manifest.json", {"sources": [{
        "source_video": source_id, "path": str(source), "sha256": sha256_file(source),
    }]})
    _put(run / "model" / "run.json", {"status": "COMPLETED", "best_checkpoint": {
        "path": "model.pt", "sha256": "fixture",
    }})
    _put(run / "heldout-candidates.json", {"candidate_stage": "verified_for_export",
                                            "precision": 1 / 36, "recall": 1.0,
                                            "sources": [{"source_video": source_id,
                                                         "held_reason": None}]})
    (run / f"{source_id}-review.html").write_text("reviewed")
    with ReviewLibrary(run / "reviews.sqlite") as review:
        with review.db:
            review.db.execute("INSERT INTO sources VALUES (?,?,?,?,?)",
                              (source_id, str(source), sha256_file(source), 128, 96))
            review.db.execute("INSERT INTO source_reviews(source_id,reviewer) VALUES (?,?)",
                              (source_id, "human"))
    training = tmp_path / "fit.yaml"
    training.write_text("dataset: data.yaml\nmodel: starting.pt\noutput: run\ndevice: cpu\n")
    config = tmp_path / "workflow.yaml"
    config.write_text(f"version: 1\nworkspace: {tmp_path / 'workspace'}\n"
                      f"training_config: {training}\nsources: [{source}]\n")
    _put(run / "run.json", {"format_version": 1, "run_id": "saved",
                             "config": str(config.resolve()), "sources": [str(source)],
                             "status": "EVALUATION_REQUIRED"})
    monkeypatch.setattr(module, "_reference_snapshot", lambda *_args, **_kwargs: run / "library")
    monkeypatch.setattr(output_review, "evaluate_run_outputs",
                        lambda *_args, **_kwargs: pytest.fail("Failed candidate gate must not render"))
    result = run_workbench(config, resume="saved")
    assert result["status"] == "QUALITY_FAILED"
    assert "2.8%/100.0%" in result["reason"]
    assert json.loads((run / "run.json").read_text())["status"] == "QUALITY_FAILED"
