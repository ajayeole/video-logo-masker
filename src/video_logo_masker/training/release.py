"""Immutable approved releases and a fail-closed promotion gate."""

from __future__ import annotations

import json
import os
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from video_logo_masker.core.exceptions import ConfigurationError
from video_logo_masker.storage.release_catalog import load_release
from video_logo_masker.training.artifacts import sha256_file


def _json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigurationError(f"Cannot read release evidence {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigurationError(f"Expected an object in {path}")
    return data


def _source_ids(rows: object) -> set[str]:
    if not isinstance(rows, list) or not rows or any(
        not isinstance(row, dict) or not isinstance(row.get("source_video"), str) for row in rows
    ):
        raise ConfigurationError("Quality report needs per-source evidence")
    result = {row["source_video"] for row in rows}
    if len(result) != len(rows):
        raise ConfigurationError("Quality report repeats a source")
    return result


def _gate(run: Path, library: Path, candidate: dict, mask: dict, samples: dict,
          checkpoint_hash: str) -> dict:
    state = _json(run / "run.json")
    fit = _json(run / "model" / "run.json")
    split = _json(run / "split" / "split_manifest.json")
    reference = _json(library / "manifest.json")
    if state.get("status") != "EVALUATION_REQUIRED" or fit.get("status") != "COMPLETED":
        raise ConfigurationError("Training run has no completed checkpoint to promote")
    groups = split.get("groups")
    if not isinstance(groups, dict):
        raise ConfigurationError("Training run lacks a source-level split")
    test_sources = {source for source, group in groups.items() if group == "test"}
    if not test_sources or not any(group == "train" for group in groups.values()):
        raise ConfigurationError("Promotion requires distinct training and held-out sources")
    if candidate.get("evaluation_status") != "held_out_inference" or (
        candidate.get("candidate_stage") != "verified_for_export"
    ) or (
        candidate.get("checkpoint_sha256") != checkpoint_hash
    ) or candidate.get("iou_threshold") != 0.5 or (
        candidate.get("reference_version") != reference.get("version")
    ) or candidate.get("dataset_fingerprint") != split.get("dataset_fingerprint"):
        raise ConfigurationError("Candidate report must come from held-out model inference at IoU 0.5")
    candidate_rows = candidate.get("sources")
    if _source_ids(candidate_rows) != test_sources:
        raise ConfigurationError("Candidate report does not cover exactly the held-out sources")
    if any(row.get("held_reason") for row in candidate_rows):
        raise ConfigurationError("A held-out source was held by runtime candidate verification")
    try:
        tp = sum(row["true_positives"] for row in candidate_rows)
        fp = sum(row["false_positives"] for row in candidate_rows)
        fn = sum(row["false_negatives"] for row in candidate_rows)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
    except (KeyError, TypeError, ZeroDivisionError) as exc:
        raise ConfigurationError("Candidate report lacks source-level counts") from exc
    if abs(candidate.get("precision", -1) - precision) > 1e-9 or (
        abs(candidate.get("recall", -1) - recall) > 1e-9
    ):
        raise ConfigurationError("Candidate totals disagree with source-level counts")
    if precision < 0.95 or recall < 0.90:
        raise ConfigurationError("Held-out candidate precision/recall is below 95%/90%")
    if mask.get("evaluation_status") != "decoded_held_out" or (
        mask.get("checkpoint_sha256") != checkpoint_hash
    ) or mask.get("dataset_fingerprint") != split.get("dataset_fingerprint") or (
        _source_ids(mask.get("sources")) != test_sources
    ):
        raise ConfigurationError("Decoded mask report does not cover the held-out checkpoint and sources")
    for row in mask["sources"]:
        if row.get("per_frame_coverage", 0) < 0.98 or row.get("absent_masked_frames") != 0 or (
            row.get("short_internal_gaps")
        ):
            raise ConfigurationError("A held-out source failed decoded mask coverage or absence checks")
    if mask.get("per_frame_coverage", 0) < 0.98 or mask.get("absent_masked_frames") != 0:
        raise ConfigurationError("Decoded mask coverage or absent-interval preservation failed")
    if samples.get("status") != "approved" or not samples.get("reviewer") or (
        _source_ids(samples.get("sources")) != test_sources
    ):
        raise ConfigurationError("Human review of representative held-out outputs is required")
    measured_outputs = {row["source_video"]: row for row in mask["sources"]}
    for row in samples["sources"]:
        video = Path(row.get("video", ""))
        if not video.is_file() or sha256_file(video) != row.get("sha256") or (
            row.get("decision") != "approved"
        ) or row.get("video") != measured_outputs[row["source_video"]].get("video") or (
            row.get("sha256") != measured_outputs[row["source_video"]].get("sha256")
        ):
            raise ConfigurationError("A reviewed sample output is missing, changed or not approved")
    references = reference.get("references")
    if not isinstance(references, list) or not reference.get("version"):
        raise ConfigurationError("Reference library is not a frozen snapshot")
    if any(row.get("source_video") in test_sources for row in references):
        raise ConfigurationError("Held-out sources cannot supply their own reference crops")
    for row in references:
        image = library / row["path"]
        if not image.is_file() or sha256_file(image) != row["sha256"]:
            raise ConfigurationError(f"Reference crop missing or changed: {image}")
    return {"test_sources": sorted(test_sources), "library_version": reference["version"],
            "dataset_fingerprint": split.get("dataset_fingerprint")}


def promote_release(
    run: Path, library: Path, candidate_report: Path, mask_report: Path,
    sample_review: Path, rules: Path, profiles: Path, releases: Path, reviewer: str,
) -> dict[str, object]:
    """Approve a measured run; copy and hash all runtime inputs atomically."""
    if not reviewer.strip():
        raise ConfigurationError("A named human approver is required")
    if candidate_report.resolve() != (run / "heldout-candidates.json").resolve() or (
        mask_report.resolve() != (run / "heldout-masks.json").resolve()
    ) or sample_review.resolve() != (run / "sample-review.json").resolve():
        raise ConfigurationError("Release evidence must be generated and reviewed inside the training run")
    fit = _json(run / "model" / "run.json")
    best = fit.get("best_checkpoint")
    if not isinstance(best, dict) or not isinstance(best.get("path"), str):
        raise ConfigurationError("Training run has no best checkpoint")
    model = Path(best["path"])
    if not model.is_file() or (digest := sha256_file(model)) != best.get("sha256"):
        raise ConfigurationError("Best checkpoint missing or changed")
    candidate = _json(candidate_report)
    mask = _json(mask_report)
    samples = _json(sample_review)
    gate = _gate(run, library, candidate, mask, samples, digest)
    rules_data, profiles_data = _json(rules), _json(profiles)
    if rules_data.get("version") != 1 or profiles_data.get("version") != 1:
        raise ConfigurationError("Detection rules and area profiles require version 1")
    release_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    releases.mkdir(parents=True, exist_ok=True)
    destination = releases / release_id
    with TemporaryDirectory(prefix=".release-", dir=releases) as temporary:
        stage = Path(temporary)
        shutil.copyfile(model, stage / "model.pt")
        shutil.copytree(library, stage / "library")
        evidence = stage / "evidence"
        evidence.mkdir()
        for source, name in ((candidate_report, "candidates.json"), (mask_report, "masks.json"),
                             (sample_review, "sample-review.json"), (rules, "rules.json"),
                             (profiles, "profiles.json")):
            shutil.copyfile(source, evidence / name)
        manifest = {
            "format_version": 1, "status": "APPROVED", "release_id": release_id,
            "approved_by": reviewer.strip(), "approved_at": datetime.now(UTC).isoformat(),
            "run_id": run.name, "model_sha256": digest, **gate,
            "files": {str(item.relative_to(stage)): sha256_file(item)
                      for item in stage.rglob("*") if item.is_file()},
        }
        (stage / "release.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.rename(stage, destination)
    return {"release_id": release_id, "path": str(destination), "status": "APPROVED"}
