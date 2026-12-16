"""Resumable candidate and output review, fit, and explicit release approval."""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import uuid
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import yaml

from video_logo_masker.core.exceptions import ConfigurationError
from video_logo_masker.training.artifacts import sha256_file, write_json
from video_logo_masker.training.settings import load_training
from video_logo_masker.video.formats import CONTAINERS

_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def _path(base: Path, value: object, name: str) -> Path:
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ConfigurationError(f"workflow.{name} must be a nonempty path")
    return (base / value).resolve()


def _config(path: Path) -> dict[str, object]:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigurationError(f"Cannot read training workflow {path}: {exc}") from exc
    if not isinstance(raw, dict) or raw.get("version") != 1:
        raise ConfigurationError("Training workflow requires version: 1")
    allowed = {"version", "sources", "input_dir", "workspace", "training_config",
               "rules", "profiles", "releases", "seed"}
    if set(raw) - allowed or ("sources" in raw) == ("input_dir" in raw):
        raise ConfigurationError("Choose sources or input_dir and no unknown workflow keys")
    base = path.resolve().parent
    if "input_dir" in raw:
        folder = _path(base, raw["input_dir"], "input_dir")
        if not folder.is_dir():
            raise ConfigurationError(f"Training input directory does not exist: {folder}")
        sources = sorted(p for p in folder.iterdir() if p.suffix.lower() in CONTAINERS)
    else:
        if not isinstance(raw["sources"], list):
            raise ConfigurationError("workflow.sources must be a list")
        sources = [_path(base, value, "sources") for value in raw["sources"]]
    if not sources or any(not p.is_file() or p.suffix.lower() not in CONTAINERS for p in sources) or (
        len(set(sources)) != len(sources)
    ):
        raise ConfigurationError("Training sources must be existing, distinct supported video files")
    seed = raw.get("seed", 42)
    if type(seed) is not int or seed < 0:
        raise ConfigurationError("workflow.seed must be a nonnegative integer")
    workspace = _path(base, raw.get("workspace"), "workspace")
    return {"sources": sources, "workspace": workspace,
            "training_config": _path(base, raw.get("training_config"), "training_config"),
            "rules": _path(base, raw["rules"], "rules") if "rules" in raw else None,
            "profiles": _path(base, raw["profiles"], "profiles") if "profiles" in raw else None,
            "releases": _path(base, raw["releases"], "releases") if "releases" in raw else
            workspace.parent / "releases",
            "seed": seed}


def _save(path: Path, state: dict[str, object]) -> None:
    write_json(path, state, replace=path.exists())


def _runtime_inputs(run: Path, config: dict[str, object]) -> tuple[Path, Path]:
    rules = config["rules"] or run / "rules.json"
    profiles = config["profiles"] or run / "profiles.json"
    assert isinstance(rules, Path) and isinstance(profiles, Path)
    if config["rules"] is None and not rules.exists():
        write_json(rules, {"version": 1, "minimum_sample_hits": 3, "confidence": 0.25,
                           "image_size": 960, "padding_pixels": 5,
                           "validation_tolerance_ms": 5})
    if config["profiles"] is None and not profiles.exists():
        write_json(profiles, {"version": 1, "profiles": {
            "default": {"allowed": [], "excluded": []},
        }})
    for path in (rules, profiles):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ConfigurationError(f"Cannot read runtime release input {path}: {exc}") from exc
        if not isinstance(payload, dict) or payload.get("version") != 1:
            raise ConfigurationError(f"Runtime release input requires version 1: {path}")
    return rules, profiles


def _reference_snapshot(run: Path, database: Path, split: Path,
                        confirmed: tuple[str, ...], reviewer: str | None) -> Path:
    from video_logo_masker.training.review_library import ReviewLibrary
    from video_logo_masker.video.metadata import probe_video

    output = run / "library"
    if output.exists():
        return output
    groups = json.loads((split / "split_manifest.json").read_text(encoding="utf-8"))["groups"]
    test_sources = tuple(source for source, part in groups.items() if part == "test")
    with ReviewLibrary(database) as library:
        rows = library.db.execute("""SELECT c.id,c.source_id,c.visible_json,r.reviewer,s.path
            FROM candidates c JOIN source_reviews r ON r.source_id=c.source_id
            JOIN sources s ON s.id=c.source_id
            WHERE c.status='approved' ORDER BY c.source_id,c.id""").fetchall()
        for row in rows:
            if row["source_id"] in test_sources:
                continue
            intervals = [(Fraction(start), Fraction(end))
                         for start, end in json.loads(row["visible_json"])]
            if not intervals:
                raise ConfigurationError(f"Approved candidate has no visible interval: {row['id']}")
            start, end = max(intervals, key=lambda item: item[1] - item[0])
            duration = probe_video(Path(row["path"])).duration
            if duration is None or min(end, duration) <= start:
                raise ConfigurationError(f"No in-range visible interval for {row['id']}")
            end = min(end, duration)
            for part in (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)):
                at = start + (end - start) * part
                try:
                    library.add_reference(row["id"], at, reviewer or row["reviewer"],
                                          confirm_merge=row["id"] in confirmed)
                except ConfigurationError as exc:
                    if "reviewer must confirm merge" in str(exc):
                        raise ConfigurationError(
                            f"{exc}; resume train with --confirm-reference-merge {row['id']} "
                            "--reviewer NAME"
                        ) from exc
                    raise
        library.freeze(output, exclude_sources=test_sources)
    return output


def _fork_reviewed_inputs(parent: Path, run: Path) -> None:
    """Clone immutable source clips and human decisions for a corrected fit."""
    if not (parent / "clips" / "manifest.json").is_file() or not (
        parent / "reviews.sqlite"
    ).is_file():
        raise ConfigurationError(f"Previous training run is incomplete: {parent}")

    def link_or_copy(source: str, destination: str) -> str:
        try:
            os.link(source, destination)
        except OSError:
            shutil.copy2(source, destination)
        return destination

    shutil.copytree(parent / "clips", run / "clips", copy_function=link_or_copy)
    with sqlite3.connect(parent / "reviews.sqlite") as source:
        with sqlite3.connect(run / "reviews.sqlite") as destination:
            source.backup(destination)
            # Old reference history remains in events; new crops are selected from
            # the corrected source review, while the parent run remains immutable.
            destination.execute("DELETE FROM reference_crops")
            destination.execute("""INSERT INTO source_events(source_id,reviewer,action,details_json)
                SELECT id,'workbench','iteration_copy',? FROM sources""",
                (json.dumps({"parent_run": parent.name}),))
            destination.commit()


def run_workbench(
    config_path: Path, *, resume: str | None = None, new_iteration: str | None = None,
    review_file: Path | None = None,
    sample_review: Path | None = None, reviewer: str | None = None,
    confirmed_merges: tuple[str, ...] = (), dry_run: bool = False,
) -> dict[str, object]:
    """Prepare candidates, fit, render held-out samples and approve explicitly."""
    from video_logo_masker.detection.overlay_candidates import analyze_overlays
    from video_logo_masker.training.clips import _sha256, _source_id, prepare_training_clips
    from video_logo_masker.training.review_board import apply_review_file, write_review_board
    from video_logo_masker.training.review_labels import export_reviewed_labels
    from video_logo_masker.training.review_library import ReviewLibrary
    from video_logo_masker.training.split import split_dataset
    from video_logo_masker.training.yolo import train_model

    config = _config(config_path)
    if resume is not None and not _RUN_ID.fullmatch(resume):
        raise ConfigurationError("Invalid training run ID")
    if new_iteration is not None and (resume is not None or not _RUN_ID.fullmatch(new_iteration)):
        raise ConfigurationError("Choose a valid --resume or --new-iteration")
    if review_file is not None and (resume is None and new_iteration is None or
                                    not reviewer or not reviewer.strip()):
        raise ConfigurationError("--review-file requires a run and --reviewer")
    if sample_review is not None and (resume is None or not reviewer or not reviewer.strip()):
        raise ConfigurationError("--sample-review requires --resume and --reviewer")
    if confirmed_merges and (resume is None or not reviewer or not reviewer.strip()):
        raise ConfigurationError("Reference merge confirmation requires --resume and --reviewer")
    run_id = resume or uuid.uuid4().hex[:12]
    workspace: Path = config["workspace"]  # type: ignore[assignment]
    run = workspace / "runs" / run_id
    state_path = run / "run.json"
    sources: list[Path] = config["sources"]  # type: ignore[assignment]
    if resume is None:
        parent = None
        if new_iteration is not None:
            parent = workspace / "runs" / new_iteration
            try:
                previous = json.loads((parent / "run.json").read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ConfigurationError(f"Cannot read previous training run {new_iteration}: {exc}") from exc
            if previous.get("sources") != [str(p) for p in sources]:
                raise ConfigurationError("A new iteration must use the same source videos")
        run.mkdir(parents=True, exist_ok=False)
        state: dict[str, object] = {"format_version": 1, "run_id": run_id,
                                    "config": str(config_path.resolve()),
                                    "sources": [str(p) for p in sources], "status": "PREPARING"}
        if parent is not None:
            _fork_reviewed_inputs(parent, run)
            state["parent_run"] = new_iteration
        _save(state_path, state)
    else:
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ConfigurationError(f"Cannot resume training run {run_id}: {exc}") from exc
        if state.get("format_version") != 1 or state.get("config") != str(config_path.resolve()) or (
            state.get("sources") != [str(p) for p in sources]
        ):
            raise ConfigurationError("Training workflow changed; create a new run")
    rules_path, profiles_path = _runtime_inputs(run, config)
    fingerprints = {
        "workflow": sha256_file(config_path),
        "training": sha256_file(config["training_config"]),  # type: ignore[arg-type]
        "rules": sha256_file(rules_path), "profiles": sha256_file(profiles_path),
    }
    if state.get("configuration_fingerprints") not in (None, fingerprints):
        raise ConfigurationError("Training or release configuration changed; create a new iteration")
    state["configuration_fingerprints"] = fingerprints
    _save(state_path, state)
    if state.get("status") == "APPROVED" and review_file is None and sample_review is None:
        return {"run_id": run_id, "status": "APPROVED", "release": state.get("release")}

    bundle, database = run / "clips", run / "reviews.sqlite"
    if not bundle.exists():
        prepare_training_clips(sources, bundle)
    source_records = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))["sources"]
    if {item["path"]: item["sha256"] for item in source_records} != {
        str(source): _sha256(source) for source in sources
    }:
        raise ConfigurationError("A training source changed since clip preparation; start a new run")
    source_ids = [item["source_video"] for item in source_records]
    with ReviewLibrary(database) as library:
        if review_file is not None and (run / "reviewed-raw").exists():
            raise ConfigurationError("A prepared run is immutable; use --new-iteration for corrections")
        for source in sources:
            source_id = _source_id(_sha256(source))
            if library.db.execute("SELECT 1 FROM sources WHERE id=?", (source_id,)).fetchone():
                continue
            report = run / f"{source_id}-candidates.json"
            write_json(report, analyze_overlays(source))
            library.import_report(report)
        if review_file is not None:
            apply_review_file(library, review_file)
        pending = []
        for source_id in source_ids:
            signed = library.db.execute("SELECT 1 FROM source_reviews WHERE source_id=?",
                                        (source_id,)).fetchone()
            unresolved = library.db.execute(
                "SELECT 1 FROM candidates WHERE source_id=? AND status='needs_review' LIMIT 1",
                (source_id,)).fetchone()
            if not signed and not unresolved and reviewer and reviewer.strip():
                library.complete_source(source_id, reviewer)
                signed = True
            if not signed:
                pending.append(source_id)
            board = run / f"{source_id}-review.html"
            if review_file is not None and board.exists():
                temporary_board = board.with_name(f".{board.name}.{uuid.uuid4().hex}.tmp")
                try:
                    write_review_board(library, source_id, temporary_board)
                    temporary_board.replace(board)
                finally:
                    temporary_board.unlink(missing_ok=True)
            elif not board.exists():
                write_review_board(library, source_id, board)
    if pending:
        state["status"] = "REVIEW_REQUIRED"
        _save(state_path, state)
        return {"run_id": run_id, "status": state["status"], "pending_sources": pending,
                "review_boards": [str(run / f"{sid}-review.html") for sid in pending],
                "next_action": "Review boards; resume with --review-file FILE --reviewer NAME"}

    raw, split = run / "reviewed-raw", run / "split"
    with ReviewLibrary(database) as library:
        if not raw.exists():
            export_reviewed_labels(bundle, library, raw, sources=tuple(source_ids))
    if not split.exists():
        split_dataset(raw, split, seed=config["seed"])  # type: ignore[arg-type]
    reference_library = _reference_snapshot(run, database, split, confirmed_merges, reviewer)
    settings = replace(load_training(config["training_config"]),  # type: ignore[arg-type]
                       dataset=split / "data.yaml", output=run / "model")
    if dry_run:
        state["status"] = "READY_TO_FIT"
        _save(state_path, state)
        return {"run_id": run_id, "status": state["status"],
                "fit": train_model(settings, dry_run=True)}
    report_path = settings.output / "run.json"
    if report_path.exists():
        result = json.loads(report_path.read_text(encoding="utf-8"))
        if result.get("status") != "COMPLETED":
            raise ConfigurationError("Previous fit failed; start a new training iteration")
    else:
        result = train_model(settings)
    state["status"] = "EVALUATION_REQUIRED"
    state["best_checkpoint"] = result.get("best_checkpoint")
    _save(state_path, state)
    if (run / "sample-output-review.html").exists() and (run / "heldout-masks.json").exists():
        evaluation = {
            "candidate_report": str(run / "heldout-candidates.json"),
            "mask_report": str(run / "heldout-masks.json"),
            "sample_board": str(run / "sample-output-review.html"),
        }
    else:
        from video_logo_masker.training.candidate_quality import evaluate_heldout_inference
        from video_logo_masker.training.output_review import evaluate_run_outputs

        candidate_path = run / "heldout-candidates.json"
        candidates = (json.loads(candidate_path.read_text(encoding="utf-8"))
                      if candidate_path.exists() else evaluate_heldout_inference(
                          run, reference_library, database, candidate_path, device=settings.device,
                          rules_path=rules_path, profiles_path=profiles_path))
        if candidates.get("candidate_stage") != "verified_for_export":
            raise ConfigurationError("A legacy raw-proposal report cannot qualify; start a new iteration")
        held = [row for row in candidates["sources"] if row.get("held_reason")]
        if candidates["precision"] < 0.95 or candidates["recall"] < 0.90 or held:
            state["status"] = "QUALITY_FAILED"
            state["reason"] = ("Held-out candidate precision/recall below 95%/90%: "
                               f"{candidates['precision']:.1%}/{candidates['recall']:.1%}; "
                               f"held sources: {len(held)}")
            _save(state_path, state)
            return {"run_id": run_id, "status": state["status"], "reason": state["reason"],
                    "candidate_report": str(candidate_path),
                    "next_action": "Add independent reviewed sources in a new run, or correct rules in a new iteration"}
        evaluation = evaluate_run_outputs(run, database, reference_library, rules_path,
                                          profiles_path, device=settings.device)
    if sample_review is None:
        state["status"] = "OUTPUT_REVIEW_REQUIRED"
        _save(state_path, state)
        return {"run_id": run_id, "status": state["status"], **evaluation,
                "next_action": "Watch the sample board; resume train with --sample-review FILE --reviewer NAME"}
    try:
        decisions = json.loads(sample_review.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigurationError(f"Cannot read sample output decisions: {exc}") from exc
    if not isinstance(decisions, dict) or decisions.get("reviewer") != reviewer:
        raise ConfigurationError("Sample output reviewer must match --reviewer")
    if decisions.get("status") != "approved":
        state["status"] = "CORRECTION_REQUIRED"
        _save(state_path, state)
        return {"run_id": run_id, "status": state["status"],
                "next_action": "Correct labels or rules in a new training iteration"}
    stored_review = run / "sample-review.json"
    if stored_review.exists():
        raise ConfigurationError("Sample review already applied to this training run")
    write_json(stored_review, decisions)
    from video_logo_masker.training.release import promote_release

    try:
        release = promote_release(
            run, reference_library, run / "heldout-candidates.json", run / "heldout-masks.json",
            stored_review, rules_path, profiles_path, config["releases"], reviewer,  # type: ignore[arg-type]
        )
    except ConfigurationError as exc:
        state["status"] = "QUALITY_FAILED"
        state["reason"] = str(exc)
        _save(state_path, state)
        return {"run_id": run_id, "status": state["status"], "reason": str(exc),
                "next_action": "Correct and retrain with --new-iteration RUN_ID"}
    state["status"] = "APPROVED"
    state["release"] = release
    _save(state_path, state)
    return {"run_id": run_id, "status": state["status"], "release": release}
