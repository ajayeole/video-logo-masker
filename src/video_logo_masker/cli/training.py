"""Register offline dataset and model workflow commands."""

import argparse
import sys
from contextlib import redirect_stdout
from fractions import Fraction
from pathlib import Path

from video_logo_masker.training.artifacts import write_json
from video_logo_masker.training.dataset import SPLITS, inspect_dataset
from video_logo_masker.training.settings import load_training
from video_logo_masker.training.split import split_dataset

COMMANDS = {
    "dataset-check", "dataset-split", "train", "train-model", "evaluate", "evaluate-masks",
    "export-checkpoint", "prepare-training-clips",
    "review-import", "review-list", "review-add", "review-decide", "review-complete",
    "reference-add", "library-freeze", "export-reviewed-labels",
    "review-board", "review-apply",
    "review-relocate-source",
    "evaluate-candidates",
    "evaluate-heldout-candidates",
    "release-promote",
    "catalog-import-kaggle",
}


def add_commands(commands: argparse._SubParsersAction) -> None:
    """Add dataset, model, and masked-video evaluation commands."""
    check = commands.add_parser("dataset-check", help="Validate the project YOLO dataset.")
    check.add_argument("--dataset", type=Path, required=True)
    check.add_argument("--report", type=Path)
    split = commands.add_parser("dataset-split", help="Split an annotated corpus by source video.")
    split.add_argument("--source", type=Path, required=True)
    split.add_argument("--output", type=Path, required=True)
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--val-fraction", type=float, default=0.2)
    split.add_argument("--test-fraction", type=float, default=0.2)
    split.add_argument("--holdout-logo", action="append", default=[])
    train = commands.add_parser("train", help="Run or resume reviewed source training.")
    train.add_argument("--config", dest="training_config", type=Path, required=True)
    train.add_argument("--resume", help="Resume a saved training run ID.")
    train.add_argument("--new-iteration", help="Reuse reviewed sources in a new fit after corrections.")
    train.add_argument("--review-file", type=Path, help="Downloaded decisions from a review board.")
    train.add_argument("--sample-review", type=Path, help="Downloaded held-out output decisions.")
    train.add_argument("--confirm-reference-merge", action="append", default=[],
                       metavar="CANDIDATE_ID", help="Confirm a proposed same-identity crop merge.")
    train.add_argument("--reviewer", help="Human reviewer applying the decisions.")
    train.add_argument("--dry-run", action="store_true", help="Validate labels and fit plan without CUDA.")
    catalog = commands.add_parser("catalog-import-kaggle",
                                  help="Import Kaggle clean artwork into the research identity catalog.")
    catalog.add_argument("--archive", type=Path, required=True)
    catalog.add_argument("--catalog", type=Path, required=True)
    fit = commands.add_parser("train-model", help="Fit a YOLO checkpoint from an existing dataset.")
    fit.add_argument("--config", dest="training_config", type=Path, required=True)
    fit.add_argument("--dry-run", action="store_true")
    score = commands.add_parser("evaluate", help="Measure detector quality for one or more YOLO checkpoints.")
    score.add_argument("--model", type=Path, action="append", required=True)
    score.add_argument("--dataset", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--split", choices=SPLITS, default="test")
    score.add_argument("--device", default="0")
    score.add_argument("--imgsz", type=int, default=960)
    masks = commands.add_parser("evaluate-masks", help="Measure mask coverage on a decoded MP4 timeline.")
    masks.add_argument("--source", type=Path, required=True)
    masks.add_argument("--video", type=Path, required=True)
    masks.add_argument("--annotations", type=Path, required=True)
    masks.add_argument("--report", type=Path, required=True)
    masks.add_argument("--target", type=float, default=0.98)
    masks.add_argument("--white-threshold", type=int, default=235)
    masks.add_argument("--timing-tolerance-ms", type=int, default=5)
    export = commands.add_parser("export-checkpoint", help="Bundle a local checkpoint with a content hash.")
    export.add_argument("--checkpoint", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    clips = commands.add_parser("prepare-training-clips", help="Create source-grouped clips and unlabeled frames.")
    inputs = clips.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", type=Path, action="append", help="Source video; repeat for multiple videos.")
    inputs.add_argument("--input-dir", type=Path, help="Use supported videos in this directory.")
    clips.add_argument("--output", type=Path, required=True)
    clips.add_argument("--chunk-seconds", type=int, default=45)
    clips.add_argument("--frame-every-seconds", type=int, default=2)
    review = commands.add_parser("review-import", help="Import candidate evidence into the review ledger.")
    review.add_argument("--report", type=Path, required=True)
    review.add_argument("--db", dest="review_db", type=Path, required=True)
    listing = commands.add_parser("review-list", help="List review candidates and their evidence.")
    listing.add_argument("--db", dest="review_db", type=Path, required=True)
    listing.add_argument("--source", help="Limit to one source-video ID.")
    board = commands.add_parser("review-board", help="Make an offline visual source-frame review sheet.")
    board.add_argument("--db", dest="review_db", type=Path, required=True)
    board.add_argument("--source", required=True)
    board.add_argument("--output", type=Path, required=True)
    apply = commands.add_parser("review-apply", help="Import downloaded visual-review decisions.")
    apply.add_argument("--db", dest="review_db", type=Path, required=True)
    apply.add_argument("--file", type=Path, required=True)
    relocate = commands.add_parser("review-relocate-source", help="Rebind a moved, hash-identical source video.")
    relocate.add_argument("--db", dest="review_db", type=Path, required=True)
    relocate.add_argument("--source", required=True)
    relocate.add_argument("--path", type=Path, required=True)
    relocate.add_argument("--reviewer", required=True)
    missed = commands.add_parser("review-add", help="Record a missed overlay for review.")
    missed.add_argument("--db", dest="review_db", type=Path, required=True)
    missed.add_argument("--source", required=True)
    missed.add_argument("--box", type=int, nargs=4, required=True, metavar=("X1", "Y1", "X2", "Y2"))
    missed.add_argument("--reviewer", required=True)
    missed.add_argument("--reason", required=True)
    decision = commands.add_parser("review-decide", help="Record a human candidate decision.")
    decision.add_argument("--db", dest="review_db", type=Path, required=True)
    decision.add_argument("--candidate", required=True)
    decision.add_argument("--decision", choices=("approved", "rejected", "negative"), required=True)
    decision.add_argument("--reviewer", required=True)
    decision.add_argument("--identity", help="Logo identity for an approved candidate.")
    decision.add_argument("--box", type=int, nargs=4, metavar=("X1", "Y1", "X2", "Y2"))
    decision.add_argument("--visible", nargs=2, action="append", metavar=("START", "END"))
    complete = commands.add_parser("review-complete", help="Sign off all candidates and intervals for a source.")
    complete.add_argument("--db", dest="review_db", type=Path, required=True)
    complete.add_argument("--source", required=True)
    complete.add_argument("--reviewer", required=True)
    crop = commands.add_parser("reference-add", help="Save a crop from an approved source video.")
    crop.add_argument("--db", dest="review_db", type=Path, required=True)
    crop.add_argument("--candidate", required=True)
    crop.add_argument("--at", type=Fraction, required=True, help="Seconds from the first source frame.")
    crop.add_argument("--reviewer", required=True)
    crop.add_argument("--confirm-merge", action="store_true",
                      help="Confirm an exact duplicate crop has the same reviewed identity.")
    freeze = commands.add_parser("library-freeze", help="Freeze reviewed references for evaluation.")
    freeze.add_argument("--db", dest="review_db", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    freeze.add_argument("--exclude-source", action="append", default=[], help="Source ID held out of this snapshot.")
    labels = commands.add_parser("export-reviewed-labels", help="Make a raw YOLO corpus from signed-off sources.")
    labels.add_argument("--db", dest="review_db", type=Path, required=True)
    labels.add_argument("--bundle", type=Path, required=True)
    labels.add_argument("--source", action="append", required=True)
    labels.add_argument("--output", type=Path, required=True)
    candidate_score = commands.add_parser("evaluate-candidates", help="Score original proposals against signed-off boxes.")
    candidate_score.add_argument("--db", dest="review_db", type=Path, required=True)
    candidate_score.add_argument("--source", action="append", required=True)
    candidate_score.add_argument("--report", type=Path, required=True)
    candidate_score.add_argument("--iou", type=float, default=0.5)
    heldout = commands.add_parser("evaluate-heldout-candidates",
                                  help="Run a fitted detector and frozen references on reviewed test sources.")
    heldout.add_argument("--run", type=Path, required=True)
    heldout.add_argument("--library", type=Path, required=True)
    heldout.add_argument("--db", dest="review_db", type=Path, required=True)
    heldout.add_argument("--report", type=Path, required=True)
    heldout.add_argument("--device", default="cpu")
    promote = commands.add_parser("release-promote", help="Approve a measured held-out run for export.")
    for name in ("run", "library", "candidate-report", "mask-report", "sample-review",
                 "rules", "profiles", "releases"):
        promote.add_argument(f"--{name}", type=Path, required=True)
    promote.add_argument("--reviewer", required=True)


def run_training_command(args: argparse.Namespace) -> tuple[dict[str, object], int]:
    """Execute the selected workflow stage and return a JSON report."""
    if args.command == "catalog-import-kaggle":
        from video_logo_masker.identity.catalog import import_kaggle_artwork

        return import_kaggle_artwork(args.archive, args.catalog), 0
    if args.command == "release-promote":
        from video_logo_masker.training.release import promote_release

        return promote_release(args.run, args.library, args.candidate_report, args.mask_report,
                               args.sample_review, args.rules, args.profiles, args.releases,
                               args.reviewer), 0
    if args.command == "evaluate-heldout-candidates":
        from video_logo_masker.training.candidate_quality import evaluate_heldout_inference

        return evaluate_heldout_inference(args.run, args.library, args.review_db,
                                          args.report, device=args.device), 0
    if args.command in {"review-import", "review-list", "review-add", "review-decide",
                        "review-complete", "reference-add", "library-freeze", "export-reviewed-labels",
                        "review-board", "review-apply", "review-relocate-source",
                        "evaluate-candidates"}:
        from video_logo_masker.core.exceptions import ConfigurationError
        from video_logo_masker.core.models import BoundingBox
        from video_logo_masker.training.review_library import ReviewLibrary

        with ReviewLibrary(args.review_db) as library:
            if args.command == "review-import":
                return library.import_report(args.report), 0
            if args.command == "review-list":
                return library.list_candidates(args.source), 0
            if args.command == "review-board":
                from video_logo_masker.training.review_board import write_review_board

                return write_review_board(library, args.source, args.output), 0
            if args.command == "review-apply":
                from video_logo_masker.training.review_board import apply_review_file

                return apply_review_file(library, args.file), 0
            if args.command == "review-relocate-source":
                return library.relocate_source(args.source, args.path, args.reviewer), 0
            if args.command == "evaluate-candidates":
                from video_logo_masker.training.candidate_quality import (
                    evaluate_candidates, write_candidate_report,
                )

                report = evaluate_candidates(library, tuple(args.source), iou_threshold=args.iou)
                write_candidate_report(args.report, report)
                return {"report": str(args.report), **report}, 0
            if args.command == "review-add":
                try:
                    box = BoundingBox(*args.box)
                except ValueError as exc:
                    raise ConfigurationError(f"Invalid review box: {exc}") from exc
                return library.add_manual(args.source, box, args.reviewer, args.reason), 0
            if args.command == "review-complete":
                return library.complete_source(args.source, args.reviewer), 0
            if args.command == "export-reviewed-labels":
                from video_logo_masker.training.review_labels import export_reviewed_labels

                return export_reviewed_labels(args.bundle, library, args.output,
                                              sources=tuple(args.source)), 0
            if args.command == "review-decide":
                try:
                    box = BoundingBox(*args.box) if args.box else None
                    visible = tuple((Fraction(a), Fraction(b)) for a, b in args.visible or ())
                except (ValueError, ZeroDivisionError) as exc:
                    raise ConfigurationError(f"Invalid review box or visible interval: {exc}") from exc
                return library.decide(args.candidate, args.decision, args.reviewer,
                                      identity=args.identity, box=box, visible=visible), 0
            if args.command == "reference-add":
                return library.add_reference(args.candidate, args.at, args.reviewer,
                                             confirm_merge=args.confirm_merge), 0
            return library.freeze(args.output, exclude_sources=tuple(args.exclude_source)), 0
    if args.command == "dataset-check":
        dataset = inspect_dataset(args.dataset)
        report = dataset.report()
        if args.report is not None:
            write_json(args.report, report)
        return report, int(bool(dataset.errors))
    if args.command == "prepare-training-clips":
        from video_logo_masker.core.exceptions import ConfigurationError
        from video_logo_masker.training.clips import prepare_training_clips

        if args.input_dir is not None:
            if not args.input_dir.is_dir():
                raise ConfigurationError(f"Training input directory does not exist: {args.input_dir}")
            from video_logo_masker.video.formats import CONTAINERS

            sources = sorted(path for path in args.input_dir.iterdir() if path.suffix.lower() in CONTAINERS)
        else:
            sources = args.input
        return prepare_training_clips(
            sources, args.output, chunk_seconds=args.chunk_seconds,
            frame_every_seconds=args.frame_every_seconds,
        ), 0
    if args.command == "dataset-split":
        return split_dataset(
            args.source, args.output, seed=args.seed, val_fraction=args.val_fraction,
            test_fraction=args.test_fraction, holdout_logos=tuple(args.holdout_logo),
        ), 0
    if args.command == "evaluate-masks":
        from video_logo_masker.training.mask_quality import evaluate_masks

        report = evaluate_masks(
            args.source, args.video, args.annotations, target=args.target, white_threshold=args.white_threshold,
            tolerance=Fraction(args.timing_tolerance_ms, 1000),
        )
        write_json(args.report, report)
        return {"report": str(args.report), **{key: value for key, value in report.items() if key != "frames"}}, 0

    if args.command == "train":
        import yaml

        from video_logo_masker.training.yolo import train_model
        try:
            document = yaml.safe_load(args.training_config.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            from video_logo_masker.core.exceptions import ConfigurationError

            raise ConfigurationError(f"Cannot read training config: {exc}") from exc
        if isinstance(document, dict) and "version" not in document:
            if args.resume or args.new_iteration or args.review_file or args.sample_review or args.reviewer or args.confirm_reference_merge:
                from video_logo_masker.core.exceptions import ConfigurationError

                raise ConfigurationError("Review options require a versioned workflow config")
            with redirect_stdout(sys.stderr):
                return train_model(load_training(args.training_config), dry_run=args.dry_run), 0
        from video_logo_masker.training.workbench import run_workbench

        report = run_workbench(args.training_config, resume=args.resume,
                               new_iteration=args.new_iteration, review_file=args.review_file,
                               sample_review=args.sample_review, reviewer=args.reviewer,
                               confirmed_merges=tuple(args.confirm_reference_merge),
                               dry_run=args.dry_run)
        return report, int(report.get("status") == "QUALITY_FAILED")

    from video_logo_masker.training.yolo import evaluate_models, export_checkpoint, train_model

    with redirect_stdout(sys.stderr):
        if args.command == "train-model":
            return train_model(load_training(args.training_config), dry_run=args.dry_run), 0
        if args.command == "evaluate":
            return evaluate_models(
                args.model, args.dataset, args.output, split=args.split, device=args.device, imgsz=args.imgsz,
            ), 0
        return export_checkpoint(args.checkpoint, args.output), 0
