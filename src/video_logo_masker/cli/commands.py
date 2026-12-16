"""CLI entry point for configuration, diagnostics, and video processing."""

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path

from video_logo_masker.config.loader import load_settings
from video_logo_masker.config.settings import Profile, Settings
from video_logo_masker.core.enums import ScreenCorner
from video_logo_masker.core.exceptions import (
    ConfigurationError,
    LogoMaskerError,
    VideoError,
)
from video_logo_masker.monitoring.diagnostics import collect_diagnostics
from video_logo_masker.monitoring.logger import application_logging

from .jobs import COMMANDS as JOB_COMMANDS
from .jobs import run_job_command
from .training import COMMANDS as TRAINING_COMMANDS
from .training import add_commands, run_training_command


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="video-logo-masker", description="Batch video logo masking."
    )
    parser.add_argument("--profile", choices=list(Profile), help="Choose a configuration profile.")
    parser.add_argument("--config", type=Path, help="Overlay settings from a local YAML file.")
    parser.add_argument("--db", type=Path, help="Override the batch SQLite database path.")
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="Publish validated videos using an approved release.")
    selection = export.add_mutually_exclusive_group(required=True)
    selection.add_argument("--input", type=Path)
    selection.add_argument("--manifest", type=Path)
    selection.add_argument("--input-dir", type=Path)
    limit = export.add_mutually_exclusive_group()
    limit.add_argument("--first", type=int, help="First N supported files in filename order.")
    limit.add_argument("--all", action="store_true", help="All supported files in a directory.")
    export.add_argument("--output-dir", type=Path, required=True)
    export.add_argument("--releases", type=Path, default=Path("runs/releases"))
    export.add_argument("--release", help="Approved release ID; default latest.")
    export.add_argument("--mask-type", choices=("solid", "blur", "pixelize"), default="solid")
    export.add_argument("--color", default="white")
    export.add_argument("--area-profile", default="default")
    export.add_argument("--device", default="auto")
    doctor = commands.add_parser("doctor", help="Inspect environment and optional capabilities.")
    doctor.add_argument("--json", action="store_true", help="Print a machine-readable report.")
    info = commands.add_parser("video-info", help="Read MP4 metadata as JSON.")
    info.add_argument("--input", type=Path, required=True)
    roundtrip = commands.add_parser("video-round-trip", help="Encode and validate a passthrough MP4.")
    roundtrip.add_argument("--input", type=Path, required=True)
    roundtrip.add_argument("--output", type=Path, required=True)
    analyze = commands.add_parser("analyze-overlays", help="List reviewable branding candidates without masking.")
    analyze.add_argument("--input", type=Path, required=True)
    analyze.add_argument("--report", type=Path, required=True)
    analyze.add_argument("--samples", type=int, default=32)
    analyze.add_argument("--reference-library", type=Path,
                         help="Frozen reviewed source-crop library.")
    analyze.add_argument("--identity-catalog", type=Path,
                         help="Optional clean-logo catalog for tentative identity suggestions.")
    for name, help_text in (
        ("process", "Mask logos in a video."),
        ("benchmark", "Measure a full YOLO masking run and validate its video output."),
    ):
        process = commands.add_parser(name, help=help_text)
        process.add_argument("--input", type=Path, required=True)
        process.add_argument("--output", type=Path, required=True)
        if name == "process":
            process.add_argument("--detections", type=Path, help="Timestamped mock detections JSON.")
        process.add_argument("--debug-dir", type=Path, help="New directory for sampled detection PNGs.")
        process.add_argument("--debug-every", type=int, default=10, help="Sample every N frames.")
        process.add_argument(
            "--tracking", action=argparse.BooleanOptionalAction,
            help="Track between detector calls (enabled by default for YOLO).",
        )
    target = commands.add_parser("process-target", help="Discover and mask one persistent screen logo.")
    target.add_argument("--input", type=Path, required=True)
    target.add_argument("--output", type=Path, required=True)
    target.add_argument("--color", default="white", help="Solid fill: name or #RRGGBB (default white).")
    target.add_argument("--mask-type", choices=("solid", "blur", "pixelize"), default="solid")
    selection = target.add_mutually_exclusive_group()
    selection.add_argument("--reference", type=Path, help="Tightly cropped reference image, optionally with alpha.")
    selection.add_argument("--box", type=int, nargs=4, metavar=("X1", "Y1", "X2", "Y2"))
    target.add_argument("--visible", nargs=2, action="append", metavar=("START", "END"),
                        help="Manual box visibility interval in seconds from the first frame. Repeat as needed.")
    target.add_argument("--scale-range", type=float, nargs=2, default=(0.5, 2), metavar=("MIN", "MAX"))
    target.add_argument("--scale-steps", type=int, default=9)
    target.add_argument("--confidence", type=float, default=0.82)
    target.add_argument("--ambiguity-margin", type=float, default=0.04)
    target.add_argument("--samples", type=int, default=8, help="Uniform timeline samples per discovery pass.")
    target.add_argument("--discovery-samples", type=int, default=32,
                        help="Timeline samples used to find a logo when no reference or box is supplied.")
    target.add_argument("--search-region", type=ScreenCorner, choices=list(ScreenCorner),
                        help="Use a corner hint when discovering a faint watermark from the input.")
    target.add_argument("--global-every", type=int, default=5, help="Full-frame search interval while absent.")
    target.add_argument("--bridge-gap-ms", type=int, default=0,
                        help="Keep the mask through brief misses bracketed by overlapping detections.")
    target.add_argument("--features", action=argparse.BooleanOptionalAction, default=True,
                        help="Try SIFT geometric matching when template verification fails (default enabled).")
    batch = commands.add_parser("batch", help="Queue a directory of MP4 files and run pending jobs.")
    batch.add_argument("--input-dir", type=Path, help="Directory of input MP4s.")
    batch.add_argument("--output-dir", type=Path, help="Destination for validated outputs.")
    batch.add_argument("--annotations-dir", type=Path, help="Directory of matching JSON manifests.")
    batch.add_argument(
        "--tracking", action=argparse.BooleanOptionalAction,
        help="Track between detector calls (enabled by default for YOLO).",
    )
    batch.add_argument("--enqueue-only", action="store_true", help="Save jobs without starting the worker.")
    commands.add_parser("batch-run", help="Run the pending SQLite job queue.")
    status = commands.add_parser("status", help="List jobs or show one job's attempt history.")
    status.add_argument("--job-id")
    for name, description in (("cancel", "Cancel a job."), ("retry", "Queue a fresh job attempt.")):
        command = commands.add_parser(name, help=description)
        command.add_argument("--job-id", required=True)
    fixture = commands.add_parser("generate-synthetic", help="Generate an annotated synthetic MP4.")
    fixture.add_argument("--output", type=Path, required=True)
    fixture.add_argument("--width", type=int, default=128)
    fixture.add_argument("--height", type=int, default=96)
    fixture.add_argument("--vfr", action="store_true")
    fixture.add_argument("--audio", action="store_true")
    fixture.add_argument("--audio-delay-ms", type=int, default=0)
    add_commands(commands)
    return parser


def _print_report(report: dict[str, object]) -> None:
    for key, value in report.items():
        if isinstance(value, dict):
            print(f"{key.replace('_', ' ').capitalize()}:")
            for item, details in value.items():
                display = json.dumps(details) if isinstance(details, (dict, list)) else details
                print(f"  {item}: {display if display is not None else 'not installed'}")
        else:
            print(f"{key.capitalize()}: {value}")


def _run_media_command(args: argparse.Namespace, settings: Settings) -> dict[str, object]:
    try:
        if args.command == "video-info":
            from video_logo_masker.video.metadata import probe_video

            return asdict(probe_video(args.input))
        if args.command == "video-round-trip":
            from video_logo_masker.video.roundtrip import round_trip

            round_trip(
                args.input, args.output, tolerance=Fraction(settings.video.validation_tolerance_ms, 1000)
            )
            return {"output": args.output, "validated": True}
        if args.command == "analyze-overlays":
            from video_logo_masker.detection.overlay_candidates import analyze_overlays
            from video_logo_masker.training.artifacts import write_json

            detector = None
            if settings.detection.backend == "yolo":
                from video_logo_masker.detection.yolo import YoloLogoDetector

                detector = YoloLogoDetector(settings.detection)
                detector.load()
            try:
                report = analyze_overlays(args.input, sample_count=args.samples, detector=detector,
                                          reference_library=args.reference_library,
                                          identity_catalog=args.identity_catalog)
                write_json(args.report, report)
            finally:
                if detector is not None:
                    detector.close()
            return {"report": args.report, **report}
        if args.command in {"process", "benchmark"}:
            return _run_process(args, settings)
        if args.command == "process-target":
            return _run_target(args, settings)

        from video_logo_masker.video.synthetic import generate_synthetic

        annotations = generate_synthetic(
            args.output, width=args.width, height=args.height, vfr=args.vfr,
            audio=args.audio, audio_delay_ms=args.audio_delay_ms,
        )
        return {"output": args.output, "frames": [asdict(annotation) for annotation in annotations]}
    except ModuleNotFoundError as exc:
        if exc.name not in {"av", "numpy", "cv2"}:
            raise
        if exc.name == "cv2":
            raise VideoError(
                "This command requires OpenCV. Run uv sync --locked --extra media --extra tracking."
            ) from exc
        package = "PyAV" if exc.name == "av" else "NumPy"
        raise VideoError(
            f"This command requires {package}. Run uv sync --locked --extra media."
        ) from exc


def _run_target(args: argparse.Namespace, settings: Settings) -> dict[str, object]:
    from video_logo_masker.core.models import BoundingBox
    from video_logo_masker.masking.rectangle import RectangleMasker
    from video_logo_masker.pipeline.target_video import (
        ReferenceSearch,
        process_manual,
        process_reference,
    )

    try:
        masker = RectangleMasker(
            settings.masking.padding_pixels, settings.masking.padding_percent,
            color=args.color, mask_type=args.mask_type,
        )
    except ValueError as exc:
        raise ConfigurationError(str(exc)) from exc
    tolerance = Fraction(settings.video.validation_tolerance_ms, 1000)
    if args.search_region is not None and (args.reference is not None or args.box is not None):
        raise ConfigurationError("--search-region applies to automatic discovery without --reference or --box")
    if args.box is None:
        if args.visible:
            raise ConfigurationError("--visible requires --box")
        search = ReferenceSearch(
            *args.scale_range, scale_steps=args.scale_steps, confidence=args.confidence,
            ambiguity_margin=args.ambiguity_margin, samples=args.samples, global_every=args.global_every,
            features=args.features, bridge_gap_ms=args.bridge_gap_ms,
        )
        metrics = process_reference(
            args.input, args.output, reference=args.reference, search=search, masker=masker,
            tolerance=tolerance, scene_threshold=settings.tracking.scene_threshold,
            discovery_samples=args.discovery_samples,
            search_region=args.search_region,
        )
        mode = "automatic" if args.reference is None else "reference"
    else:
        if args.bridge_gap_ms:
            raise ConfigurationError("--bridge-gap-ms applies to automatic or reference-guided detection")
        try:
            box = BoundingBox(*args.box)
            intervals = tuple((Fraction(start), Fraction(end)) for start, end in args.visible or ())
        except (ValueError, ZeroDivisionError) as exc:
            raise ConfigurationError(f"Invalid manual box or visibility interval: {exc}") from exc
        if any(not 0 <= start < end for start, end in intervals):
            raise ConfigurationError("Visibility intervals require 0 <= START < END")
        metrics = process_manual(args.input, args.output, box=box, intervals=intervals, masker=masker,
                                 tolerance=tolerance)
        mode = "manual"
    if mode == "automatic":
        discovery = metrics["discovery"]
        assert isinstance(discovery, dict)
        selection = {
            "description": "Unclassified persistent screen graphic",
            "box": discovery["seed_box"],
            "seed_time_seconds": discovery["seed_pts_seconds"],
            "reason": discovery["selection_reason"],
            "supporting_frames": discovery["supporting_frames"],
            "frames_sampled": discovery["frames_sampled"],
        }
    elif mode == "reference":
        selection = {
            "description": "Graphic matching the supplied reference image",
            "reference": str(args.reference),
            "reason": "The supplied image was searched for and verified on the video timeline.",
        }
    else:
        selection = {
            "description": "User-supplied rectangle",
            "box": {"x1": args.box[0], "y1": args.box[1], "x2": args.box[2], "y2": args.box[3]},
            "reason": "The supplied box was masked during the requested visibility intervals.",
        }
    return {"output": args.output, "mode": mode, "selection": selection, "validated": True, **metrics}


def _run_process(args: argparse.Namespace, settings: Settings) -> dict[str, object]:
    from video_logo_masker.pipeline.mock_video import MockVideoProcessor

    tracking = args.tracking if args.tracking is not None else settings.detection.backend == "yolo"
    if settings.segmentation.enabled and (settings.detection.backend != "yolo" or not tracking):
        raise ConfigurationError("Experimental SAM2 recovery requires YOLO with tracking enabled")
    if settings.detection.backend == "yolo":
        from video_logo_masker.pipeline.yolo_video import YoloVideoProcessor

        if getattr(args, "detections", None) is not None:
            raise ConfigurationError("--detections is only used by the mock detector")
        processor = YoloVideoProcessor.from_settings(
            settings, tracking=tracking, debug_dir=args.debug_dir, debug_every=args.debug_every,
        )
        try:
            from video_logo_masker.detection.yolo import checkpoint_sha256

            segment_sha = (
                checkpoint_sha256(settings.segmentation.checkpoint) if settings.segmentation.enabled else None
            )
            metrics = processor.process(args.input, args.output)
            report = {
                "output": args.output, "detector": "yolo", "validated": True,
                "device": processor.detector.device, "half": settings.detection.half,
                "checkpoint": settings.detection.checkpoint,
                "checkpoint_sha256": processor.detector.sha256,
                "tracking": tracking,
                "segmentation": settings.segmentation.enabled,
                "segmentation_checkpoint_sha256": segment_sha,
                "speed_vs_realtime": metrics.media_seconds / metrics.elapsed_seconds
                if metrics.media_seconds is not None else None,
                **asdict(metrics),
            }
            if args.command == "benchmark":
                import hashlib

                with args.input.open("rb") as source:
                    report["input_sha256"] = hashlib.file_digest(source, "sha256").hexdigest()
                report["input"] = args.input
                report["settings"] = {
                    "detection": asdict(settings.detection), "segmentation": asdict(settings.segmentation),
                    "tracking": asdict(settings.tracking), "masking": asdict(settings.masking),
                    "validation_tolerance_ms": settings.video.validation_tolerance_ms,
                }
                report["environment"] = collect_diagnostics(settings)
            return report
        finally:
            processor.detector.close()
    if args.command == "benchmark":
        raise ConfigurationError("benchmark requires detection.backend: yolo")
    if args.detections is None:
        raise ConfigurationError("The mock detector requires --detections with timestamped fixture annotations.")

    processor = MockVideoProcessor.from_settings(
        settings, args.detections, tracking=tracking,
        debug_dir=args.debug_dir, debug_every=args.debug_every,
    )
    metrics = processor.process(args.input, args.output)
    report: dict[str, object] = {
        "output": args.output,
        "detector": "mock",
        "frames_processed": metrics.frames_processed,
        "detections": metrics.detections,
        "validated": True,
    }
    if tracking:
        report["tracking"] = {
            "detector_calls": metrics.detector_calls,
            "redetections": metrics.redetections,
            "emergency_redetections": metrics.emergency_redetections,
            "lost_tracks": metrics.lost_tracks,
        }
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI input and return a process exit code."""
    args = _parser().parse_args(argv)
    try:
        settings = load_settings(profile=args.profile, config_path=args.config)
        with application_logging(settings.application.log_level, settings.application.log_file) as logger:
            exit_code = 0
            if args.command == "doctor":
                report, message = collect_diagnostics(settings), "Environment diagnostics completed"
            elif args.command == "export":
                from video_logo_masker.pipeline.export_video import export_videos

                if args.first is not None and (args.input_dir is None or args.first < 1):
                    raise ConfigurationError("--first requires --input-dir and a positive count")
                if args.all and args.input_dir is None:
                    raise ConfigurationError("--all requires --input-dir")
                if args.input_dir is not None and args.first is None and not args.all:
                    raise ConfigurationError("Choose --first N or --all with --input-dir")
                report, exit_code = export_videos(args, database=args.db or settings.batch.database)
                message = "Release export finished"
            elif args.command in JOB_COMMANDS:
                report, exit_code = run_job_command(args, settings)
                message = "Batch command finished"
            elif args.command in TRAINING_COMMANDS:
                report, exit_code = run_training_command(args)
                message = "Training workflow command finished"
            else:
                report, message = _run_media_command(args, settings), "Media command completed"
            logger.info(message, extra={"stage": args.command})
    except (LogoMaskerError, OSError) as exc:
        print(f"video-logo-masker: {exc}", file=sys.stderr)
        return 1

    if args.command == "doctor" and not args.json:
        _print_report(report)
    else:
        print(json.dumps(report, indent=2, default=str))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
