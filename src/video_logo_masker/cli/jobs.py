"""Compose batch jobs from command-line options and stored processing snapshots."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from video_logo_masker.config.settings import DetectionSettings, MaskingSettings, Settings, TrackingSettings
from video_logo_masker.core.enums import JobStatus
from video_logo_masker.core.exceptions import DuplicateJobError, JobError, LogoMaskerError
from video_logo_masker.core.models import ProcessingJob
from video_logo_masker.detection.yolo import YoloLogoDetector, checkpoint_sha256
from video_logo_masker.pipeline.batch import SQLiteBatchProcessor
from video_logo_masker.pipeline.mock_video import MockVideoProcessor
from video_logo_masker.pipeline.yolo_video import YoloVideoProcessor
from video_logo_masker.storage.sqlite_jobs import SQLiteJobRepository

COMMANDS = {"batch", "batch-run", "status", "cancel", "retry"}


class _WorkerProcessors:
    def __init__(self) -> None:
        self.detector: YoloLogoDetector | None = None

    def __call__(self, job: ProcessingJob) -> MockVideoProcessor | YoloVideoProcessor:
        if job.configuration_json is None:
            raise JobError(f"Job {job.id} has no processing configuration")
        saved = json.loads(job.configuration_json)
        masking = MaskingSettings(**saved["masking"])
        tracking_settings = TrackingSettings(**saved["tracking_settings"])
        if "detection" not in saved:
            return MockVideoProcessor(
                Path(saved["annotations"]), masking, saved["tracking"], tracking_settings,
                saved["validation_tolerance_ms"],
            )
        raw = saved["detection"]
        options = DetectionSettings(**{**raw, "checkpoint": Path(raw["checkpoint"])})
        digest = saved["checkpoint_sha256"]
        if (
            self.detector is None
            or self.detector.settings != options
            or self.detector.expected_sha256 != digest
        ):
            self.close()
            self.detector = YoloLogoDetector(options, digest)
        return YoloVideoProcessor(
            self.detector, masking, saved["tracking"], tracking_settings,
            saved["validation_tolerance_ms"],
        )

    def close(self) -> None:
        if self.detector is not None:
            self.detector.close()
            self.detector = None


def _report(job: ProcessingJob) -> dict[str, object]:
    result = asdict(job)
    result["configuration"] = json.loads(job.configuration_json) if job.configuration_json else None
    del result["configuration_json"]
    completed, total = job.progress.frames_processed, job.progress.total_frames
    percent = 100.0 if job.status is JobStatus.COMPLETED else (
        round(min(100.0, 100.0 * completed / total), 2) if total else None
    )
    result["progress"]["percent"] = percent
    return result


def _scan(
    args: argparse.Namespace, settings: Settings, manager: SQLiteBatchProcessor,
) -> tuple[list[ProcessingJob], list[dict[str, str]], list[dict[str, str]]]:
    if settings.segmentation.enabled:
        raise JobError("Experimental SAM2 recovery is available for process and benchmark only")
    inputs = args.input_dir or settings.video.input_dir
    output = args.output_dir or settings.video.output_dir
    annotations = args.annotations_dir or inputs
    if not inputs.is_dir():
        raise JobError(f"Input directory does not exist: {inputs}")
    yolo = settings.detection.backend == "yolo"
    tracking = args.tracking if args.tracking is not None else yolo
    if yolo and args.annotations_dir is not None:
        raise JobError("--annotations-dir is only used by the mock detector")
    if yolo:
        digest = checkpoint_sha256(settings.detection.checkpoint)
        yolo_options = {
            "detection": asdict(settings.detection), "checkpoint_sha256": digest,
            "masking": asdict(settings.masking), "tracking": tracking,
            "tracking_settings": asdict(settings.tracking),
            "validation_tolerance_ms": settings.video.validation_tolerance_ms,
        }
    submitted: list[ProcessingJob] = []
    skipped: list[dict[str, str]] = []
    rejected: list[dict[str, str]] = []
    known_outputs = {job.output_path for job in manager.repository.list_jobs()}
    from video_logo_masker.video.formats import CONTAINERS

    for source in sorted(inputs.iterdir()):
        if source.suffix.lower() not in CONTAINERS:
            continue
        try:
            if not source.is_file():
                continue
            if source.resolve() in known_outputs:
                raise DuplicateJobError("File is a batch output")
            if yolo:
                options, model_version = yolo_options, f"yolo:{digest}"
            else:
                options = asdict(MockVideoProcessor.from_settings(
                    settings, annotations / f"{source.stem}.json", tracking=tracking,
                ))
                model_version = "mock"
            submitted.append(manager.submit(
                source, output / f"{source.stem}_masked{source.suffix.lower()}",
                configuration_json=json.dumps(options, default=str),
                model_version=model_version,
            ))
        except DuplicateJobError as exc:
            skipped.append({"input": str(source), "reason": str(exc)})
        except (LogoMaskerError, OSError) as exc:
            rejected.append({"input": str(source), "reason": str(exc)})
    return submitted, skipped, rejected


def run_job_command(args: argparse.Namespace, settings: Settings) -> tuple[dict[str, object], int]:
    """Run a queue command and return its JSON report and exit status."""
    repository = SQLiteJobRepository(args.db or settings.batch.database)
    processors = _WorkerProcessors()
    manager = SQLiteBatchProcessor(repository, processors, retry_attempts=settings.batch.retry_attempts)
    if args.command == "status":
        if args.job_id is None:
            return {"jobs": [_report(job) for job in repository.list_jobs()]}, 0
        attempts = repository.history(args.job_id)
        if not attempts:
            raise JobError(f"Unknown job {args.job_id}")
        return {"job": _report(attempts[-1]), "attempts": [_report(job) for job in attempts]}, 0
    if args.command == "cancel":
        return {"job": _report(repository.cancel(args.job_id))}, 0
    if args.command == "retry":
        return {"job": _report(manager.retry(args.job_id))}, 0
    if args.command == "batch":
        submitted, skipped, rejected = _scan(args, settings, manager)
        try:
            outcomes = submitted if args.enqueue_only else manager.run()
        finally:
            processors.close()
        report = {
            "enqueued": [job.id for job in submitted], "skipped": skipped,
            "rejected": rejected, "jobs": [_report(job) for job in outcomes],
        }
        return report, int(bool(rejected) or any(job.status is JobStatus.FAILED for job in outcomes))
    try:
        outcomes = manager.run()
    finally:
        processors.close()
    return {"jobs": [_report(job) for job in outcomes]}, int(
        any(job.status is JobStatus.FAILED for job in outcomes)
    )
