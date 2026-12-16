"""Run a sequential SQLite-backed video queue with recoverable publication."""

import logging
import shutil
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic
from uuid import uuid4

from video_logo_masker.core.enums import JobStatus
from video_logo_masker.core.exceptions import JobCancelled, JobError, LogoMaskerError
from video_logo_masker.core.interfaces import VideoProcessor
from video_logo_masker.core.models import ProcessingError, ProcessingJob, ProcessingProgress
from video_logo_masker.storage.sqlite_jobs import SQLiteJobRepository
from video_logo_masker.storage.worker_lock import batch_worker
from video_logo_masker.video.formats import CONTAINERS
from video_logo_masker.video.output import require_new_video, shares_regular_file

_TERMINAL = {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}
_LOG = logging.getLogger("video_logo_masker.batch")


def _candidate(job: ProcessingJob) -> str:
    return f"validated{job.output_path.suffix.lower()}"


def _log_context(job: ProcessingJob) -> dict[str, str]:
    return {"job_id": job.id, "video": job.input_path.name, "stage": job.status.value}


class _AttemptContext:
    def __init__(self, repository: SQLiteJobRepository, job: ProcessingJob) -> None:
        self.repository = repository
        self.job = job
        self._next_progress = 0.0
        self._next_poll = 0.0
        self._cancelled = False

    def is_cancelled(self) -> bool:
        now = monotonic()
        if now >= self._next_poll and not self._cancelled:
            stored = self.repository.get(self.job.id)
            if stored is None or stored.attempt != self.job.attempt:
                raise JobError(f"Lost the current attempt for job {self.job.id}")
            self._cancelled = stored.cancel_requested
            self._next_poll = now + 0.2
        return self._cancelled

    def report_progress(self, progress: ProcessingProgress) -> None:
        self.job = replace(self.job, progress=progress)
        now = monotonic()
        if now >= self._next_progress:
            self.repository.update(self.job)
            self._next_progress = now + 0.5

    def set_stage(self, status: JobStatus) -> None:
        snapshot = replace(self.job, status=status)
        self.repository.update(snapshot)
        self.job = snapshot
        _LOG.info("Job stage changed", extra=_log_context(snapshot))


class SQLiteBatchProcessor:
    """Process one claimed job at a time using an injected video processor factory."""

    def __init__(
        self, repository: SQLiteJobRepository, processor: Callable[[ProcessingJob], VideoProcessor],
        *, retry_attempts: int = 0,
    ) -> None:
        self.repository = repository
        self._processor = processor
        self._retry_attempts = retry_attempts

    def submit(
        self, input_path: Path, output_path: Path, *, configuration_json: str | None = None,
        model_version: str | None = None,
    ) -> ProcessingJob:
        """Queue one local supported video and reserve its source and destination."""
        source = input_path.resolve(strict=True)
        if input_path.suffix.lower() not in CONTAINERS or not source.is_file() or (
            input_path.suffix.lower() != output_path.suffix.lower()
        ):
            raise JobError(f"Expected a supported video and matching output extension: {input_path}")
        # Resolve parent aliases without following an existing output symlink.
        target = output_path.parent.resolve() / output_path.name
        job = ProcessingJob(
            uuid4().hex, source, target, datetime.now(UTC), attempt=1,
            configuration_json=configuration_json, model_version=model_version,
        )
        self.repository.add(job)
        _LOG.info("Job queued", extra=_log_context(job))
        return job

    def get_status(self, job_id: str) -> ProcessingJob:
        """Read the latest job status."""
        job = self.repository.get(job_id)
        if job is None:
            raise JobError(f"Unknown job {job_id}")
        return job

    def cancel(self, job_id: str) -> None:
        """Cancel a pending job or signal a running worker."""
        self.repository.cancel(job_id)

    def retry(self, job_id: str) -> ProcessingJob:
        """Queue another attempt using the original processing options."""
        return self.repository.retry(job_id)

    def _finish_error(self, job: ProcessingJob, error: Exception) -> ProcessingJob:
        cancelled = isinstance(error, JobCancelled) or self.get_status(job.id).cancel_requested
        failed = replace(
            job, status=JobStatus.CANCELLED if cancelled else JobStatus.FAILED,
            completed_at=datetime.now(UTC),
            error=ProcessingError(job.status.value, type(error).__name__, str(error)),
            cancel_requested=False,
        )
        self.repository.update(failed)
        _LOG.log(
            logging.INFO if cancelled else logging.ERROR, "%s", error,
            extra=_log_context(failed), exc_info=not isinstance(error, (LogoMaskerError, OSError)),
        )
        return self.get_status(job.id)

    def _cleanup(self, job: ProcessingJob, work: Path) -> None:
        try:
            if work.parent != job.output_path.parent or not work.name.startswith(f".logo-job-{job.id}-"):
                raise JobError(f"Invalid staging directory for {job.id}: {work}")
            try:
                shutil.rmtree(work)
            except FileNotFoundError:
                pass
            self.repository.clear_work_dir(job)
        except (OSError, JobError) as exc:
            _LOG.warning("Job staging cleanup deferred: %s", exc, extra=_log_context(job))

    def _recover(self) -> list[ProcessingJob]:
        recovered = []
        for job, work in self.repository.outstanding():
            if job.status not in _TERMINAL:
                candidate = work / _candidate(job) if work is not None else None
                if (
                    candidate is not None and job.status is JobStatus.VALIDATING_OUTPUT
                    and job.metrics is not None and shares_regular_file(candidate, job.output_path)
                ):
                    job = self.repository.complete(job, candidate, recovered=True)
                    _LOG.info("Reconciled published output", extra=_log_context(job))
                else:
                    job = self._finish_error(job, JobError("Batch worker was interrupted"))
                recovered.append(job)
            if work is not None:
                self._cleanup(job, work)
        return recovered

    def _run_one(self, job: ProcessingJob) -> ProcessingJob:
        work = None
        registered = False
        terminal = None
        context = _AttemptContext(self.repository, job)
        _LOG.info("Job claimed", extra=_log_context(job))
        try:
            require_new_video(job.output_path)
            self.repository.refresh_source(job)
            job.output_path.parent.mkdir(parents=True, exist_ok=True)
            work = Path(mkdtemp(prefix=f".logo-job-{job.id}-", dir=job.output_path.parent))
            self.repository.set_work_dir(job, work)
            registered = True
            candidate = work / _candidate(job)
            metrics = self._processor(job).process(job.input_path, candidate, context)
            final_progress = ProcessingProgress(
                metrics.frames_processed, context.job.progress.total_frames or metrics.frames_processed,
            )
            context.job = replace(context.job, metrics=metrics, progress=final_progress)
            self.repository.update(context.job)
            terminal = self.repository.complete(context.job, candidate)
            _LOG.info("Job completed", extra=_log_context(terminal))
        except Exception as exc:
            # Keep the inode proof if publication succeeded but its DB commit failed.
            if registered and work is not None and shares_regular_file(work / _candidate(job), job.output_path):
                raise
            terminal = self._finish_error(context.job, exc)
        finally:
            if work is not None and (terminal is not None or not registered):
                self._cleanup(job, work)
        assert terminal is not None
        return terminal

    def run(self) -> list[ProcessingJob]:
        """Reconcile interrupted attempts, then drain the queue with failure isolation."""
        results: dict[str, ProcessingJob] = {}
        with batch_worker(self.repository.path):
            for job in self._recover():
                results[job.id] = job
                self._maybe_retry(job)
            while (job := self.repository.claim_next()) is not None:
                result = self._run_one(job)
                results[job.id] = result
                self._maybe_retry(result)
        return list(results.values())

    def _maybe_retry(self, job: ProcessingJob) -> None:
        if job.status is JobStatus.FAILED and job.attempt <= self._retry_attempts:
            try:
                self.repository.retry(job.id, expected_attempt=job.attempt)
            except (LogoMaskerError, OSError) as exc:
                _LOG.warning("Retry was not queued: %s", exc, extra=_log_context(job))
