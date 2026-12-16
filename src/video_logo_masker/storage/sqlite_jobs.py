"""Persist job identities and their independent attempt histories in SQLite."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path

from video_logo_masker.core.enums import JobStatus
from video_logo_masker.core.exceptions import DuplicateJobError, JobCancelled, JobError
from video_logo_masker.core.models import ProcessingError, ProcessingJob, ProcessingMetrics, ProcessingProgress
from video_logo_masker.video.output import publish_new, require_new_mp4, shares_regular_file

_ACTIVE = (
    JobStatus.VALIDATING, JobStatus.PROCESSING, JobStatus.ENCODING, JobStatus.VALIDATING_OUTPUT,
)
_NEXT = dict(zip(_ACTIVE, (*_ACTIVE[1:], JobStatus.COMPLETED), strict=True))
_QUERY = """
    SELECT j.*, a.* FROM jobs AS j
    JOIN attempts AS a ON a.job_id = j.id
"""
_CURRENT = _QUERY + " AND a.number = j.current_attempt"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    input_path TEXT NOT NULL UNIQUE,
    input_device INTEGER NOT NULL,
    input_inode INTEGER NOT NULL,
    output_path TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    model_version TEXT,
    configuration_json TEXT,
    current_attempt INTEGER NOT NULL,
    UNIQUE (input_device, input_inode)
);
CREATE TABLE IF NOT EXISTS attempts (
    job_id TEXT NOT NULL REFERENCES jobs(id),
    number INTEGER NOT NULL,
    status TEXT NOT NULL,
    started_at TEXT,
    completed_at TEXT,
    frames_processed INTEGER NOT NULL DEFAULT 0,
    total_frames INTEGER,
    metrics_json TEXT,
    error_json TEXT,
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    work_dir TEXT,
    PRIMARY KEY (job_id, number)
);
"""


def _job(row: sqlite3.Row) -> ProcessingJob:
    metrics = json.loads(row["metrics_json"]) if row["metrics_json"] else None
    error = json.loads(row["error_json"]) if row["error_json"] else None
    return ProcessingJob(
        id=row["id"], input_path=Path(row["input_path"]), output_path=Path(row["output_path"]),
        created_at=datetime.fromisoformat(row["created_at"]), status=JobStatus(row["status"]),
        attempt=row["number"],
        started_at=datetime.fromisoformat(row["started_at"]) if row["started_at"] else None,
        completed_at=datetime.fromisoformat(row["completed_at"]) if row["completed_at"] else None,
        progress=ProcessingProgress(row["frames_processed"], row["total_frames"]),
        metrics=ProcessingMetrics(**metrics) if metrics is not None else None,
        error=ProcessingError(**error) if error is not None else None,
        model_version=row["model_version"], configuration_json=row["configuration_json"],
        cancel_requested=bool(row["cancel_requested"]),
    )


class SQLiteJobRepository:
    """Store jobs and serialize claims, state changes, cancellation, and publication."""

    def __init__(self, path: Path) -> None:
        self.path = path.resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as db:
            db.executescript(_SCHEMA)

    @contextmanager
    def _connection(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        db = None
        try:
            db = sqlite3.connect(self.path, timeout=10)
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            with db:
                if write:
                    db.execute("BEGIN IMMEDIATE")
                yield db
        except sqlite3.Error as exc:
            raise JobError(f"SQLite job storage at {self.path}: {exc}") from exc
        finally:
            if db is not None:
                db.close()

    @staticmethod
    def _lookup(db: sqlite3.Connection, job_id: str) -> sqlite3.Row:
        row = db.execute(_CURRENT + " WHERE j.id = ?", (job_id,)).fetchone()
        if row is None:
            raise JobError(f"Unknown job {job_id}")
        return row

    @staticmethod
    def _write_snapshot(db: sqlite3.Connection, job: ProcessingJob) -> None:
        db.execute(
            """UPDATE attempts SET status = ?, completed_at = ?, frames_processed = ?,
                total_frames = ?, metrics_json = ?, error_json = ?, cancel_requested = ?
                WHERE job_id = ? AND number = ?""",
            (job.status, job.completed_at.isoformat() if job.completed_at else None,
             job.progress.frames_processed, job.progress.total_frames,
             json.dumps(asdict(job.metrics)) if job.metrics else None,
             json.dumps(asdict(job.error)) if job.error else None, job.cancel_requested,
             job.id, job.attempt),
        )

    def add(self, job: ProcessingJob) -> None:
        """Reserve a source identity and destination and create the first attempt."""
        identity = job.input_path.stat()
        with self._connection(write=True) as db:
            duplicate = db.execute(
                """SELECT id FROM jobs WHERE input_path = ? OR output_path = ?
                    OR (input_device = ? AND input_inode = ?)""",
                (str(job.input_path), str(job.output_path), identity.st_dev, identity.st_ino),
            ).fetchone()
            if duplicate is not None:
                raise DuplicateJobError(f"Input or output is already reserved by job {duplicate['id']}")
            require_new_mp4(job.output_path)
            db.execute(
                "INSERT INTO jobs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (job.id, str(job.input_path), identity.st_dev, identity.st_ino, str(job.output_path),
                 job.created_at.isoformat(), job.model_version, job.configuration_json, job.attempt),
            )
            db.execute(
                "INSERT INTO attempts (job_id, number, status) VALUES (?, ?, ?)",
                (job.id, job.attempt, JobStatus.PENDING),
            )

    def get(self, job_id: str) -> ProcessingJob | None:
        """Return the current attempt or None for an unknown ID."""
        with self._connection() as db:
            row = db.execute(_CURRENT + " WHERE j.id = ?", (job_id,)).fetchone()
            return _job(row) if row else None

    def list_jobs(self) -> list[ProcessingJob]:
        """Return the current attempt for each persisted job."""
        with self._connection() as db:
            return [_job(row) for row in db.execute(_CURRENT + " ORDER BY j.created_at, j.id")]

    def history(self, job_id: str) -> list[ProcessingJob]:
        """Return all attempts for one job, oldest first."""
        with self._connection() as db:
            return [_job(row) for row in db.execute(
                _QUERY + " WHERE j.id = ? ORDER BY a.number", (job_id,),
            )]

    def claim_next(self) -> ProcessingJob | None:
        """Atomically transition the oldest pending attempt to validation."""
        with self._connection(write=True) as db:
            row = db.execute(
                _CURRENT + " WHERE a.status = ? ORDER BY j.created_at, j.id LIMIT 1",
                (JobStatus.PENDING,),
            ).fetchone()
            if row is None:
                return None
            now = datetime.now(UTC)
            db.execute(
                "UPDATE attempts SET status = ?, started_at = ? WHERE job_id = ? AND number = ?",
                (JobStatus.VALIDATING, now.isoformat(), row["id"], row["number"]),
            )
            return replace(_job(row), status=JobStatus.VALIDATING, started_at=now)

    def update(self, job: ProcessingJob) -> None:
        """Persist progress or an allowed transition for the claimed attempt."""
        with self._connection(write=True) as db:
            stored = _job(self._lookup(db, job.id))
            if stored.attempt != job.attempt or stored.status not in _ACTIVE:
                raise JobError(f"Attempt {job.attempt} of job {job.id} is no longer active")
            if job.status not in (JobStatus.FAILED, JobStatus.CANCELLED):
                if stored.cancel_requested:
                    raise JobCancelled("Job cancellation requested")
                if job.status not in (stored.status, _NEXT[stored.status]) or job.status is JobStatus.COMPLETED:
                    raise JobError(f"Invalid job transition from {stored.status} to {job.status}")
            self._write_snapshot(db, job)

    def set_work_dir(self, job: ProcessingJob, work_dir: Path) -> None:
        """Record the owned staging directory before processing starts."""
        with self._connection(write=True) as db:
            row = self._lookup(db, job.id)
            if row["number"] != job.attempt or row["status"] != JobStatus.VALIDATING:
                raise JobError(f"Cannot reserve staging for job {job.id}")
            db.execute(
                "UPDATE attempts SET work_dir = ? WHERE job_id = ? AND number = ?",
                (str(work_dir), job.id, job.attempt),
            )

    def refresh_source(self, job: ProcessingJob) -> None:
        """Bind the attempt to the current file after a source has been replaced."""
        identity = job.input_path.stat()
        with self._connection(write=True) as db:
            duplicate = db.execute(
                "SELECT id FROM jobs WHERE input_device = ? AND input_inode = ? AND id != ?",
                (identity.st_dev, identity.st_ino, job.id),
            ).fetchone()
            if duplicate is not None:
                raise DuplicateJobError(f"Current source aliases the input for job {duplicate['id']}")
            db.execute(
                "UPDATE jobs SET input_device = ?, input_inode = ? WHERE id = ?",
                (identity.st_dev, identity.st_ino, job.id),
            )

    def outstanding(self) -> list[tuple[ProcessingJob, Path | None]]:
        """Return interrupted attempts and terminal attempts with unfinished cleanup."""
        with self._connection() as db:
            rows = db.execute(
                _QUERY + " WHERE a.work_dir IS NOT NULL OR a.status IN (?, ?, ?, ?)", _ACTIVE,
            )
            return [(_job(row), Path(row["work_dir"]) if row["work_dir"] else None) for row in rows]

    def clear_work_dir(self, job: ProcessingJob) -> None:
        """Clear a staging reference after its directory has been removed."""
        with self._connection(write=True) as db:
            db.execute(
                "UPDATE attempts SET work_dir = NULL WHERE job_id = ? AND number = ?",
                (job.id, job.attempt),
            )

    def complete(self, job: ProcessingJob, candidate: Path, *, recovered: bool = False) -> ProcessingJob:
        """Publish a validated candidate and finalize the attempt under the cancellation lock."""
        with self._connection(write=True) as db:
            stored = _job(self._lookup(db, job.id))
            if stored.attempt != job.attempt or stored.status is not JobStatus.VALIDATING_OUTPUT:
                raise JobError(f"Job {job.id} is unavailable for publication")
            if stored.metrics is None:
                raise JobError(f"Job {job.id} is missing validated processing metrics")
            if recovered:
                if not shares_regular_file(candidate, stored.output_path):
                    raise JobError(f"Cannot reconcile output for job {job.id}")
            else:
                if stored.cancel_requested:
                    raise JobCancelled("Job cancellation requested")
                publish_new(candidate, stored.output_path)
            complete = replace(
                stored, status=JobStatus.COMPLETED, completed_at=datetime.now(UTC),
                cancel_requested=False,
            )
            self._write_snapshot(db, complete)
            return complete

    def cancel(self, job_id: str) -> ProcessingJob:
        """Cancel a queued attempt or request cancellation of a running attempt."""
        with self._connection(write=True) as db:
            job = _job(self._lookup(db, job_id))
            if job.status is JobStatus.PENDING:
                job = replace(job, status=JobStatus.CANCELLED, completed_at=datetime.now(UTC))
                self._write_snapshot(db, job)
            elif job.status in _ACTIVE:
                db.execute(
                    "UPDATE attempts SET cancel_requested = 1 WHERE job_id = ? AND number = ?",
                    (job.id, job.attempt),
                )
                job = replace(job, cancel_requested=True)
            elif job.status is not JobStatus.CANCELLED:
                raise JobError(f"Cannot cancel a {job.status} job")
            return job

    def retry(self, job_id: str, *, expected_attempt: int | None = None) -> ProcessingJob:
        """Enqueue a fresh attempt from the stored options without replacing output."""
        with self._connection(write=True) as db:
            job = _job(self._lookup(db, job_id))
            if expected_attempt is not None and job.attempt != expected_attempt:
                raise JobError(f"A newer attempt exists for job {job_id}")
            if job.status not in (JobStatus.FAILED, JobStatus.CANCELLED):
                raise JobError(f"Cannot retry a {job.status} job")
            require_new_mp4(job.output_path)
            attempt = job.attempt + 1
            db.execute(
                "INSERT INTO attempts (job_id, number, status) VALUES (?, ?, ?)",
                (job.id, attempt, JobStatus.PENDING),
            )
            db.execute("UPDATE jobs SET current_attempt = ? WHERE id = ?", (attempt, job.id))
            return _job(self._lookup(db, job.id))
