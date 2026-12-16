from concurrent.futures import ThreadPoolExecutor

import pytest

from video_logo_masker.core.enums import JobStatus
from video_logo_masker.core.exceptions import DuplicateJobError, JobError, VideoError
from video_logo_masker.core.models import ProcessingMetrics, ProcessingProgress
from video_logo_masker.pipeline.batch import SQLiteBatchProcessor
from video_logo_masker.storage.sqlite_jobs import SQLiteJobRepository
from video_logo_masker.storage.worker_lock import batch_worker
from video_logo_masker.video.output import publish_new


class StubProcessor:
    """Exercise batch lifecycle and publication without a media runtime."""

    def __init__(self, before_return=None):
        self.before_return = before_return
        self.calls = 0

    def process(self, input_path, output_path, context):
        self.calls += 1
        context.report_progress(ProcessingProgress(0, 2))
        context.set_stage(JobStatus.PROCESSING)
        context.report_progress(ProcessingProgress(2, 2))
        context.set_stage(JobStatus.ENCODING)
        context.set_stage(JobStatus.VALIDATING_OUTPUT)
        output_path.write_bytes(input_path.read_bytes())
        if self.before_return is not None:
            self.before_return(self.calls)
        return ProcessingMetrics(0.1, frames_processed=2)


def _submit(tmp_path, batch, name="clip"):
    source = tmp_path / f"{name}.mp4"
    source.write_bytes(b"stub input")
    return batch.submit(source, tmp_path / "out" / f"{name}.mp4")


def test_duplicate_identity_and_atomic_claims_across_connections(tmp_path):
    repository = SQLiteJobRepository(tmp_path / "jobs.sqlite3")
    batch = SQLiteBatchProcessor(repository, lambda job: StubProcessor())
    first = _submit(tmp_path, batch, "first")
    second = _submit(tmp_path, batch, "second")
    alias = tmp_path / "alias.mp4"
    alias.hardlink_to(first.input_path)
    with pytest.raises(DuplicateJobError):
        batch.submit(alias, tmp_path / "out" / "alias.mp4")
    other = tmp_path / "other.mp4"
    other.write_bytes(b"another input")
    with pytest.raises(DuplicateJobError):
        batch.submit(other, second.output_path)
    with ThreadPoolExecutor(max_workers=2) as pool:
        claimers = [SQLiteJobRepository(repository.path) for _ in range(2)]
        claimed = list(pool.map(lambda repo: repo.claim_next(), claimers))
    assert {job.id for job in claimed} == {first.id, second.id}
    assert all(job.status is JobStatus.VALIDATING for job in claimed)
    assert repository.claim_next() is None


def test_second_worker_is_rejected_and_lock_can_be_reacquired(tmp_path):
    repository = SQLiteJobRepository(tmp_path / "jobs.sqlite3")
    batch = SQLiteBatchProcessor(repository, lambda job: StubProcessor())
    with batch_worker(repository.path):
        with pytest.raises(JobError, match="already running"):
            batch.run()
    assert batch.run() == []


def test_cancel_after_validation_prevents_publication_and_cleans_stage(tmp_path):
    repository = SQLiteJobRepository(tmp_path / "jobs.sqlite3")
    processor = StubProcessor(lambda calls: repository.cancel(job.id))
    batch = SQLiteBatchProcessor(repository, lambda job: processor)
    job = _submit(tmp_path, batch)
    result, = batch.run()
    assert result.status is JobStatus.CANCELLED
    assert result.progress.frames_processed == 2
    assert not result.cancel_requested
    assert not job.output_path.exists()
    assert not list(job.output_path.parent.iterdir())


def test_pending_cancel_and_bounded_automatic_retry_preserve_attempt_history(tmp_path):
    repository = SQLiteJobRepository(tmp_path / "jobs.sqlite3")

    def fail_once(calls):
        if calls == 1:
            raise VideoError("Transient media failure")

    processor = StubProcessor(fail_once)
    batch = SQLiteBatchProcessor(repository, lambda job: processor, retry_attempts=1)
    pending = _submit(tmp_path, batch, "pending")
    batch.cancel(pending.id)
    assert batch.get_status(pending.id).status is JobStatus.CANCELLED

    job = _submit(tmp_path, batch, "retry")
    result, = batch.run()
    assert result.status is JobStatus.COMPLETED
    attempts = repository.history(job.id)
    assert [item.status for item in attempts] == [JobStatus.FAILED, JobStatus.COMPLETED]
    assert attempts[0].error.message == "Transient media failure"
    assert attempts[1].progress.total_frames == 2
    assert processor.calls == 2
    assert job.output_path.read_bytes() == b"stub input"
    assert list(job.output_path.parent.iterdir()) == [job.output_path]


@pytest.mark.parametrize("published", [False, True])
def test_restart_reconciles_both_sides_of_publication(tmp_path, monkeypatch, published):
    repository = SQLiteJobRepository(tmp_path / "jobs.sqlite3")
    processor = StubProcessor()
    batch = SQLiteBatchProcessor(repository, lambda job: processor)
    job = _submit(tmp_path, batch)

    def crash(attempt, candidate, **kwargs):
        if published:
            publish_new(candidate, attempt.output_path)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(repository, "complete", crash)
        with pytest.raises(KeyboardInterrupt):
            batch.run()
    assert repository.get(job.id).status is JobStatus.VALIDATING_OUTPUT
    assert job.output_path.exists() is published
    assert list(job.output_path.parent.glob(".logo-job-*"))

    reopened = SQLiteJobRepository(repository.path)
    resumed = SQLiteBatchProcessor(reopened, lambda job: processor)
    result, = resumed.run()
    expected = JobStatus.COMPLETED if published else JobStatus.FAILED
    assert result.status is expected
    assert job.output_path.exists() is published
    assert processor.calls == 1
    assert not list(job.output_path.parent.glob(".logo-job-*"))
