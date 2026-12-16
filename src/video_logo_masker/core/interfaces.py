"""Structural interfaces for application and adapter boundaries."""

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from .enums import JobStatus
from .exceptions import JobCancelled
from .models import (
    BoundingBox,
    LogoDetection,
    ProcessingJob,
    ProcessingMetrics,
    ProcessingProgress,
    Track,
    ValidationReport,
    VideoFrame,
    VideoMetadata,
)


class VideoReader(Protocol):
    """Read one selected video stream in presentation order."""

    def open(self, input_path: Path) -> None:
        """Open and validate the source or raise VideoError."""
        ...

    def read_next(self) -> VideoFrame | None:
        """Read one timestamped frame. Return None only at clean EOF."""
        ...

    def get_metadata(self) -> VideoMetadata:
        """Return stream metadata for the open input."""
        ...

    def close(self) -> None:
        """Release reader resources after success or failure."""
        ...


class VideoWriter(Protocol):
    """Encode frames into a caller-managed temporary output."""

    def open(self, temporary_path: Path, source: VideoMetadata) -> None:
        """Begin encoding, using the source metadata and path for audio remux."""
        ...

    def write_frame(self, frame: VideoFrame) -> None:
        """Encode one frame at its presentation timestamp."""
        ...

    def close(self) -> None:
        """Flush and release resources, raising VideoError on finalization failure."""
        ...

    def abort(self) -> None:
        """Release resources and discard unfinished output, including after partial setup."""
        ...


class LogoDetector(Protocol):
    """Detect generic logos in source-frame coordinates."""

    def load(self) -> None:
        """Explicitly initialize the configured detector and raise ModelError on failure."""
        ...

    def detect(self, frame: VideoFrame) -> Sequence[LogoDetection]:
        """Return positive-area results in source pixel coordinates for validation and clipping."""
        ...

    def health_check(self) -> ValidationReport:
        """Report the detector's readiness without loading it implicitly."""
        ...

    def close(self) -> None:
        """Release resources owned by the detector."""
        ...


class LogoTracker(Protocol):
    """Associate detected logos and update tracks on every input frame."""

    def initialize(self, frame: VideoFrame, detections: Sequence[LogoDetection]) -> None:
        """Start tracking from the supplied frame and detections."""
        ...

    def update(self, frame: VideoFrame, detections: Sequence[LogoDetection] | None = None) -> None:
        """Advance tracks or supply detections to the current frame without advancing again."""
        ...

    def get_active_tracks(self) -> Sequence[Track]:
        """Return tracks currently eligible for masking."""
        ...

    def get_lost_tracks(self) -> Sequence[Track]:
        """Return lost tracks relevant to recovery."""
        ...

    def needs_redetection(self) -> bool:
        """Return whether the tracker requests fresh detections."""
        ...

    def reset(self) -> None:
        """Clear frame and track history at a scene or video boundary."""
        ...


class LogoSegmenter(Protocol):
    """Optional, prompted recovery or box refinement."""

    def load(self) -> None:
        """Explicitly allocate model resources."""
        ...

    def initialize_video(self, source: VideoMetadata) -> None:
        """Prepare isolated predictor state for a single video."""
        ...

    def refine_bbox(self, frame: VideoFrame, bbox: BoundingBox) -> BoundingBox | None:
        """Return a clipped refinement or None when refinement fails."""
        ...

    def reset(self) -> None:
        """Discard the current video state."""
        ...

    def close(self) -> None:
        """Release predictor state and model resources."""
        ...


class Masker(Protocol):
    """Apply masks while preserving frame dimensions, index, and timing."""

    def apply(self, frame: VideoFrame, bbox: BoundingBox) -> VideoFrame:
        """Mask one rectangle and return the resulting frame."""
        ...

    def apply_many(self, frame: VideoFrame, bboxes: Sequence[BoundingBox]) -> VideoFrame:
        """Mask all supplied rectangles and return the resulting frame."""
        ...


class JobContext(Protocol):
    """Receive progress and expose cancellation to a running job."""

    def report_progress(self, progress: ProcessingProgress) -> None:
        """Publish the latest progress snapshot."""
        ...

    def is_cancelled(self) -> bool:
        """Return whether cancellation has been requested."""
        ...

    def set_stage(self, status: JobStatus) -> None:
        """Persist a processing stage and check cancellation at the boundary."""
        ...


def check_cancelled(context: JobContext | None) -> None:
    """Stop before the next unit of work if cancellation was requested."""
    if context is not None and context.is_cancelled():
        raise JobCancelled("Job cancellation requested")


class VideoProcessor(Protocol):
    """Process and validate a single video before publication."""

    def process(self, input_path: Path, output_path: Path, job_context: JobContext) -> ProcessingMetrics:
        """Process one input and return measurements for a validated output."""
        ...


class JobRepository(Protocol):
    """Persistence boundary for job state and transactional claims."""

    def add(self, job: ProcessingJob) -> None:
        """Persist a job or reject a duplicate."""
        ...

    def get(self, job_id: str) -> ProcessingJob | None:
        """Read a job snapshot, returning None for an unknown ID."""
        ...

    def claim_next(self) -> ProcessingJob | None:
        """Atomically claim the next pending job for processing."""
        ...

    def update(self, job: ProcessingJob) -> None:
        """Persist a consistent state change for the current attempt."""
        ...


class BatchProcessor(Protocol):
    """Coordinate independent jobs for multiple inputs."""

    def submit(self, input_path: Path, output_path: Path) -> ProcessingJob:
        """Enqueue one input and return its job snapshot."""
        ...

    def run(self) -> Sequence[ProcessingJob]:
        """Process pending jobs with failure isolation and return their outcomes."""
        ...

    def get_status(self, job_id: str) -> ProcessingJob:
        """Return the current job snapshot or raise JobError."""
        ...

    def cancel(self, job_id: str) -> None:
        """Request cancellation at a safe processing boundary."""
        ...

    def retry(self, job_id: str) -> ProcessingJob:
        """Enqueue a new attempt for a retryable job."""
        ...
