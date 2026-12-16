"""Shared media, localization, job, and model data."""

from dataclasses import dataclass, field
from datetime import datetime
from fractions import Fraction
from pathlib import Path

from .enums import JobStatus, TrackState


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """An original-frame pixel rectangle with exclusive right and bottom edges."""

    x1: int
    y1: int
    x2: int
    y2: int

    def __post_init__(self) -> None:
        if any(type(value) is not int for value in (self.x1, self.y1, self.x2, self.y2)):
            raise ValueError("Bounding box coordinates must be integers")
        if self.x1 >= self.x2 or self.y1 >= self.y2:
            raise ValueError("Bounding boxes must have positive width and height")

    def clipped(self, width: int, height: int) -> "BoundingBox | None":
        """Intersect with positive frame dimensions, returning None if outside."""
        if width <= 0 or height <= 0:
            raise ValueError("Frame dimensions must be positive")
        x1, y1 = max(0, self.x1), max(0, self.y1)
        x2, y2 = min(width, self.x2), min(height, self.y2)
        if x1 >= x2 or y1 >= y2:
            return None
        return BoundingBox(x1, y1, x2, y2)


@dataclass(frozen=True, slots=True)
class VideoTimestamp:
    """Presentation timestamp and optional duration in rational time-base units."""

    pts: int
    time_base: Fraction
    duration: int | None = None

    def __post_init__(self) -> None:
        if self.time_base <= 0:
            raise ValueError("The timestamp time base must be positive")
        if self.duration is not None and self.duration < 0:
            raise ValueError("The timestamp duration cannot be negative")

    @property
    def seconds(self) -> Fraction:
        """Return presentation time in seconds without rounding."""
        return self.pts * self.time_base


@dataclass(frozen=True, slots=True)
class AudioStream:
    """Audio stream identity and timing as reported by the reader."""

    index: int
    codec: str
    start_time: Fraction | None = None
    duration: Fraction | None = None
    language: str | None = None


@dataclass(frozen=True, slots=True)
class VideoMetadata:
    """Source video dimensions, selected stream, and accompanying audio streams."""

    path: Path
    width: int
    height: int
    video_stream_index: int
    time_base: Fraction
    duration: Fraction | None = None
    start_time: Fraction | None = None
    average_frame_rate: Fraction | None = None
    frame_count: int | None = None
    audio_streams: tuple[AudioStream, ...] = ()
    codec: str | None = None
    sample_aspect_ratio: Fraction = Fraction(1)
    display_matrix: tuple[int, ...] | None = None


@dataclass(frozen=True, slots=True)
class VideoFrame:
    """A presentation-order frame of packed RGB24 rows with no stride padding."""

    index: int
    width: int
    height: int
    timestamp: VideoTimestamp
    pixels: bytes

    def __post_init__(self) -> None:
        if self.index < 0 or self.width <= 0 or self.height <= 0:
            raise ValueError("A frame needs a nonnegative index and positive dimensions")
        if len(self.pixels) != self.width * self.height * 3:
            raise ValueError("Frame pixels must contain exactly width × height × 3 RGB bytes")


@dataclass(frozen=True, slots=True)
class LogoDetection:
    """One validated detector result, with optional identity and track assignment."""

    frame_index: int
    bbox: BoundingBox
    confidence: float
    class_id: int = 0
    track_id: int | None = None
    logo_name: str | None = None
    source: str = "yolo"

    def __post_init__(self) -> None:
        if self.frame_index < 0 or self.class_id < 0:
            raise ValueError("Detection frame index and class ID must be nonnegative")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("Detection confidence must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class Track:
    """A snapshot of a track at its latest update."""

    id: int
    bbox: BoundingBox
    state: TrackState
    confidence: float
    frame_index: int
    last_detection_frame: int | None = None


@dataclass(frozen=True, slots=True)
class ProcessingProgress:
    """Frame progress with an optional known total."""

    frames_processed: int = 0
    total_frames: int | None = None


@dataclass(frozen=True, slots=True)
class ProcessingMetrics:
    """Measured duration, counts, and resource use for a job attempt."""

    elapsed_seconds: float
    media_seconds: float | None = None
    detections: int = 0
    lost_tracks: int = 0
    redetections: int = 0
    segmentation_recoveries: int = 0
    peak_ram_bytes: int | None = None
    peak_vram_bytes: int | None = None
    frames_processed: int = 0
    detector_calls: int = 0
    emergency_redetections: int = 0
    segmentation_attempts: int = 0


@dataclass(frozen=True, slots=True)
class ProcessingError:
    """A stage-specific failure suitable for job history."""

    stage: str
    code: str
    message: str


@dataclass(frozen=True, slots=True)
class ProcessingJob:
    """Persistable job state and report for the current attempt."""

    id: str
    input_path: Path
    output_path: Path
    created_at: datetime
    status: JobStatus = JobStatus.PENDING
    attempt: int = 0
    started_at: datetime | None = None
    completed_at: datetime | None = None
    progress: ProcessingProgress = field(default_factory=ProcessingProgress)
    metrics: ProcessingMetrics | None = None
    error: ProcessingError | None = None
    model_version: str | None = None
    configuration_json: str | None = None
    cancel_requested: bool = False


@dataclass(frozen=True, slots=True)
class ModelMetadata:
    """Model provenance used by runtime jobs and training reports."""

    name: str
    version: str
    checkpoint: Path
    sha256: str | None = None


@dataclass(frozen=True, slots=True)
class TrainingRun:
    """Identity and artifact references for a training experiment."""

    id: str
    created_at: datetime
    dataset_version: str
    configuration_path: Path
    artifact_dir: Path
    model: ModelMetadata | None = None


@dataclass(frozen=True, slots=True)
class ValidationReport:
    """Validation errors and nonblocking warnings for an artifact."""

    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def valid(self) -> bool:
        """Return whether validation found any errors."""
        return not self.errors
