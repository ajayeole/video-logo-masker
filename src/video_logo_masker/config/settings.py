"""Immutable configuration shared by the CLI and future processing adapters."""

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path


class Profile(StrEnum):
    """Supported built-in configuration profiles."""

    DEVELOPMENT = "development"
    PRODUCTION = "production"


@dataclass(frozen=True, slots=True)
class ApplicationSettings:
    """Application logging settings."""

    log_level: str
    log_file: Path | None


@dataclass(frozen=True, slots=True)
class VideoSettings:
    """Directories and media validation settings."""

    input_dir: Path
    output_dir: Path
    temp_dir: Path
    validation_tolerance_ms: int = 5


@dataclass(frozen=True, slots=True)
class DetectionSettings:
    """Detector selection, device preference, and checkpoint."""

    backend: str
    device: str
    checkpoint: Path | None
    confidence: float = 0.25
    image_size: int = 640
    half: bool = False


@dataclass(frozen=True, slots=True)
class SegmentationSettings:
    """Optional recovery model settings."""

    enabled: bool
    checkpoint: Path | None
    max_gap_frames: int = 3


@dataclass(frozen=True, slots=True)
class MaskingSettings:
    """Additional padding on each side of a white rectangle."""

    padding_pixels: int = 5
    padding_percent: int | float = 0


@dataclass(frozen=True, slots=True)
class TrackingSettings:
    """CPU tracking and detection scheduling thresholds."""

    initial_interval: int = 2
    moving_interval: int = 2
    stable_interval: int = 5
    max_detection_interval_ms: int = 200
    max_missing_frames: int = 8
    confidence_threshold: float = 0.5
    association_iou: float = 0.2
    scene_threshold: float = 0.25
    motion_threshold: float = 60.0
    fixed_interval: int | None = None


@dataclass(frozen=True, slots=True)
class BatchSettings:
    """Database location and automatic retries after the initial attempt."""

    database: Path = Path("data/jobs.sqlite3")
    retry_attempts: int = 0


@dataclass(frozen=True, slots=True)
class Settings:
    """Validated settings for one invocation."""

    profile: Profile
    application: ApplicationSettings
    video: VideoSettings
    detection: DetectionSettings
    segmentation: SegmentationSettings
    masking: MaskingSettings = MaskingSettings()
    tracking: TrackingSettings = TrackingSettings()
    batch: BatchSettings = BatchSettings()
