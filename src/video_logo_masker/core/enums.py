"""Shared values for discovery, tracking and processing jobs."""

from enum import StrEnum


class ScreenCorner(StrEnum):
    """Corner hints for source-video logo discovery."""

    TOP_LEFT = "top-left"
    TOP_RIGHT = "top-right"
    BOTTOM_LEFT = "bottom-left"
    BOTTOM_RIGHT = "bottom-right"


class TrackState(StrEnum):
    """Lifecycle states for an individual logo track."""

    NEW = "NEW"
    ACTIVE = "ACTIVE"
    UNCERTAIN = "UNCERTAIN"
    RECOVERY = "RECOVERY"
    LOST = "LOST"
    COMPLETED = "COMPLETED"


class JobStatus(StrEnum):
    """Persisted lifecycle states for a processing job."""

    PENDING = "PENDING"
    VALIDATING = "VALIDATING"
    PROCESSING = "PROCESSING"
    ENCODING = "ENCODING"
    VALIDATING_OUTPUT = "VALIDATING_OUTPUT"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
