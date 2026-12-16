"""Errors that application boundaries can report to users or jobs."""


class LogoMaskerError(Exception):
    """Base error for expected application failures."""


class ConfigurationError(LogoMaskerError):
    """Configuration could not be loaded or validated."""


class VideoError(LogoMaskerError):
    """Video probing, reading, writing, or validation failed."""


class ModelError(LogoMaskerError):
    """A model failed to load, initialize, or run."""


class JobError(LogoMaskerError):
    """A processing or persistence operation could not finish."""


class JobCancelled(JobError):
    """A processing job stopped at a cancellation boundary."""


class DuplicateJobError(JobError):
    """A job already owns the input identity or output path."""
