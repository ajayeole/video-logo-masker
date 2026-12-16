"""JSON logging for CLI operations and later processing jobs."""

import json
import logging
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

_CONTEXT_FIELDS = ("job_id", "video", "stage", "frame_index", "track_id", "model_version")


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key in _CONTEXT_FIELDS:
            if hasattr(record, key):
                entry[key] = getattr(record, key)
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


@contextmanager
def application_logging(level: str, log_file: Path | None = None) -> Iterator[logging.Logger]:
    """Route application logs to stderr and an optional rotating file."""
    logger = logging.getLogger("video_logo_masker")
    old_level, old_propagate = logger.level, logger.propagate
    formatter = _JsonFormatter()
    with ExitStack() as cleanup:
        handlers = [logging.StreamHandler()]
        cleanup.callback(handlers[0].close)
        if log_file is not None:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            file_handler = RotatingFileHandler(
                log_file, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
            )
            handlers.append(file_handler)
            cleanup.callback(file_handler.close)

        logger.setLevel(level)
        logger.propagate = False
        cleanup.callback(logger.setLevel, old_level)
        cleanup.callback(setattr, logger, "propagate", old_propagate)
        for handler in handlers:
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            cleanup.callback(logger.removeHandler, handler)
        yield logger
