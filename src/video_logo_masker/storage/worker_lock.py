"""Serialize batch workers sharing one database on Linux."""

import fcntl
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from video_logo_masker.core.exceptions import JobError


@contextmanager
def batch_worker(database: Path) -> Iterator[None]:
    """Hold a per-database worker lock until the run finishes or the process exits."""
    path = database.with_name(f".{database.name}.worker.lock")
    with path.open("a+b") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise JobError(f"A batch worker is already running for {database}") from exc
        yield
