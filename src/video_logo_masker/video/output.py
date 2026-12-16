"""Publish complete files atomically while protecting existing destinations."""

import os
import stat
from pathlib import Path

from video_logo_masker.core.exceptions import VideoError
from .formats import media_format


def require_new_video(path: Path) -> None:
    """Reject unsupported or existing destinations, including broken symlinks."""
    media_format(path)
    if path.is_symlink() or path.exists():
        raise VideoError(f"Output already exists: {path}")


def require_new_mp4(path: Path) -> None:
    """Compatibility name for the original output guard."""
    if path.suffix.lower() != ".mp4":
        raise VideoError(f"Output path must end in .mp4: {path}")
    require_new_video(path)


def publish_new(staged: Path, destination: Path) -> None:
    """Atomically link a staged file into place without replacing any existing file."""
    try:
        os.link(staged, destination)
    except FileExistsError as exc:
        raise VideoError(f"Output already exists: {destination}") from exc
    except OSError as exc:
        raise VideoError(f"Cannot publish output {destination}: {exc}") from exc


def shares_regular_file(staged: Path, destination: Path) -> bool:
    """Check whether publication created a hard link to the staged file."""
    try:
        source, target = staged.lstat(), destination.lstat()
    except FileNotFoundError:
        return False
    return (
        stat.S_ISREG(source.st_mode) and stat.S_ISREG(target.st_mode)
        and os.path.samestat(source, target)
    )
