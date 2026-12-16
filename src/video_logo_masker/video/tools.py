"""Run local FFmpeg utilities with explicit arguments and stage errors."""

import shutil
import subprocess

from video_logo_masker.core.exceptions import VideoError


def run_tool(name: str, args: list[str], operation: str, *, timeout: float | None = None) -> str:
    """Return captured stdout or raise an error containing the tool diagnostics."""
    executable = shutil.which(name)
    if executable is None:
        raise VideoError(f"{operation} requires {name} on PATH")
    try:
        result = subprocess.run(
            [executable, *args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise VideoError(f"{operation}: {exc}") from exc
    if result.returncode or result.stderr.strip():
        detail = result.stderr.strip() or f"{name} exited with status {result.returncode}"
        raise VideoError(f"{operation}: {detail}")
    return result.stdout
