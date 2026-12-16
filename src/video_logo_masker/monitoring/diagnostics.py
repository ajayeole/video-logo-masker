"""Inspect runtime capabilities without importing optional libraries."""

import csv
import os
import platform
import shutil
import stat
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from video_logo_masker.config.settings import Settings

_PACKAGES = (
    "PyYAML",
    "numpy",
    "av",
    "opencv-python",
    "opencv-python-headless",
    "torch",
    "torchvision",
    "ultralytics",
    "SAM-2",
)


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _probe(executable: str, arguments: list[str]) -> dict[str, str | None]:
    path = shutil.which(executable)
    if path is None:
        return {"status": "missing", "path": None, "output": None}
    try:
        result = subprocess.run(
            [path, *arguments],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"status": "unavailable", "path": path, "output": str(exc)}
    if result.returncode != 0:
        return {
            "status": "unavailable",
            "path": path,
            "output": (result.stderr or result.stdout).strip() or f"Exit code {result.returncode}",
        }
    return {"status": "available", "path": path, "output": result.stdout.strip()}


def _media_tool(name: str) -> dict[str, str | None]:
    tool = _probe(name, ["-version"])
    if tool["status"] == "available":
        lines = (tool["output"] or "").splitlines()
        tool["output"] = lines[0] if lines else None
    return tool


def _nvidia() -> dict[str, object]:
    result = _probe(
        "nvidia-smi", ["--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"]
    )
    gpus = []
    if result["status"] == "available":
        for row in csv.reader((result["output"] or "").splitlines(), skipinitialspace=True):
            if len(row) != 3:
                continue
            name, driver, memory = (value.strip() for value in row)
            gpus.append({
                "name": name,
                "driver_version": driver,
                "memory_total_mib": int(memory) if memory.isascii() and memory.isdecimal() else None,
            })
    return {"driver": result, "gpus": gpus, "cuda_inference": "not_executed"}


def _directory(path: Path) -> dict[str, bool | str | None]:
    try:
        mode = path.stat().st_mode
    except (FileNotFoundError, NotADirectoryError):
        return {"path": str(path), "exists": False, "is_directory": False, "writable": False}
    except OSError as exc:
        return {"path": str(path), "exists": None, "is_directory": None, "writable": False, "error": str(exc)}
    is_directory = stat.S_ISDIR(mode)
    return {
        "path": str(path),
        "exists": True,
        "is_directory": is_directory,
        "writable": is_directory and os.access(path, os.W_OK | os.X_OK),
    }


def _checkpoint(path: Path | None) -> dict[str, str | bool | None]:
    if path is None:
        return {"path": None, "exists": False}
    try:
        return {"path": str(path), "exists": path.is_file()}
    except OSError as exc:
        return {"path": str(path), "exists": None, "error": str(exc)}


def collect_diagnostics(settings: Settings) -> dict[str, object]:
    """Report observed tools, optional packages, checkpoints, and storage."""
    working_dir = Path.cwd()
    return {
        "profile": settings.profile.value,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "media_tools": {name: _media_tool(name) for name in ("ffmpeg", "ffprobe")},
        "packages": {name: _package_version(name) for name in _PACKAGES},
        "nvidia": _nvidia(),
        "checkpoints": {
            "detection": _checkpoint(settings.detection.checkpoint),
            "segmentation": _checkpoint(settings.segmentation.checkpoint),
        },
        "storage": {
            "current_directory": _directory(working_dir),
            "input": _directory(settings.video.input_dir),
            "output": _directory(settings.video.output_dir),
            "temporary": _directory(settings.video.temp_dir),
            "free_bytes_at_current_directory": shutil.disk_usage(working_dir).free,
        },
    }
