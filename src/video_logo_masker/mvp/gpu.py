"""Cross-process GPU scheduling: one exclusive lease per GPU, shared by training, evaluation and video workers.

Training and video processing run as separate workers (processes). Before touching CUDA each worker takes a
GpuLease; a second worker waits (reporting who holds the GPU) instead of competing for VRAM. The lease is an
fcntl advisory lock, so it is released automatically if the holder crashes or is killed.

Lock file: $VLM_GPU_LOCK, else ~/.cache/video_logo_masker/gpu<index>.lock (shared by all checkouts of the repo).
"""
from __future__ import annotations

import fcntl
import json
import os
import time
from collections.abc import Callable
from pathlib import Path


class GpuBusy(TimeoutError):
    """The GPU lease could not be acquired within the timeout."""


def lock_path(gpu_index: int = 0) -> Path:
    env = os.environ.get("VLM_GPU_LOCK")
    p = Path(env) if env else Path.home() / ".cache" / "video_logo_masker" / f"gpu{gpu_index}.lock"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def holder(gpu_index: int = 0) -> dict | None:
    """Who holds the lease right now (None if free). Safe to call from a UI/status endpoint."""
    p = lock_path(gpu_index)
    with open(p, "a+") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            fh.seek(0)
            try:
                return json.loads(fh.read() or "{}") or {"owner": "unknown"}
            except ValueError:
                return {"owner": "unknown"}
        fcntl.flock(fh, fcntl.LOCK_UN)
        return None


class GpuLease:
    """with GpuLease("video-worker", timeout=None, progress=cb, cancel=fn): ...

    timeout=None waits forever, 0 fails immediately. `progress` receives {"stage": "gpu_wait", "holder": {...}}
    while waiting; `cancel()` returning True aborts the wait (raises InterruptedError).
    """

    def __init__(self, owner: str, gpu_index: int = 0, timeout: float | None = None, poll_s: float = 2.0,
                 progress: Callable[[dict], None] | None = None, cancel: Callable[[], bool] | None = None,
                 enabled: bool = True):
        self.owner, self.gpu_index, self.timeout, self.poll_s = owner, gpu_index, timeout, poll_s
        self.progress, self.cancel, self.enabled = progress, cancel, enabled
        self._fh = None
        self.waited_s = 0.0

    def acquire(self) -> "GpuLease":
        if not self.enabled:
            return self
        fh = open(lock_path(self.gpu_index), "a+")
        t0 = time.time()
        last_note = -1e9
        while True:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                waited = time.time() - t0
                if self.cancel and self.cancel():
                    fh.close()
                    raise InterruptedError("cancelled while waiting for the GPU")
                if self.timeout is not None and waited >= self.timeout:
                    fh.seek(0)
                    who = fh.read().strip()
                    fh.close()
                    raise GpuBusy(f"GPU {self.gpu_index} busy (held by {who or 'unknown'}); waited {waited:.0f}s")
                if self.progress and waited - last_note >= 10:
                    fh.seek(0)
                    try:
                        who = json.loads(fh.read() or "{}")
                    except ValueError:
                        who = {}
                    self.progress({"stage": "gpu_wait", "waited_s": round(waited), "holder": who})
                    last_note = waited
                time.sleep(self.poll_s)
        self.waited_s = time.time() - t0
        fh.seek(0)
        fh.truncate()
        fh.write(json.dumps({"owner": self.owner, "pid": os.getpid(), "since": time.strftime("%Y-%m-%dT%H:%M:%S%z")}))
        fh.flush()
        self._fh = fh
        return self

    def release(self) -> None:
        if self._fh is not None:
            try:
                self._fh.seek(0)
                self._fh.truncate()
                fcntl.flock(self._fh, fcntl.LOCK_UN)
            finally:
                self._fh.close()
                self._fh = None

    def __enter__(self) -> "GpuLease":
        return self.acquire()

    def __exit__(self, *exc) -> None:
        self.release()
