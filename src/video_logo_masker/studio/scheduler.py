"""GPU scheduling for Studio workers: the cross-process GpuLease (mvp.gpu) plus a free-VRAM check.

A job that cannot get the GPU never crashes: it stays in status `waiting_gpu` (with the current holder or the VRAM
shortfall) until the GPU is free or the job is cancelled. Training/eval and video run in different worker processes,
and only the lease holder may touch CUDA, so they never compete for VRAM.
"""
from __future__ import annotations

import time
from contextlib import contextmanager

from video_logo_masker.mvp import gpu as lease_mod

from . import system


class GpuScheduler:
    def __init__(self, gpu_cfg: dict, free_mb_fn=None, sleep=time.sleep):
        self.index = int(gpu_cfg.get("index", 0))
        self.check_vram = bool(gpu_cfg.get("check_vram", True))
        self.poll_s = float(gpu_cfg.get("poll_s", 3))
        self.free_mb = free_mb_fn or (lambda: system.gpu_free_mb(self.index))
        self.sleep = sleep

    def _pause(self, cancelled, what: str) -> None:
        for _ in range(max(1, int(self.poll_s * 2))):
            if cancelled():
                raise InterruptedError(f"cancelled while waiting for {what}")
            self.sleep(0.5)

    @contextmanager
    def acquire(self, owner: str, need_mb: float, waiting, cancelled, turn=None):
        """waiting(info: dict) is called while blocked; cancelled() -> True aborts with InterruptedError.
        turn() -> None when it is this job's turn by the queue policy, else a dict describing the job ahead.
        need_mb may be a callable, re-read every round (the VRAM need of a waiting job can be changed in the UI)."""
        need_fn = need_mb if callable(need_mb) else (lambda: need_mb)
        while True:
            need_mb = need_fn()
            ahead = turn() if turn else None
            if ahead:
                waiting({"reason": "queue", "ahead": ahead, "need_mb": need_mb})
                self._pause(cancelled, "its turn in the GPU queue")
                continue
            h = lease_mod.holder(self.index)
            if h:
                waiting({"reason": "gpu_lease", "holder": h})
            lease = lease_mod.GpuLease(owner, self.index, timeout=None, poll_s=min(self.poll_s, 2.0),
                                       progress=lambda ev: waiting({"reason": "gpu_lease", "holder": ev.get("holder"),
                                                                    "waited_s": ev.get("waited_s")}),
                                       cancel=cancelled)
            lease.acquire()
            ahead = turn() if turn else None
            if ahead:    # a job with a better place in the queue started waiting meanwhile: let it go first
                lease.release()
                waiting({"reason": "queue", "ahead": ahead, "need_mb": need_mb})
                self._pause(cancelled, "its turn in the GPU queue")
                continue
            need_mb = need_fn()
            free = self.free_mb() if self.check_vram else None
            if free is None or free >= need_mb:
                break
            lease.release()   # someone outside the lease (desktop, another app) is using VRAM: wait, don't crash
            waiting({"reason": "vram", "free_mb": free, "need_mb": need_mb})
            self._pause(cancelled, "free VRAM")
        try:
            yield lease
        finally:
            lease.release()


# ---------------------------------------------------------------------------------- queue policy (single GPU) ----
GPU_KINDS = ("video", "train", "eval", "compare")
POLICIES = {
    "video_first": "Video jobs go before training/evaluation when both wait for the GPU. Nothing running is "
                   "ever interrupted: a running training finishes (or is cancelled by you) first.",
    "training_first": "Training, evaluation and comparison go before video jobs when both wait for the GPU.",
    "fifo": "Strict arrival order across all GPU queues (priority still applies).",
}
DEFAULT_POLICY = "video_first"
FRESH_S = 30.0     # a waiting job whose worker has not refreshed it for this long is ignored (dead worker)


def policy_rank(policy: str, kind: str) -> int:
    if policy == "video_first":
        return 0 if kind == "video" else 1
    if policy == "training_first":
        return 1 if kind == "video" else 0
    return 0


def queue_key(policy: str, job: dict) -> tuple:
    """Lower sorts first: policy class, then higher priority, then arrival."""
    pos = job.get("seq") if job.get("seq") is not None else job["id"]
    return (policy_rank(policy, job["kind"]), -int(job.get("priority") or 0), pos, job["id"])


def ahead_of(policy: str, me: dict, waiting: list[dict], now: float) -> dict | None:
    """The best-placed other GPU job that is actively waiting and should go before `me` (None = my turn).
    Jobs blocked only on VRAM do not hold others back (they cannot start anyway; smaller jobs may fit)."""
    mine = queue_key(policy, me)
    best = None
    for j in waiting:
        if j["id"] == me["id"] or j["kind"] not in GPU_KINDS or now - (j.get("updated") or 0) > FRESH_S:
            continue
        if ((j.get("progress") or {}).get("gpu_wait") or {}).get("reason") == "vram":
            continue
        if queue_key(policy, j) < mine and (best is None or queue_key(policy, j) < queue_key(policy, best)):
            best = j
    return None if best is None else {"id": best["id"], "kind": best["kind"], "title": best.get("title"),
                                       "priority": best.get("priority") or 0}
