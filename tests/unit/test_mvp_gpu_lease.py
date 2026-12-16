"""GPU lease: training and video workers (separate processes) must never hold the GPU at the same time."""
import multiprocessing as mp
import time

import pytest

from video_logo_masker.mvp import gpu


@pytest.fixture(autouse=True)
def _lock(tmp_path, monkeypatch):
    monkeypatch.setenv("VLM_GPU_LOCK", str(tmp_path / "gpu.lock"))


def _hold(path, seconds, ready):
    import os
    os.environ["VLM_GPU_LOCK"] = path
    with gpu.GpuLease("training"):
        ready.set()
        time.sleep(seconds)


def test_second_worker_waits_and_reports_holder(tmp_path):
    ctx = mp.get_context("spawn")
    ready = ctx.Event()
    p = ctx.Process(target=_hold, args=(str(tmp_path / "gpu.lock"), 2.0, ready))
    p.start()
    assert ready.wait(30)
    assert gpu.holder()["owner"] == "training"
    with pytest.raises(gpu.GpuBusy):
        gpu.GpuLease("video-worker", timeout=0).acquire()
    events = []
    t0 = time.time()
    with gpu.GpuLease("video-worker", poll_s=0.1, progress=events.append) as lease:
        assert gpu.holder() is not None
        assert lease.waited_s > 0.5
    assert time.time() - t0 < 30
    assert events and events[0]["stage"] == "gpu_wait" and events[0]["holder"]["owner"] == "training"
    p.join(10)
    assert gpu.holder() is None


def test_cancel_while_waiting(tmp_path):
    with gpu.GpuLease("training"):
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        p = ctx.Process(target=_try_cancel, args=(str(tmp_path / "gpu.lock"), q))
        p.start()
        assert q.get(timeout=30) == "cancelled"
        p.join(10)


def _try_cancel(path, q):
    import os
    os.environ["VLM_GPU_LOCK"] = path
    try:
        gpu.GpuLease("video-worker", poll_s=0.05, cancel=lambda: True).acquire()
        q.put("acquired")
    except InterruptedError:
        q.put("cancelled")


def test_disabled_lease_is_noop():
    with gpu.GpuLease("x", enabled=False), gpu.GpuLease("y", timeout=0):
        pass
