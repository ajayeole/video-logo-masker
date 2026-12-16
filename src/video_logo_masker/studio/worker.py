"""Studio worker process: one per queue, so training and video processing never share a process.

  python -m video_logo_masker.studio worker --queue train   # training + evaluation (GPU)
  python -m video_logo_masker.studio worker --queue video   # video masking (GPU)
  python -m video_logo_masker.studio worker --queue cpu     # dataset import / validation (CPU only)

Jobs are claimed atomically from the SQLite job table; GPU jobs go through studio.scheduler (GpuLease + VRAM check).
On restart, jobs left 'running' by a dead worker are marked 'interrupted' (training can be resumed from last.pt).
"""
from __future__ import annotations

import argparse
import logging
import os
import signal
import threading
import time
import traceback

from . import jobs, settings as settings_mod
from .db import DB, QUEUE_OF

LOG = logging.getLogger("studio.worker")
QUEUES = sorted(set(QUEUE_OF.values()))


def run_job(db: DB, s, job: dict, stop=lambda: False) -> dict:
    ctx = jobs.JobContext(db, s, job, stop)
    log_path = s.sub("logs") / f"job_{job['id']}.log"
    fh = logging.FileHandler(log_path)
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.addHandler(fh)
    if not job.get("log_path"):
        db.update_job(job["id"], log_path=str(log_path))
    ctx.event(f"started on {job['queue']} worker (pid {os.getpid()})")
    status, result, error = "done", None, None
    try:
        result = jobs.HANDLERS[job["kind"]](ctx, job.get("params") or {})
        if (result or {}).get("status") == "cancelled" or ctx.cancelled():
            status = "interrupted" if stop() else "cancelled"
        elif job["kind"] == "video":
            counts = (result or {}).get("counts") or {}
            ok = sum(v for k, v in counts.items() if k in ("masked", "no_logo_verified", "skipped_exists"))
            if ok == 0 and counts:
                status, error = "error", f"no video succeeded: {counts}"
    except InterruptedError as exc:
        status, error = ("interrupted" if stop() else "cancelled"), str(exc)
    except Exception as exc:
        status, error = "error", f"{type(exc).__name__}: {exc}"
        LOG.error("job %s failed:\n%s", job["id"], traceback.format_exc())
    finally:
        root.removeHandler(fh)
        fh.close()
    db.update_job(job["id"], status=status, result=result, error=jobs._scrub(error) if error else None,
                  finished=time.time(), progress=ctx.state)
    db.event(job["id"], f"{status}" + (f": {error.splitlines()[0][:300]}" if error else ""),
             "error" if status == "error" else "info")
    return db.job(job["id"])


def serve(queue: str, once: bool = False, poll_s: float = 1.0, s=None) -> None:
    s = s or settings_mod.load()
    db = DB(s.db_path)
    for jid in db.recover(queue):
        jobs.stop_orphan_child(db.job(jid))
        LOG.warning("job %s marked interrupted (previous worker died)", jid)
    stop = threading.Event()
    current = {"job": None}

    def _sig(signum, frame):
        LOG.info("signal %s: finishing/cancelling current job and exiting", signum)
        stop.set()
    prev = {}
    if threading.current_thread() is threading.main_thread():
        for sg in (signal.SIGTERM, signal.SIGINT):
            prev[sg] = signal.signal(sg, _sig)

    def heartbeat():
        while not stop.is_set():
            db.kv_set(f"worker:{queue}", {"pid": os.getpid(), "queue": queue, "ts": time.time(), "job": current["job"]})
            stop.wait(3)
    threading.Thread(target=heartbeat, daemon=True).start()
    LOG.info("%s worker ready (pid %s, db %s)", queue, os.getpid(), s.db_path)
    while not stop.is_set():
        job = db.claim(queue, os.getpid())
        if job is None:
            if once:
                break
            stop.wait(poll_s)
            continue
        current["job"] = job["id"]
        LOG.info("job %s (%s) claimed", job["id"], job["kind"])
        j = run_job(db, s, job, stop.is_set)
        LOG.info("job %s -> %s", job["id"], j["status"])
        current["job"] = None
        if once:
            break
    stop.set()
    for sg, h in prev.items():
        signal.signal(sg, h)
    db.kv_set(f"worker:{queue}", {"pid": os.getpid(), "queue": queue, "ts": time.time(), "stopped": True})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m video_logo_masker.studio worker")
    ap.add_argument("--queue", required=True, choices=QUEUES)
    ap.add_argument("--once", action="store_true", help="process at most one job, then exit")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    serve(a.queue, once=a.once)
    return 0
