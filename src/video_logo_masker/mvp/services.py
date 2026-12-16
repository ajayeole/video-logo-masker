"""Service layer shared by the CLI and the future GUI/API worker.

Every long operation takes plain inputs, a `progress(event: dict)` callback and a `cancel() -> bool` hook and
returns a structured (JSON-serialisable) result. GPU work is serialised across processes with `gpu.GpuLease`, so a
training worker and a video worker never use the GPU at the same time; the second one waits (and reports
`gpu_wait` progress) until the first releases it.

- mask_videos(...)        in-process: loads the detector once, processes one or many videos (video worker).
- TrainingJob / EvalJob   subprocess workers around scripts/train_mvp.py (the script takes the GPU lease itself);
                          poll()/wait() stream epoch progress from results.csv; cancel() stops the worker.
- DatasetBuildJob         subprocess worker around scripts/dataset/build_mvp_dataset.py (CPU only, no lease).
"""
from __future__ import annotations

import csv
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import yaml

from . import pipeline
from .gpu import GpuLease

REPO = pipeline.REPO
ProgressFn = Callable[[dict], None]
CancelFn = Callable[[], bool]


def _uses_cuda(cfg: pipeline.PipelineConfig) -> bool:
    dev = str(cfg.detector.get("device", "auto"))
    if dev == "cpu" or cfg.detector.get("type") == "scripted":
        return False
    if dev == "auto":
        try:
            import torch
            return torch.cuda.is_available()
        except Exception:
            return False
    return dev.startswith("cuda")


def mask_videos(inputs: list[str | Path], config: str | Path | None = None, overrides: dict | None = None,
                output_dir: str | Path | None = None, output: str | Path | None = None, recursive: bool = False,
                summary_path: str | Path | None = None, progress: ProgressFn | None = None,
                cancel: CancelFn | None = None, gpu_lock: bool = True, gpu_wait_timeout: float | None = None,
                detector=None) -> dict:
    """Mask one or many videos. `output` is only valid for a single input. Returns the batch summary
    (each item: input, output, status, report path, speed)."""
    ov = dict(overrides or {})
    if output_dir:
        ov["output_dir"] = str(output_dir)
    cfg = pipeline.PipelineConfig.load(config if config and Path(config).exists() else None, ov)
    files = pipeline.collect_inputs([str(p) for p in inputs], recursive)
    if output and len(files) != 1:
        raise ValueError("output= needs exactly one input")
    lease = GpuLease("video-worker", timeout=gpu_wait_timeout, progress=progress, cancel=cancel,
                     enabled=gpu_lock and detector is None and _uses_cuda(cfg))
    with lease:
        det = detector or pipeline.build_detector(cfg)
        if output:
            t0 = time.time()
            try:
                r = pipeline.process_video(files[0], cfg, det, Path(output), progress, cancel)
            except pipeline.Cancelled as exc:
                r = {"input": str(files[0]), "status": "cancelled", "error": str(exc)}
            item = {k: r.get(k) for k in ("input", "output", "status", "error", "report")} | {
                "speed_vs_realtime": (r.get("timing") or {}).get("speed_vs_realtime")}
            return {"results": [item], "counts": {item["status"]: 1}, "elapsed_s": round(time.time() - t0, 1),
                    "gpu_wait_s": round(lease.waited_s, 1)}
        sp = Path(summary_path) if summary_path else None
        if sp:
            sp.parent.mkdir(parents=True, exist_ok=True)
        s = pipeline.process_batch(files, cfg, det, sp, progress, cancel)
        s["gpu_wait_s"] = round(lease.waited_s, 1)
        return s


class _SubprocessJob:
    """Run a repo script as an isolated worker process; stdout/stderr go to a log file."""

    python = sys.executable

    def __init__(self, args: list[str], log_path: Path, progress: ProgressFn | None = None,
                 cancel: CancelFn | None = None, env: dict | None = None, extra_args: list[str] | None = None,
                 pass_fds: tuple[int, ...] = ()):
        """extra_args are appended to the script arguments (e.g. ["--no-gpu-lock"] when the caller already holds the
        GPU lease); pass_fds are inherited by the child (e.g. the lease's lock fd, so the GPU stays reserved for the
        child even if the parent dies)."""
        self.args, self.log_path, self.progress, self.cancel_hook = [*args, *(extra_args or [])], Path(log_path), progress, cancel
        self.pass_fds = tuple(pass_fds)
        self.env = {**os.environ, **(env or {})}
        self.proc: subprocess.Popen | None = None
        self.started = None

    def start(self) -> "_SubprocessJob":
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(self.log_path, "ab")
        # The child must react to SIGINT (clean cancel). A process started in the background by a non-interactive
        # shell has SIGINT ignored and children inherit that, so un-ignore it around the spawn (main thread only;
        # Studio workers install their own SIGINT handler, which exec resets to the default anyway).
        restore = None
        if threading.current_thread() is threading.main_thread() and signal.getsignal(signal.SIGINT) == signal.SIG_IGN:
            restore = signal.signal(signal.SIGINT, signal.SIG_DFL)
        try:
            self.proc = subprocess.Popen([self.python, "-u", *self.args], cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                                         env=self.env, start_new_session=True, pass_fds=self.pass_fds)
        finally:
            if restore is not None:
                signal.signal(signal.SIGINT, restore)
        self.started = time.time()
        self._emit({"stage": "started", "pid": self.proc.pid, "log": str(self.log_path)})
        return self

    def _emit(self, ev: dict) -> None:
        if self.progress:
            try:
                self.progress(ev)
            except Exception:
                pass

    def poll(self) -> int | None:
        return self.proc.poll() if self.proc else None

    def cancel(self, grace_s: float = 30.0) -> None:
        """SIGINT to the script's main process first (it stops cleanly; Ultralytics keeps the last completed epoch in
        last.pt), then SIGTERM, then SIGKILL to the whole process group (dataloader workers included)."""
        if not self.proc or self.proc.poll() is not None:
            return
        pid = self.proc.pid
        for send, sig, wait in ((os.kill, signal.SIGINT, grace_s), (os.killpg, signal.SIGTERM, 10),
                                (os.killpg, signal.SIGKILL, 5)):
            try:
                send(pid, sig)
            except ProcessLookupError:
                break
            try:
                self.proc.wait(wait)
                break
            except subprocess.TimeoutExpired:
                continue
        try:  # stragglers (dataloader workers) of the finished main process
            os.killpg(pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass

    def _tick(self) -> None:
        pass

    def wait(self, poll_s: float = 5.0) -> dict:
        if self.proc is None:
            self.start()
        while self.proc.poll() is None:
            if self.cancel_hook and self.cancel_hook():
                self.cancel()
                self._emit({"stage": "cancelled"})
                return {"status": "cancelled", "returncode": self.proc.returncode, "log": str(self.log_path)}
            self._tick()
            time.sleep(poll_s)
        self._tick()
        rc = self.proc.returncode
        res = {"status": "done" if rc == 0 else "error", "returncode": rc, "log": str(self.log_path),
               "elapsed_s": round(time.time() - self.started, 1)}
        res.update(self.result())
        self._emit({"stage": res["status"], **{k: v for k, v in res.items() if k != "eval"}})
        return res

    def result(self) -> dict:
        return {}


class TrainingJob(_SubprocessJob):
    """Training worker: TrainingJob("configs/mvp_train.yaml", progress=cb).wait() -> run record dict."""

    def __init__(self, config: str | Path = "configs/mvp_train.yaml", resume: bool = False,
                 progress: ProgressFn | None = None, cancel: CancelFn | None = None, python: str | None = None,
                 **kw):
        self.cfg = yaml.safe_load((REPO / config).read_text())
        self.run_dir = REPO / self.cfg["project"] / self.cfg["run_name"]
        args = ["scripts/train_mvp.py", "--config", str(config)] + (["--resume"] if resume else [])
        super().__init__(args, self.run_dir.parent / f"train_{self.cfg['run_name']}.log", progress, cancel, **kw)
        if python:
            self.python = python
        self._last_epoch = 0

    def _tick(self) -> None:
        rc = self.run_dir / "results.csv"
        if not rc.exists():
            return
        rows = list(csv.DictReader(open(rc)))
        if len(rows) > self._last_epoch:
            r = {k.strip(): v for k, v in rows[-1].items()}
            self._last_epoch = len(rows)
            num = {}
            for k, v in r.items():
                try:
                    num[k] = float(v)
                except (TypeError, ValueError):
                    pass
            self._emit({"stage": "epoch", "done": int(num.get("epoch", len(rows))), "total": self.cfg["train"].get("epochs"),
                        "metrics": {k: v for k, v in num.items() if k.startswith("metrics/")},
                        "losses": {k: v for k, v in num.items() if k.startswith(("train/", "val/"))},
                        "lr": {k: v for k, v in num.items() if k.startswith("lr/")}})

    def result(self) -> dict:
        p = self.run_dir / "run_record.json"
        return json.loads(p.read_text()) if p.exists() else {}


class EvalJob(_SubprocessJob):
    """Evaluate a checkpoint on the eval sets of a training config (GPU lease taken by the script)."""

    def __init__(self, weights: str | Path, config: str | Path = "configs/mvp_train.yaml",
                 progress: ProgressFn | None = None, cancel: CancelFn | None = None, python: str | None = None,
                 **kw):
        self.cfg = yaml.safe_load((REPO / config).read_text())
        self.run_dir = REPO / self.cfg["project"] / self.cfg["run_name"]
        super().__init__(["scripts/train_mvp.py", "--config", str(config), "--eval-only", str(weights)],
                         self.run_dir.parent / f"eval_{self.cfg['run_name']}.log", progress, cancel, **kw)
        if python:
            self.python = python

    def result(self) -> dict:
        p = self.run_dir / "eval.json"
        return {"eval": json.loads(p.read_text())} if p.exists() else {}


class DatasetBuildJob(_SubprocessJob):
    """Dataset builder worker (CPU): DatasetBuildJob(["all"]).wait(). Steps: logos frames synth real yaml all
    (+ preview). Progress: the builder's `PROGRESS {json}` log lines are emitted as {"stage": "build", ...}."""

    def __init__(self, steps: list[str], config: str | Path = "configs/mvp_dataset.yaml",
                 progress: ProgressFn | None = None, cancel: CancelFn | None = None, python: str | None = None,
                 log_path: str | Path | None = None, **kw):
        self.cfg = yaml.safe_load((REPO / config).read_text())
        out = REPO / self.cfg.get("output_root", "datasets/mvp")
        super().__init__(["scripts/dataset/build_mvp_dataset.py", "--config", str(config), *steps],
                         Path(log_path) if log_path else out / "build.log", progress, cancel, **kw)
        self.out = out / self.cfg.get("version", "")
        self._last_progress = None
        self._start_offset = self.log_path.stat().st_size if self.log_path.exists() else 0
        if python:
            self.python = python

    def _tick(self) -> None:
        """Emit every new PROGRESS line since the last tick (the log is append-only)."""
        try:
            with open(self.log_path, "rb") as fh:
                fh.seek(0, 2)
                end = fh.tell()
                if self._last_progress is None:          # log is opened in append mode: skip older runs
                    self._last_progress = self._start_offset
                fh.seek(self._last_progress)
                data = fh.read(end - self._last_progress)
        except OSError:
            return
        cut = data.rfind(b"\n") + 1                    # only complete lines
        self._last_progress += cut
        for line in data[:cut].decode(errors="replace").splitlines():
            if line.startswith("PROGRESS "):
                try:
                    self._emit({"stage": "build", **json.loads(line[9:])})
                except ValueError:
                    pass

    def result(self) -> dict:
        p = self.out / "dataset_manifest.json"
        return {"manifest": str(p)} if p.exists() else {}


class CompareJob(_SubprocessJob):
    """Checkpoint comparison worker around scripts/compare_checkpoints.py (false positives per background video on
    the logo-free synthetic test images). runs: {name: run_dir}; writes `out` JSON."""

    def __init__(self, runs: dict[str, str | Path], out: str | Path, dataset: str | Path | None = None,
                 imgsz: int = 960, progress: ProgressFn | None = None, cancel: CancelFn | None = None,
                 python: str | None = None, **kw):
        self.out = Path(out)
        args = ["scripts/compare_checkpoints.py", "--out", str(out), "--imgsz", str(imgsz)]
        for name, d in runs.items():
            args += ["--run", f"{name}={d}"]
        if dataset:
            args += ["--dataset", str(dataset)]
        super().__init__(args, self.out.with_suffix(".log"), progress, cancel, **kw)
        if python:
            self.python = python

    def result(self) -> dict:
        return {"compare": json.loads(self.out.read_text())} if self.out.exists() else {}

