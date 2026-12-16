"""Job handlers executed by Studio workers. Each handler only adapts GUI parameters to the shared MVP services.

  video            -> mvp.services.mask_videos         (video worker, GPU via scheduler)
  train / eval     -> mvp.services.TrainingJob/EvalJob (training worker, GPU via scheduler; scripts/train_mvp.py)
  dataset_import   -> studio.datasets (+ scripts/dataset/download_roboflow.py for Roboflow)   (cpu worker)
  dataset_validate -> studio.datasets.validate                                                 (cpu worker)
"""
from __future__ import annotations

import csv
import importlib.util
import json
import logging
import os
import shutil
import signal
import subprocess
import threading
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import yaml

from video_logo_masker.mvp import pipeline, services

from . import datasets as ds
from . import registry, system
from .db import DB
from .scheduler import GpuScheduler
from .settings import Settings

LOG = logging.getLogger("studio.jobs")

# test hooks (never set in production): fake detector for video jobs, fake subprocess job classes
DETECTOR_FACTORY = None

# GUI-exposed pipeline settings (dotted keys of configs/mvp_pipeline.yaml); anything else is rejected
VIDEO_KEYS = {
    "detector.conf", "detector.imgsz", "detector.device", "detector.half", "detector.batch_size",
    "sample_every_n_frames",
    "temporal.det_conf", "temporal.new_track_conf", "temporal.min_hits", "temporal.min_duration_s",
    "temporal.lost_timeout_s", "temporal.max_gap_s", "temporal.reacquire", "temporal.allow_position_change",
    "temporal.template_tracking", "temporal.verify_presence", "temporal.smooth_window",
    "temporal.box_pad_frac", "temporal.box_pad_px", "temporal.pre_pad_s", "temporal.post_pad_s",
    "mask_color", "mask.type", "mask.color", "mask.opacity", "mask.blur_strength", "mask.pixel_size",
    "mask.padding_px", "output_container", "output_suffix", "encode.video_codec", "encode.crf", "encode.preset",
    "encode.prefer_nvenc", "no_target_action", "overwrite", "validate_full_decode",
}
TRAIN_KEYS = {"epochs", "batch", "imgsz", "lr0", "lrf", "patience", "optimizer", "cos_lr", "close_mosaic", "mosaic",
              "mixup", "fliplr", "flipud", "hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "cache",
              "workers", "seed", "amp", "weight_decay", "warmup_epochs"}


class JobFailed(RuntimeError):
    pass


def parse_color(v) -> list[int]:
    if isinstance(v, str):
        h = v.lstrip("#")
        if len(h) != 6:
            raise ValueError(f"mask_color must be #rrggbb, got {v!r}")
        return [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    c = [int(x) for x in v]
    if len(c) != 3 or not all(0 <= x <= 255 for x in c):
        raise ValueError("mask_color must be 3 values 0..255")
    return c


def video_overrides(opts: dict | None, weights: str | Path) -> dict:
    opts = dict(opts or {})
    bad = set(opts) - VIDEO_KEYS
    if bad:
        raise ValueError(f"unsupported settings: {sorted(bad)}")
    if "mask_color" in opts:
        opts["mask_color"] = parse_color(opts["mask_color"])
    mk = {k.split(".", 1)[1]: v for k, v in opts.items() if k.startswith("mask.")}
    if mk:
        from video_logo_masker.mvp.masking import MaskSettings, to_hex
        MaskSettings(**mk).validate()   # raises ValueError with a readable message
        if "mask.color" in opts:
            opts["mask.color"] = to_hex(opts["mask.color"])
    opts["detector.weights"] = str(weights)
    return opts


def load_pipeline_cfg(s: Settings, overrides: dict) -> pipeline.PipelineConfig:
    return pipeline.PipelineConfig.load(s.pipeline_config if s.pipeline_config.exists() else None, overrides)


class JobContext:
    """Progress / status / cancel plumbing between a handler and the DB (writes are throttled)."""

    def __init__(self, db: DB, s: Settings, job: dict, stop=lambda: False):
        self.db, self.s, self.job, self.id, self.stop = db, s, job, job["id"], stop
        self.state: dict = dict(job.get("progress") or {})
        self._t_write = 0.0
        self._t_cancel = 0.0
        self._cancel = False
        self._status = job["status"]
        self._wait_reason = None
        self.sched = GpuScheduler(s.gpu)

    def cancelled(self) -> bool:
        if self.stop():
            return True
        if not self._cancel and time.time() - self._t_cancel > 1.0:
            self._t_cancel = time.time()
            self._cancel = self.db.cancel_requested(self.id)
        return self._cancel

    def update(self, status: str | None = None, force: bool = False, **progress) -> None:
        self.state.update(progress)
        changed = status is not None and status != self._status
        if changed:
            self._status = status
        if changed or force or time.time() - self._t_write > 0.5:
            self._t_write = time.time()
            self.db.update_job(self.id, progress=self.state, **({"status": status} if changed else {}))

    def event(self, msg: str, level: str = "info") -> None:
        LOG.log(logging.WARNING if level == "warning" else logging.INFO, "job %s: %s", self.id, msg)
        self.db.event(self.id, msg, level)

    def waiting(self, info: dict) -> None:
        reason = (info.get("reason"), (info.get("holder") or {}).get("pid"))
        if reason != self._wait_reason:
            self._wait_reason = reason
            if info.get("reason") == "vram":
                self.event(f"waiting for GPU: only {info.get('free_mb'):.0f} MB VRAM free, need {info.get('need_mb'):.0f} MB")
            else:
                h = info.get("holder") or {}
                self.event(f"waiting for GPU: held by {h.get('owner', 'unknown')} (pid {h.get('pid', '?')})")
        self.update("waiting_gpu", gpu_wait=info)

    def running(self) -> None:
        self.state.pop("gpu_wait", None)
        self.update("running", force=True)

    def need_mb(self, default_mb: float) -> float:
        """VRAM admission threshold: the per-job override (Queue page) or the per-kind setting."""
        j = self.db.job(self.id) or {}
        return float(j.get("vram_need_mb") or default_mb)

    def turn(self) -> dict | None:
        from . import scheduler
        pol = (self.db.kv_get("scheduler") or {}).get("policy", scheduler.DEFAULT_POLICY)
        me = self.db.job(self.id)
        waiting = self.db.q("select * from jobs where status='waiting_gpu' and id != ?", (self.id,))
        return scheduler.ahead_of(pol, me, waiting, time.time())

    @contextmanager
    def gpu(self, owner: str, need_mb: float, uses_gpu: bool = True):
        """Single-GPU admission: queue policy turn -> GPU lease -> free-VRAM check; records wait/run/VRAM history."""
        if not uses_gpu:
            yield None
            return
        t0 = time.time()
        with self.sched.acquire(owner, lambda: self.need_mb(need_mb), self.waiting, self.cancelled,
                                turn=self.turn) as lease:
            hist = {"need_mb": self.need_mb(need_mb), "wait_s": round(time.time() - t0, 1), "samples": [], "peak_vram_mb": None,
                    "avg_util": None, "owner": owner}
            done = threading.Event()
            t_run = time.time()

            def sample():
                utils, last_write = [], 0.0
                while not done.is_set():
                    g = system.gpu_stats(self.s.gpu.get("index", 0), max_age_s=0) or {}
                    if "vram_used_mb" in g:
                        hist["peak_vram_mb"] = max(hist["peak_vram_mb"] or 0, g["vram_used_mb"])
                        utils.append(g["util"])
                        hist["avg_util"] = round(sum(utils) / len(utils), 1)
                        hist["samples"].append([round(time.time() - t_run, 1), g["vram_used_mb"], g["util"]])
                        if len(hist["samples"]) > 400:
                            hist["samples"] = hist["samples"][::2]
                    hist["run_s"] = round(time.time() - t_run, 1)
                    if time.time() - last_write > 15:
                        last_write = time.time()
                        self.db.update_job(self.id, gpu=hist)
                    done.wait(3)
            th = threading.Thread(target=sample, daemon=True)
            th.start()
            try:
                yield lease
            finally:
                done.set()
                th.join(timeout=10)
                hist["run_s"] = round(time.time() - t_run, 1)
                self.db.update_job(self.id, gpu=hist)


# ----------------------------------------------------------------------------------------------------- video ----
def handle_video(ctx: JobContext, p: dict) -> dict:
    s, db = ctx.s, ctx.db
    m = registry.model(db, p["model_id"])
    if m is None or not Path(m["path"]).exists():
        raise JobFailed(f"model {p.get('model_id')} not found")
    ov = video_overrides(p.get("settings"), m["path"])
    cfg = load_pipeline_cfg(s, ov)
    files = pipeline.collect_inputs(p["inputs"], bool(p.get("recursive")))
    if not files:
        raise JobFailed("no supported video files in the selection")
    out_dir = Path(p.get("output_dir") or s.output_dir)
    n = len(files)
    ctx.update(videos_total=n, videos_done=0, fraction=0.0, current=None, items=[])
    detector = DETECTOR_FACTORY() if DETECTOR_FACTORY else None
    uses_gpu = detector is None and services._uses_cuda(cfg)
    stage_w = {"probe": (0.0, 0.0), "analyze": (0.0, 0.55), "verify": (0.55, 0.6), "render": (0.6, 0.95),
               "validate": (0.95, 1.0), "done": (1.0, 1.0)}
    idx = {"i": 0}

    def progress(ev: dict) -> None:
        st = ev.get("stage")
        if st == "batch":
            idx["i"] = ev.get("done") or 0
            ctx.update(videos_done=idx["i"], current=ev.get("video"), stage="starting")
            return
        if st == "gpu_wait":
            return
        lo, hi = stage_w.get(st, (None, None))
        frac = ev.get("fraction")
        vf = lo + (hi - lo) * (frac or 0) if lo is not None else None
        upd = {"current": ev.get("video", ctx.state.get("current")), "stage": st}
        if vf is not None:
            upd["video_fraction"] = round(vf, 4)
            upd["fraction"] = round((idx["i"] + vf) / n, 4)
        if st == "done":
            upd["videos_done"] = idx["i"] + 1
        ctx.update(**upd)

    t0 = time.time()
    with ctx.gpu("studio-video-worker", s.gpu["vram_video_mb"], uses_gpu):
        ctx.running()
        ctx.event(f"processing {n} video(s) with {m['name']} -> {out_dir}")
        summary = services.mask_videos(files, config=s.pipeline_config if s.pipeline_config.exists() else None,
                                       overrides=ov, output_dir=out_dir,
                                       summary_path=ctx.s.sub("jobs") / f"job_{ctx.id}_summary.json",
                                       progress=progress, cancel=ctx.cancelled, gpu_lock=False, detector=detector)
    items = []
    for r in summary["results"]:
        rep = {}
        if r.get("report") and Path(r["report"]).exists():
            rep = json.loads(Path(r["report"]).read_text())
        elapsed = (rep.get("timing") or {}).get("total_s")
        eid = db.exec("insert into exports(job_id, input, output, status, error, report, model, model_sha, config, "
                      "elapsed_s, speed, created) values(?,?,?,?,?,?,?,?,?,?,?,?)",
                      (ctx.id, r.get("input"), r.get("output"), r.get("status"), r.get("error"), r.get("report"),
                       m["name"], m["sha256"], json.dumps(ov), elapsed, r.get("speed_vs_realtime"), time.time()))
        items.append({**r, "export_id": eid})
    ctx.update(videos_done=n, fraction=1.0, items=items, force=True)
    return {"counts": summary.get("counts"), "results": items, "elapsed_s": round(time.time() - t0, 1),
            "gpu_wait_s": round(time.time() - t0 - summary.get("elapsed_s", 0), 1), "output_dir": str(out_dir),
            "model": {"id": m["id"], "name": m["name"], "sha256": m["sha256"]}}


# -------------------------------------------------------------------------------------------- train / eval ----
# Training / evaluation run scripts/train_mvp.py through mvp.services while the *worker* holds the GPU lease: the
# lock fd is passed to the child (pass_fds) so the GPU stays reserved even if the worker dies, and the script is told
# not to take the lease itself (--no-gpu-lock).
TRAINING_JOB_CLS = services.TrainingJob
EVAL_JOB_CLS = services.EvalJob
COMPARE_JOB_CLS = services.CompareJob
BUILD_JOB_CLS = services.DatasetBuildJob
LEASED = ["--no-gpu-lock"]


def _eval_sets(rows: list[dict], exp_dir: Path) -> dict:
    sets = {}
    for d in rows:
        splits = ds.split_dirs(Path(d["path"]))
        extra = [sp for sp in splits if sp not in ("train", "val")] or (["val"] if "val" in splits else [])
        for sp in extra:
            y = {"path": d["path"], "names": {0: ds.CLASS_NAME},
                 "train": "images/train" if "train" in splits else f"images/{sp}", "val": f"images/{sp}"}
            p = exp_dir / "eval_sets" / f"{d['name']}__{sp}.yaml"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(yaml.safe_dump(y, sort_keys=False))
            sets[f"{d['name']}:{sp}"] = str(p)
    return sets


def prepare_experiment(db: DB, s: Settings, p: dict) -> Path:
    name = registry.slug(p["name"])
    exp = s.home / "experiments" / name
    if exp.exists():
        raise ValueError(f"experiment {name!r} already exists")
    rows = [registry.dataset(db, int(i)) for i in p["dataset_ids"]]
    if not rows or any(r is None or r["status"] != "ready" for r in rows):
        raise ValueError("select one or more ready datasets")
    train_dirs = [str(Path(r["path"]) / "images" / "train") for r in rows if "train" in ds.split_dirs(Path(r["path"]))]
    val_dirs = [str(Path(r["path"]) / "images" / "val") for r in rows if "val" in ds.split_dirs(Path(r["path"]))]
    if not train_dirs or not val_dirs:
        raise ValueError("the selected datasets need at least one train split and one val split")
    base_m = registry.model(db, int(p["base_model_id"]))
    if base_m is None or not Path(base_m["path"]).exists():
        raise ValueError("base checkpoint not found")
    hp = dict(p.get("hyperparameters") or {})
    bad = set(hp) - TRAIN_KEYS
    if bad:
        raise ValueError(f"unsupported hyperparameters: {sorted(bad)}")
    base = yaml.safe_load(s.train_config.read_text())
    exp.mkdir(parents=True)
    (exp / "data.yaml").write_text(yaml.safe_dump({"names": {0: ds.CLASS_NAME}, "train": train_dirs, "val": val_dirs},
                                                  sort_keys=False))
    fps = {r["id"]: registry.dataset_fingerprint(Path(r["path"])) for r in rows}
    (exp / "dataset_manifest.json").write_text(json.dumps({
        "datasets": [{"id": r["id"], "name": r["name"], "path": r["path"], "kind": r["kind"], "source": r["source"],
                      "counts": ds.quick_counts(Path(r["path"])), "fingerprint": fps[r["id"]]} for r in rows],
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, indent=1, default=str))
    cfg = {"run_name": name, "project": str(s.home / "experiments"), "model": base_m["path"],
           "data": str(exp / "data.yaml"), "eval_sets": _eval_sets(rows, exp),
           "release_checkpoint": str(s.sub("models") / f"{name}.pt"),
           "min_free_vram_mb": int(s.gpu["vram_train_mb"]), "monitor_interval_s": 10,
           "fp_conf": base.get("fp_conf", 0.25), "train": {**base.get("train", {}), **hp},
           "studio": {"dataset_ids": [r["id"] for r in rows], "dataset_names": [r["name"] for r in rows],
                      "dataset_fingerprints": [fps[r["id"]] for r in rows], "base_model": base_m["name"],
                      "base_model_id": base_m["id"], "base_model_sha256": base_m["sha256"]}}
    path = exp / "train.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as fh:
        return [{k.strip(): v.strip() for k, v in r.items() if k} for r in csv.DictReader(fh)]


def training_metrics(run_dir: Path) -> dict:
    rows = _read_csv(run_dir / "results.csv")
    num = []
    for r in rows:
        d = {}
        for k, v in r.items():
            try:
                d[k] = float(v)
            except (TypeError, ValueError):
                pass
        num.append(d)
    res = []
    for r in _read_csv(run_dir / "resources.csv"):
        d = {"time": r.get("time")}
        for k in ("vram_used_mb", "gpu_util", "temp_c", "power_w", "ram_available_mb"):
            try:
                d[k] = float(r.get(k))
            except (TypeError, ValueError):
                d[k] = None
        res.append(d)
    return {"epochs": num, "resources": res[-500:]}


def _tail(path: Path, n: int = 25) -> str:
    try:
        return "\n".join(Path(path).read_text(errors="replace").splitlines()[-n:])
    except OSError:
        return ""


def handle_train(ctx: JobContext, p: dict) -> dict:
    s, db = ctx.s, ctx.db
    cfg_path = Path(p["config"])
    cfg = yaml.safe_load(cfg_path.read_text())
    resume = bool(p.get("resume"))
    job = TRAINING_JOB_CLS(config=cfg_path, resume=resume, progress=None, cancel=ctx.cancelled, python=s.python,
                           extra_args=LEASED)
    run_dir = job.run_dir
    if resume and not (run_dir / "weights" / "last.pt").exists():
        raise JobFailed(f"nothing to resume: {run_dir}/weights/last.pt missing")
    total = cfg["train"].get("epochs")
    ctx.update(run_dir=str(run_dir), log=str(job.log_path), epochs=total, epoch=0, fraction=0.0, force=True)
    db.update_job(ctx.id, log_path=str(job.log_path))

    def progress(ev: dict) -> None:
        if ev.get("stage") == "started":
            ctx.update(child_pid=ev.get("pid"), force=True)
            ctx.event(f"training process started (pid {ev.get('pid')}), log {ev.get('log')}")
        elif ev.get("stage") == "epoch":
            done = ev.get("done") or 0
            ctx.update(epoch=done, epochs=ev.get("total"), metrics=ev.get("metrics"), losses=ev.get("losses"),
                       lr=ev.get("lr"), fraction=round(done / (ev.get("total") or 1), 4))
    job.progress = progress
    need = ctx.need_mb(s.gpu["vram_train_mb"])
    if (db.job(ctx.id) or {}).get("vram_need_mb") and cfg.get("min_free_vram_mb") != need:
        cfg["min_free_vram_mb"] = int(need)       # the trainer re-checks free VRAM itself: keep both in agreement
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    with ctx.gpu("studio-training", s.gpu["vram_train_mb"]) as lease:
        ctx.running()
        if lease is not None and lease._fh is not None:
            job.pass_fds = (lease._fh.fileno(),)
        ctx.event(("resuming" if resume else "starting") + f" training {cfg['run_name']} ({total} epochs)")
        res = job.wait(poll_s=3)
    if res["status"] == "cancelled":
        ctx.event("training cancelled; last completed epoch saved in weights/last.pt (use Resume)")
        return {"status": "cancelled", "run_dir": str(run_dir), "resumable": (run_dir / "weights" / "last.pt").exists()}
    if res["status"] != "done":
        raise JobFailed(f"training exited with code {res.get('returncode')}. Log tail:\n{_tail(job.log_path)}")
    rel = Path(res.get("release_checkpoint") or cfg["release_checkpoint"])
    ckpt = rel if rel.is_absolute() else services.REPO / rel
    epochs = training_metrics(run_dir)["epochs"]
    best = max(epochs, key=lambda r: r.get("metrics/mAP50-95(B)", 0)) if epochs else {}
    mid = registry.register_model(db, ckpt, cfg["run_name"], {"eval": res.get("eval"), "val_best": best,
                                                               "train_seconds": res.get("train_seconds")},
                                  {"run_dir": str(run_dir), "config": str(cfg_path), **(cfg.get("studio") or {}),
                                   "imgsz": cfg["train"].get("imgsz")}, ctx.id, s)
    ctx.event(f"checkpoint registered as model #{mid}: {ckpt}")
    return {"status": "done", "model_id": mid, "checkpoint": str(ckpt), "run_dir": str(run_dir),
            "eval": res.get("eval"), "train_seconds": res.get("train_seconds"),
            "peak_vram_mb": res.get("peak_vram_used_mb_nvidia_smi")}


def handle_eval(ctx: JobContext, p: dict) -> dict:
    s, db = ctx.s, ctx.db
    m = registry.model(db, int(p["model_id"]))
    rows = [registry.dataset(db, int(i)) for i in p["dataset_ids"]]
    if m is None or any(r is None for r in rows):
        raise JobFailed("model or dataset not found")
    exp = s.sub("evals") / f"eval_{ctx.id}"
    exp.mkdir(parents=True, exist_ok=True)
    imgsz = (m.get("meta") or {}).get("imgsz") or yaml.safe_load(s.train_config.read_text())["train"].get("imgsz", 960)
    cfg = {"run_name": exp.name, "project": str(exp.parent), "eval_sets": _eval_sets(rows, exp), "fp_conf": 0.25,
           "train": {"imgsz": imgsz}}
    cfg_path = exp / "eval.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    job = EVAL_JOB_CLS(m["path"], config=cfg_path, cancel=ctx.cancelled, python=s.python, extra_args=LEASED)
    db.update_job(ctx.id, log_path=str(job.log_path))
    job.progress = lambda ev: ctx.update(child_pid=ev.get("pid"), force=True) if ev.get("stage") == "started" else None
    with ctx.gpu("studio-evaluation", s.gpu["vram_eval_mb"]) as lease:
        ctx.running()
        if lease is not None and lease._fh is not None:
            job.pass_fds = (lease._fh.fileno(),)
        res = job.wait(poll_s=3)
    if res["status"] == "cancelled":
        return {"status": "cancelled"}
    if res["status"] != "done":
        raise JobFailed(f"evaluation exited with code {res.get('returncode')}. Log tail:\n{_tail(job.log_path)}")
    ev = res.get("eval")
    metrics = m.get("metrics") or {}
    metrics.setdefault("evals", []).append({"job_id": ctx.id, "datasets": [r["name"] for r in rows], "eval": ev,
                                            "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    db.exec("update models set metrics=? where id=?", (json.dumps(metrics), m["id"]))
    return {"status": "done", "eval": ev, "model_id": m["id"]}


# ------------------------------------------------------------------------------------------------ datasets ----
def _load_roboflow_module(s: Settings):
    path = s.repo / "scripts" / "dataset" / "download_roboflow.py"
    spec = importlib.util.spec_from_file_location("studio_download_roboflow", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _scrub(text: str) -> str:
    key = os.environ.get("ROBOFLOW_API_KEY")
    return text.replace(key, "***") if key else text


def handle_dataset_import(ctx: JobContext, p: dict) -> dict:
    s, db = ctx.s, ctx.db
    name = registry.slug(p["name"])
    dest = s.home / "datasets" / name
    if dest.exists() or db.one("select id from datasets where name=?", (name,)):
        raise JobFailed(f"dataset {name!r} already exists")
    dest.mkdir(parents=True)
    did = db.exec("insert into datasets(name, kind, path, source, status, created, job_id) values(?,?,?,?,?,?,?)",
                  (name, "imported", str(dest), json.dumps({"type": p["source"]}), "importing", time.time(), ctx.id))
    ctx.running()
    try:
        src = p["source"]
        if src == "folder":
            root = ds.find_root(Path(p["path"]).expanduser())
            source = {"type": "folder", "path": str(Path(p["path"]).expanduser().resolve())}
        elif src == "zip":
            zp = Path(p["path"]).expanduser()
            orig = dest / "original"
            orig.mkdir()
            kept = orig / zp.name
            ctx.update(stage="copy_archive")
            shutil.copy2(zp, kept)                     # the original archive is preserved byte-for-byte
            ctx.update(stage="extract")
            root = ds.extract_zip(kept, orig / "extracted")
            source = {"type": "zip", "path": str(zp.resolve()), "kept_copy": str(kept), "sha256": registry.sha256(kept)}
            if p.get("delete_upload") and s.sub("uploads") in zp.resolve().parents:
                zp.unlink()                            # temporary browser upload only; the kept copy remains
        elif src == "roboflow":
            if not os.environ.get("ROBOFLOW_API_KEY"):
                raise JobFailed("ROBOFLOW_API_KEY is not set in the worker environment")
            mod = _load_roboflow_module(s)
            key = os.environ["ROBOFLOW_API_KEY"]
            ws, proj = p["workspace"].strip(), p["project"].strip()
            ctx.update(stage="download")
            try:
                ver = int(p.get("version") or mod.latest_version(ws, proj, key))
                root = mod.download(ws, proj, ver, key, dest / "original")
            except SystemExit as exc:
                raise JobFailed(_scrub(str(exc))) from None
            except Exception as exc:
                raise JobFailed(_scrub(f"Roboflow download failed: {exc}")) from None
            prov = root / "PROVENANCE.json"
            source = {"type": "roboflow", "project": f"{ws}/{proj}", "version": ver,
                      "provenance": json.loads(prov.read_text()) if prov.exists() else None}
        else:
            raise JobFailed(f"unknown source {src!r}")
        ctx.event(f"converting {root} -> {dest} (all kept classes -> logo_watermark)")
        info = ds.convert(root, dest, p.get("keep_classes"), float(p.get("val_frac", 0.1)), 42,
                          progress=lambda ev: ctx.update(stage="convert", done=ev["done"], total=ev["total"],
                                                         fraction=round(0.6 * ev["done"] / max(1, ev["total"]), 4)),
                          cancel=ctx.cancelled)
        val = ds.validate(dest, progress=lambda ev: ctx.update(stage="validate", done=ev["done"], total=ev["total"],
                                                               fraction=round(0.6 + 0.4 * ev["done"] / max(1, ev["total"]), 4)),
                          cancel=ctx.cancelled)
        db.exec("update datasets set source=?, class_map=?, stats=?, status='ready' where id=?",
                (json.dumps(source), json.dumps(info), json.dumps({"counts": ds.quick_counts(dest), "validation": val}),
                 did))
        ctx.event(f"dataset {name} ready: {info['splits']}")
        return {"dataset_id": did, "splits": info["splits"], "validation_ok": val["ok"],
                "duplicates": {k: v for k, v in val["duplicates"].items() if k != "examples"}}
    except BaseException:
        db.exec("update datasets set status='error' where id=?", (did,))
        raise


def handle_dataset_validate(ctx: JobContext, p: dict) -> dict:
    d = registry.dataset(ctx.db, int(p["dataset_id"]))
    if d is None:
        raise JobFailed("dataset not found")
    ctx.running()
    val = ds.validate(Path(d["path"]), progress=lambda ev: ctx.update(stage="validate", done=ev["done"],
                                                                      total=ev["total"],
                                                                      fraction=round(ev["done"] / max(1, ev["total"]), 4)),
                      cancel=ctx.cancelled)
    stats = d.get("stats") or {}
    stats.update(counts=ds.quick_counts(Path(d["path"])), validation=val)
    ctx.db.exec("update datasets set stats=? where id=?", (json.dumps(stats), d["id"]))
    return {"dataset_id": d["id"], "ok": val["ok"], "totals": val["totals"],
            "duplicates": {k: v for k, v in val["duplicates"].items() if k != "examples"}}


def handle_dataset_analyze(ctx: JobContext, p: dict) -> dict:
    from . import analytics
    d = registry.dataset(ctx.db, int(p["dataset_id"]))
    if d is None:
        raise JobFailed("dataset not found")
    ctx.running()
    a = analytics.analyze(Path(d["path"]), cancel=ctx.cancelled, near_bits=int(p.get("near_bits", 4)),
                          progress=lambda ev: ctx.update(stage=ev["stage"], done=ev["done"], total=ev["total"],
                                                         fraction=round(0.9 * ev["done"] / max(1, ev["total"]), 4)))
    out = ctx.s.sub("analytics") / f"dataset_{d['id']}.json"
    out.write_text(json.dumps(a))
    stats = registry.dataset(ctx.db, d["id"]).get("stats") or {}
    stats["analytics"] = {**analytics.summary(a), "path": str(out), "job_id": ctx.id}
    ctx.db.exec("update datasets set stats=? where id=?", (json.dumps(stats), d["id"]))
    ctx.event(f"analytics for {d['name']}: {a['images']} images, {a['duplicates']['clusters']} near-duplicate clusters, "
              f"issues {a['issues']['counts']}")
    return {"dataset_id": d["id"], **analytics.summary(a)}


def handle_compare(ctx: JobContext, p: dict) -> dict:
    """False positives per background video for 2+ runs (scripts/compare_checkpoints.py on the GPU)."""
    from . import experiments
    s = ctx.s
    runs = {}
    for rid in p["run_ids"]:
        try:
            d = experiments.run_dir(s, rid)
        except KeyError:
            raise JobFailed(f"run {rid} not found") from None
        if not (d / "weights" / "best.pt").exists():
            raise JobFailed(f"{d.name} has no weights/best.pt")
        runs[d.name] = str(d)
    out = s.sub("compare") / f"compare_{ctx.id}.json"
    job = COMPARE_JOB_CLS(runs, out, dataset=p["dataset"], imgsz=int(p.get("imgsz", 960)), cancel=ctx.cancelled,
                          python=s.python, extra_args=LEASED)
    ctx.db.update_job(ctx.id, log_path=str(job.log_path))
    job.progress = lambda ev: ctx.update(child_pid=ev.get("pid"), force=True) if ev.get("stage") == "started" else None
    with ctx.gpu("studio-compare", s.gpu["vram_eval_mb"]) as lease:
        ctx.running()
        ctx.update(stage="predict", fraction=0.05, force=True)
        if lease is not None and lease._fh is not None:
            job.pass_fds = (lease._fh.fileno(),)
        res = job.wait(poll_s=2)
    if res["status"] == "cancelled":
        return {"status": "cancelled"}
    if res["status"] != "done":
        raise JobFailed(f"comparison exited with code {res.get('returncode')}. Log tail:\n{_tail(job.log_path)}")
    return {"status": "done", "out": str(out), "runs": list(runs)}


# ----------------------------------------------------------------------------------------- dataset builds ----
def _build_progress(ctx: JobContext, ev: dict, lo: float = 0.0, hi: float = 1.0) -> None:
    if ev.get("stage") == "started":
        ctx.update(child_pid=ev.get("pid"), force=True)
    elif ev.get("stage") == "build":
        upd = {"step": ev.get("step")}
        if ev.get("total"):
            upd.update(done=ev.get("done"), total=ev.get("total"), split=ev.get("split"),
                       fraction=round(lo + (hi - lo) * ev["done"] / max(1, ev["total"]), 4))
        ctx.update(**upd)


def handle_dataset_preview(ctx: JobContext, p: dict) -> dict:
    from . import builds
    s = ctx.s
    out = s.sub("builds") / f"preview_{ctx.id}"
    cfg_path = builds.write_config(p["config"], out / "config.yaml", out, "sample")
    ctx.running()
    job = BUILD_JOB_CLS(["preview"], config=cfg_path, cancel=ctx.cancelled, python=s.python,
                        log_path=out / "build.log")
    ctx.db.update_job(ctx.id, log_path=str(job.log_path))
    job.progress = lambda ev: _build_progress(ctx, ev)
    res = job.wait(poll_s=0.5)
    if res["status"] == "cancelled":
        return {"status": "cancelled"}
    sheet = out / "sample" / "_preview" / "sheet.jpg"
    if res["status"] != "done" or not sheet.exists():
        raise JobFailed(f"preview failed (exit {res.get('returncode')}). Log tail:\n{_tail(job.log_path)}")
    meta = json.loads((out / "sample" / "_preview" / "preview.json").read_text())
    return {"status": "done", "sheet": str(sheet), "samples": len(meta["samples"]), "positive": meta["positive"],
            "frames_available": meta["frames_available"], "logos_available": meta["logos_available"]}


def handle_dataset_build(ctx: JobContext, p: dict) -> dict:
    from . import builds
    s, db = ctx.s, ctx.db
    name = registry.slug(p["name"])
    dest = s.home / "datasets" / name
    if dest.exists() or db.one("select id from datasets where name=?", (name,)):
        raise JobFailed(f"dataset {name!r} already exists")
    cfg_path = builds.write_config(p["config"], s.sub("builds") / name / "config.yaml", s.home / "datasets", name)
    did = db.exec("insert into datasets(name, kind, path, source, status, created, job_id) values(?,?,?,?,?,?,?)",
                  (name, "built", str(dest), json.dumps({"type": "synthetic", "config": str(cfg_path),
                                                         "steps": p["steps"]}), "building", time.time(), ctx.id))
    ctx.running()
    job = BUILD_JOB_CLS(p["steps"], config=cfg_path, cancel=ctx.cancelled, python=s.python,
                        log_path=s.sub("builds") / name / "build.log")
    db.update_job(ctx.id, log_path=str(job.log_path))
    job.progress = lambda ev: _build_progress(ctx, ev, 0.0, 0.95)
    ctx.event(f"building synthetic dataset {name}: steps {' '.join(p['steps'])}, counts "
              f"{p['config']['synthetic']['counts']}, seed {p['config'].get('seed')}")
    try:
        res = job.wait(poll_s=1)
    except BaseException:
        db.exec("update datasets set status='error' where id=?", (did,))
        raise
    if res["status"] == "cancelled":
        shutil.rmtree(dest, ignore_errors=True)          # partial output created by this job only
        db.exec("delete from datasets where id=?", (did,))
        ctx.event(f"build cancelled: removed the partial dataset folder {dest}")
        return {"status": "cancelled"}
    if res["status"] != "done" or not (dest / "data.yaml").exists():
        db.exec("update datasets set status='error' where id=?", (did,))
        raise JobFailed(f"dataset build failed (exit {res.get('returncode')}). Log tail:\n{_tail(job.log_path)}")
    man = json.loads((dest / "dataset_manifest.json").read_text())
    src = {"type": "synthetic", "config": str(cfg_path), "manifest": str(dest / "dataset_manifest.json"),
           "steps": p["steps"], "leakage_violations": man.get("leakage_violations")}
    db.exec("update datasets set source=?, class_map=?, stats=?, status='ready' where id=?",
            (json.dumps(src), json.dumps({"names": man.get("class_names"), "splits": man.get("splits")}),
             json.dumps({"counts": ds.quick_counts(dest)}), did))
    ctx.update(step="done", fraction=1.0, force=True)
    aid = db.create_job("dataset_analyze", {"dataset_id": did, "near_bits": 4}, f"Analyze {name}")
    ctx.event(f"dataset {name} registered (id {did}): {man.get('splits')}; analytics queued as job #{aid}")
    return {"status": "done", "dataset_id": did, "splits": man.get("splits"), "config": str(cfg_path),
            "leakage_violations": man.get("leakage_violations"), "analyze_job": aid}


HANDLERS = {"video": handle_video, "train": handle_train, "eval": handle_eval, "compare": handle_compare,
            "dataset_import": handle_dataset_import, "dataset_validate": handle_dataset_validate,
            "dataset_analyze": handle_dataset_analyze, "dataset_preview": handle_dataset_preview,
            "dataset_build": handle_dataset_build}


def stop_orphan_child(job: dict) -> None:
    """After a worker crash, stop a still-running training/eval child so job state matches reality (SIGINT lets
    Ultralytics keep last.pt, so the run stays resumable)."""
    pid = (job.get("progress") or {}).get("child_pid")
    if not pid:
        return
    try:
        os.killpg(int(pid), signal.SIGINT)
    except (ProcessLookupError, PermissionError, OSError):
        pass
