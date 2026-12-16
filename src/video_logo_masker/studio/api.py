"""FastAPI backend for Video Logo Masking Studio.

Request handlers only validate input, read state and enqueue jobs; all long work runs in the worker processes
(studio.worker). Live updates are pushed over the /ws WebSocket. The built React app (frontend/dist) is served at /.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import time
from contextlib import asynccontextmanager
from pathlib import Path

import yaml
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from video_logo_masker.mvp import media, pipeline

from . import datasets as ds
from . import experiments, jobs, preview, registry, system
from . import settings as settings_mod
from .db import ACTIVE, DB

WORKER_STALE_S = 15
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


class InspectReq(BaseModel):
    path: str


class ImportReq(BaseModel):
    source: str = Field(pattern="^(folder|zip|roboflow)$")
    name: str
    path: str | None = None
    workspace: str | None = None
    project: str | None = None
    version: int | None = None
    keep_classes: list[int] | None = None
    val_frac: float = Field(0.1, ge=0.0, le=0.5)
    delete_upload: bool = False


class TrainReq(BaseModel):
    name: str
    dataset_ids: list[int]
    base_model_id: int
    hyperparameters: dict = {}


class EvalReq(BaseModel):
    dataset_ids: list[int]


class AnalyzeReq(BaseModel):
    near_bits: int = Field(4, ge=0, le=12)


class CompareFpReq(BaseModel):
    run_ids: list[str]
    imgsz: int = Field(960, ge=320, le=1920)


class ApproveReq(BaseModel):
    note: str | None = None


class ModelInfoReq(BaseModel):
    notes: str | None = None
    tags: list[str] | None = None


class PriorityReq(BaseModel):
    priority: int = Field(ge=-100, le=100)


class MoveReq(BaseModel):
    direction: str = Field(pattern="^(up|down)$")


class VramReq(BaseModel):
    vram_need_mb: float | None = Field(None, ge=0, le=200000)


class SchedulerReq(BaseModel):
    policy: str


class BuildReq(BaseModel):
    name: str | None = None
    synthetic: dict = {}
    seed: int | None = None
    videos: list[str] = []
    logo_sources: list[str] = []
    include_real: bool = False
    include_roboflow: bool = False
    preview_count: int = 24


class ProcessReq(BaseModel):
    inputs: list[str]
    recursive: bool = False
    model_id: int | None = None
    settings: dict = {}
    output_dir: str | None = None


def _check_writable_dir(p: Path) -> None:
    q = p
    while not q.exists():
        q = q.parent
    if not q.is_dir() or not os.access(q, os.W_OK):
        raise HTTPException(400, f"output folder is not writable: {p}")


def create_app(s: settings_mod.Settings | None = None) -> FastAPI:
    s = s or settings_mod.load()
    db = DB(s.db_path)

    @asynccontextmanager
    async def lifespan(_app):
        await run_in_threadpool(registry.sync_models, db, s)
        await run_in_threadpool(registry.sync_datasets, db, s)
        yield

    app = FastAPI(title="Video Logo Masking Studio", version="0.1.0", lifespan=lifespan)
    app.state.settings, app.state.db = s, db

    def bad(msg: str, code: int = 400):
        raise HTTPException(code, msg)

    # --------------------------------------------------------------------------------------------- system ----
    def workers() -> dict:
        out = {}
        for r in db.kv_prefix("worker:"):
            v = r["value"] or {}
            alive = (not v.get("stopped")) and time.time() - (v.get("ts") or 0) < WORKER_STALE_S
            out[v.get("queue", r["key"][7:])] = {**v, "alive": alive}
        return out

    @app.get("/api/health")
    def health():
        return {"ok": True, "workers": workers()}

    @app.get("/api/system")
    def system_stats():
        return {**system.snapshot(s.gpu["index"], s.home), "workers": workers()}

    @app.get("/api/config")
    def config():
        return s.to_public()

    @app.get("/api/dashboard")
    def dashboard():
        dss = registry.datasets(db)
        imgs = 0
        for d in dss:
            for v in ((d.get("stats") or {}).get("counts") or {}).values():
                imgs += v.get("images", 0)
        ex = db.q("select status, count(*) n from exports group by status")
        last_train = db.one("select * from jobs where kind='train' order by id desc limit 1")
        return {"datasets": {"count": len(dss), "images": imgs, "ready": sum(d["status"] == "ready" for d in dss)},
                "active_model": registry.active_model(db, s),
                "models": {"trained": len([m for m in registry.models(db) if m["kind"] == "trained"])},
                "training": last_train,
                "exports": {r["status"]: r["n"] for r in ex},
                "active_jobs": db.q("select * from jobs where status in (%s) order by id" % ",".join("?" * len(ACTIVE)),
                                    ACTIVE),
                "recent_events": db.events(None, 25), "workers": workers()}

    @app.get("/api/fs")
    def fs(path: str | None = None, show: str = "all"):
        p = Path(path).expanduser() if path else (s.input_dirs[0] if s.input_dirs and s.input_dirs[0].is_dir()
                                                   else Path.home())
        if not p.is_dir():
            bad(f"not a directory: {p}")
        entries = []
        try:
            items = sorted(p.iterdir(), key=lambda q: (not q.is_dir(), q.name.lower()))
        except PermissionError:
            bad(f"permission denied: {p}", 403)
        for q in items:
            if q.name.startswith("."):
                continue
            if q.is_dir():
                t = "dir"
            elif q.suffix.lower() in media.INPUT_EXTENSIONS:
                t = "video"
            elif q.suffix.lower() == ".zip":
                t = "zip"
            else:
                t = "file"
            if show != "all" and t not in ("dir", show):
                continue
            try:
                size = q.stat().st_size if t != "dir" else None
            except OSError:
                size = None
            entries.append({"name": q.name, "path": str(q), "type": t, "size": size})
        return {"path": str(p.resolve()), "parent": str(p.resolve().parent), "entries": entries[:2000],
                "shortcuts": [str(x) for x in [*s.input_dirs, s.output_dir, s.home / "datasets", Path.home()]
                              if x.exists()]}

    # ------------------------------------------------------------------------------------------------ jobs ----
    @app.get("/api/jobs")
    def list_jobs(kind: str | None = None, limit: int = 50):
        return db.jobs(kind, limit)

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: int):
        j = db.job(job_id) or bad("job not found", 404)
        j["events"] = db.events(job_id, 100)
        return j

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: int):
        return db.request_cancel(job_id) or bad("job not found", 404)

    # ------------------------------------------------------------------------------------- GPU queue ----
    def _queued_or_waiting(job_id: int) -> dict:
        j = db.job(job_id) or bad("job not found", 404)
        if j["status"] not in ("queued", "waiting_gpu"):
            bad(f"job is {j['status']}: only queued or GPU-waiting jobs can be re-prioritised")
        return j

    @app.get("/api/scheduler")
    def get_scheduler():
        from . import scheduler
        cur = (db.kv_get("scheduler") or {}).get("policy", scheduler.DEFAULT_POLICY)
        return {"policy": cur, "policies": scheduler.POLICIES, "gpu_kinds": list(scheduler.GPU_KINDS),
                "vram_defaults_mb": {"train": s.gpu["vram_train_mb"], "eval": s.gpu["vram_eval_mb"],
                                     "compare": s.gpu["vram_eval_mb"], "video": s.gpu["vram_video_mb"]},
                "check_vram": s.gpu.get("check_vram", True)}

    @app.put("/api/scheduler")
    def put_scheduler(req: SchedulerReq):
        from . import scheduler
        if req.policy not in scheduler.POLICIES:
            bad(f"unknown policy {req.policy!r}")
        db.kv_set("scheduler", {"policy": req.policy, "ts": time.time()})
        return get_scheduler()

    @app.get("/api/queue")
    def queue_view():
        from . import scheduler
        sch = get_scheduler()
        pol = sch["policy"]
        act = db.q("select * from jobs where status in (%s)" % ",".join("?" * len(ACTIVE)), ACTIVE)
        hist = db.q("select * from jobs where gpu is not null and status not in (%s) order by id desc limit 40"
                    % ",".join("?" * len(ACTIVE)), ACTIVE)
        typical = {}
        for k in scheduler.GPU_KINDS:
            peaks = [h["gpu"].get("peak_vram_mb") for h in hist if h["kind"] == k and h["gpu"].get("peak_vram_mb")]
            typical[k] = {"peak_vram_mb_max": max(peaks) if peaks else None, "runs": len(peaks)}
        now = time.time()
        rows = []
        for q in ("train", "video", "cpu"):
            qj = [j for j in act if j["queue"] == q]
            running = [j for j in qj if j["status"] != "queued"]
            queued = sorted([j for j in qj if j["status"] == "queued"],
                            key=lambda j: (-(j.get("priority") or 0), j["seq"] if j.get("seq") is not None else j["id"], j["id"]))
            for pos, j in enumerate(running + queued):
                gpu = j["kind"] in scheduler.GPU_KINDS
                default = sch["vram_defaults_mb"].get(j["kind"])
                waiting = [w for w in act if w["status"] == "waiting_gpu"]
                rows.append({**{k: j.get(k) for k in ("id", "kind", "queue", "status", "title", "priority", "created",
                                                      "started", "updated", "vram_need_mb", "gpu")},
                             "position": pos, "uses_gpu": gpu,
                             "need_mb": (j.get("vram_need_mb") or default) if gpu else None,
                             "gpu_wait": (j.get("progress") or {}).get("gpu_wait"),
                             "ahead": scheduler.ahead_of(pol, j, waiting, now) if j["status"] == "waiting_gpu" else None,
                             "fraction": (j.get("progress") or {}).get("fraction")})
        gpu_order = sorted([r for r in rows if r["uses_gpu"] and r["status"] in ("queued", "waiting_gpu")],
                           key=lambda r: scheduler.queue_key(pol, {**r, "seq": None}))
        return {**sch, "jobs": rows, "gpu_order": [r["id"] for r in gpu_order], "typical": typical,
                "system": system.snapshot(s.gpu["index"], s.home),
                "history": [{k: h.get(k) for k in ("id", "kind", "title", "status", "created", "started", "finished",
                                                   "priority", "vram_need_mb", "gpu")} for h in hist]}

    @app.post("/api/jobs/{job_id}/priority")
    def set_priority(job_id: int, req: PriorityReq):
        _queued_or_waiting(job_id)
        db.update_job(job_id, priority=req.priority)
        db.event(job_id, f"priority set to {req.priority}")
        return db.job(job_id)

    @app.post("/api/jobs/{job_id}/move")
    def move(job_id: int, req: MoveReq):
        j = db.job(job_id) or bad("job not found", 404)
        if j["status"] != "queued":
            bad("only queued jobs can be moved (running/GPU-waiting jobs keep their place; change priority instead)")
        return db.move_job(job_id, req.direction)

    @app.post("/api/jobs/{job_id}/vram")
    def set_vram(job_id: int, req: VramReq):
        j = _queued_or_waiting(job_id)
        from . import scheduler
        if j["kind"] not in scheduler.GPU_KINDS:
            bad("this job does not use the GPU")
        db.update_job(job_id, vram_need_mb=req.vram_need_mb)
        db.event(job_id, f"VRAM admission need set to {req.vram_need_mb or 'default'} MB")
        return db.job(job_id)

    @app.get("/api/jobs/{job_id}/log")
    def job_log(job_id: int, tail: int = 200):
        j = db.job(job_id) or bad("job not found", 404)
        p = Path(j["log_path"]) if j.get("log_path") else None
        if not p or not p.exists():
            return {"path": str(p) if p else None, "lines": []}
        with open(p, "rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - 256 * 1024))
            data = ANSI.sub("", fh.read().decode(errors="replace"))
        # progress bars rewrite a line with \r: keep only the final state of each line
        lines = [seg for l in data.split("\n") if (seg := l.split("\r")[-1] if l.split("\r")[-1].strip() else
                 next((s for s in reversed(l.split("\r")) if s.strip()), "")).strip()]
        return {"path": str(p), "lines": [jobs._scrub(l) for l in lines[-tail:]]}

    # -------------------------------------------------------------------------------------------- datasets ----
    @app.get("/api/datasets")
    def list_datasets():
        registry.sync_datasets(db, s)
        return registry.datasets(db)

    # ---------------------------------------------------------------------------- synthetic dataset builds ----
    @app.get("/api/builds/defaults")
    def build_defaults():
        from . import builds
        return builds.defaults(s)

    def _build_cfg(req: BuildReq) -> dict:
        from . import builds
        body = req.model_dump()
        if req.seed is None:
            body.pop("seed")
        try:
            return builds.validate(s, body)
        except (ValueError, TypeError, KeyError) as exc:
            bad(str(exc))

    @app.post("/api/builds/preview")
    def build_preview(req: BuildReq):
        cfg = _build_cfg(req)
        jid = db.create_job("dataset_preview", {"config": cfg}, f"Preview synthetic samples (seed {cfg.get('seed')})")
        return db.job(jid)

    @app.get("/api/builds/preview/{job_id}/sheet.jpg")
    def build_sheet(job_id: int):
        j = db.job(job_id) or bad("job not found", 404)
        p = (j.get("result") or {}).get("sheet")
        if j["kind"] != "dataset_preview" or not p or not Path(p).exists():
            bad("no preview sheet for this job", 404)
        return FileResponse(p, media_type="image/jpeg")

    @app.post("/api/builds")
    def build_dataset(req: BuildReq):
        from . import builds
        if not req.name:
            bad("give the dataset a name")
        name = registry.slug(req.name)
        if db.one("select id from datasets where name=?", (name,)) or (s.home / "datasets" / name).exists():
            bad(f"a dataset named {name!r} already exists")
        if db.one("select id from jobs where kind='dataset_build' and status in (%s) and params like ?"
                  % ",".join("?" * len(ACTIVE)), (*ACTIVE, f'%"name": "{name}"%')):
            bad(f"a build of {name!r} is already queued")
        cfg = _build_cfg(req)
        jid = db.create_job("dataset_build", {"name": name, "config": cfg, "steps": builds.steps(req.model_dump())},
                            f"Build synthetic dataset {name}")
        return db.job(jid)

    @app.delete("/api/datasets/{dataset_id}")
    def remove_dataset(dataset_id: int):
        """Delete a dataset built/imported into the Studio folder (record + files). Linked datasets are refused."""
        try:
            r = registry.delete_dataset(db, s, dataset_id, _active_jobs())
        except KeyError:
            bad("dataset not found", 404)
        except ValueError as exc:
            bad(str(exc))
        db.event(None, f"dataset #{dataset_id} ({r['name']}) deleted")
        return r

    @app.get("/api/datasets/{dataset_id}")
    def get_dataset(dataset_id: int):
        d = registry.dataset(db, dataset_id) or bad("dataset not found", 404)
        if Path(d["path"]).exists():
            d["splits"] = list(ds.split_dirs(Path(d["path"])))
        return d

    @app.post("/api/datasets/inspect")
    def inspect_dataset(req: InspectReq):
        p = Path(req.path).expanduser()
        if p.is_file() and p.suffix.lower() == ".zip":
            return {"zip": True, "path": str(p), "size": p.stat().st_size,
                    "note": "ZIP contents are inspected and converted by the import job"}
        try:
            return ds.inspect(p)
        except ds.DatasetError as exc:
            bad(str(exc))

    @app.post("/api/datasets/upload")
    async def upload_zip(file: UploadFile = File(...)):
        if not (file.filename or "").lower().endswith(".zip"):
            bad("only .zip uploads are supported")
        dest = s.sub("uploads") / f"{int(time.time())}_{registry.slug(Path(file.filename).name)}"
        with open(dest, "wb") as fh:
            while chunk := await file.read(1 << 20):
                fh.write(chunk)
        if not ds.zipfile.is_zipfile(dest):
            dest.unlink()
            bad("uploaded file is not a valid ZIP archive")
        return {"path": str(dest), "size": dest.stat().st_size}

    @app.post("/api/datasets/import")
    def import_dataset(req: ImportReq):
        try:
            name = registry.slug(req.name)
        except ValueError as exc:
            bad(str(exc))
        if db.one("select id from datasets where name=?", (name,)) or (s.home / "datasets" / name).exists():
            bad(f"a dataset named {name!r} already exists")
        if req.source in ("folder", "zip"):
            if not req.path:
                bad("path is required")
            p = Path(req.path).expanduser()
            if req.source == "folder":
                if not p.is_dir():
                    bad(f"folder not found: {p}")
                try:
                    ds.find_root(p)
                except ds.DatasetError as exc:
                    bad(str(exc))
            elif not (p.is_file() and ds.zipfile.is_zipfile(p)):
                bad(f"not a ZIP archive: {p}")
        else:
            if not (req.workspace and req.project):
                bad("workspace and project are required for Roboflow")
            if not os.environ.get("ROBOFLOW_API_KEY"):
                bad("ROBOFLOW_API_KEY is not set in the Studio environment (export it before scripts/studio.sh)")
        params = req.model_dump()
        params["name"] = name
        label = req.path or f"{req.workspace}/{req.project}"
        jid = db.create_job("dataset_import", params, f"Import {req.source}: {name} ({Path(label).name})")
        return db.job(jid)

    @app.post("/api/datasets/{dataset_id}/validate")
    def validate_dataset(dataset_id: int):
        d = registry.dataset(db, dataset_id) or bad("dataset not found", 404)
        jid = db.create_job("dataset_validate", {"dataset_id": dataset_id}, f"Validate {d['name']}")
        return db.job(jid)

    @app.post("/api/datasets/{dataset_id}/analyze")
    def analyze_dataset(dataset_id: int, req: AnalyzeReq | None = None):
        d = registry.dataset(db, dataset_id) or bad("dataset not found", 404)
        if d["status"] != "ready":
            bad("dataset is not ready")
        for j in db.q("select * from jobs where kind='dataset_analyze' and status in (%s)" % ",".join("?" * len(ACTIVE)),
                      ACTIVE):
            if (j.get("params") or {}).get("dataset_id") == dataset_id:
                return j
        jid = db.create_job("dataset_analyze", {"dataset_id": dataset_id, "near_bits": (req or AnalyzeReq()).near_bits},
                            f"Analyze {d['name']}")
        return db.job(jid)

    @app.get("/api/datasets/{dataset_id}/analytics")
    def dataset_analytics(dataset_id: int):
        d = registry.dataset(db, dataset_id) or bad("dataset not found", 404)
        p = ((d.get("stats") or {}).get("analytics") or {}).get("path")
        if not p or not Path(p).exists():
            bad("not analyzed yet", 404)
        return FileResponse(p, media_type="application/json")

    @app.get("/api/datasets/{dataset_id}/samples")
    def dataset_samples(dataset_id: int, split: str = "train", offset: int = 0, limit: int = Query(48, le=200),
                        which: str = "all", shuffle: int = 0):
        d = registry.dataset(db, dataset_id) or bad("dataset not found", 404)
        try:
            return ds.samples(Path(d["path"]), split, offset, limit, which, shuffle)
        except ds.DatasetError as exc:
            bad(str(exc))

    @app.get("/api/datasets/{dataset_id}/image/{split}/{name}")
    def dataset_image(dataset_id: int, split: str, name: str):
        d = registry.dataset(db, dataset_id) or bad("dataset not found", 404)
        if "/" in name or "/" in split or ".." in name or ".." in split:
            bad("invalid name")
        p = Path(d["path"]) / "images" / split / name
        if not p.is_file():
            bad("image not found", 404)
        return FileResponse(p)

    # ---------------------------------------------------------------------------------------------- models ----
    def _active_jobs() -> list[dict]:
        return db.q("select * from jobs where status in (%s)" % ",".join("?" * len(ACTIVE)), ACTIVE)

    @app.get("/api/models")
    def list_models(include_deleted: bool = False):
        registry.sync_models(db, s)
        act = registry.active_model(db, s)
        rows = registry.models(db, include_deleted)
        for r in rows:
            r["active"] = bool(act and act["id"] == r["id"])
        return rows

    @app.get("/api/models/history")
    def model_history(limit: int = 100):
        return registry.model_events(db, None, limit)

    @app.post("/api/models/rollback")
    def rollback_model():
        try:
            r = registry.rollback(db, s)
        except ValueError as exc:
            bad(str(exc))
        db.event(None, f"rollback: {r['from']['name']} -> {(r['active'] or {}).get('name', 'none')}")
        return r

    @app.get("/api/models/{model_id}")
    def get_model(model_id: int):
        registry.ensure_versions(db, s)
        m = db.one("select * from models where id=?", (model_id,)) or bad("model not found", 404)
        act = registry.active_model(db, s)
        m["active"] = bool(act and act["id"] == m["id"])
        m["exists"] = Path(m["path"]).exists()
        chain, cur, seen = [], m, {m["id"]}
        while cur and cur.get("parent_id") and cur["parent_id"] not in seen:
            cur = db.one("select id, name, version, kind, sha256, parent_id, deleted from models where id=?",
                         (cur["parent_id"],))
            if cur:
                seen.add(cur["id"])
                chain.append(cur)
        m["ancestors"] = chain
        m["children"] = db.q("select id, name, version, kind, deleted, approved from models where parent_id=?", (model_id,))
        m["events"] = registry.model_events(db, model_id)
        m["delete_blockers"] = registry.delete_blockers(db, s, m, _active_jobs()) if not m.get("deleted") else ["deleted"]
        m["size_bytes"] = Path(m["path"]).stat().st_size if m["exists"] else None
        return m

    @app.patch("/api/models/{model_id}")
    def edit_model(model_id: int, req: ModelInfoReq):
        try:
            return registry.update_info(db, model_id, req.notes, req.tags)
        except KeyError:
            bad("model not found", 404)
        except ValueError as exc:
            bad(str(exc))

    @app.post("/api/models/{model_id}/approve")
    def approve_model(model_id: int, req: ApproveReq | None = None):
        try:
            m = registry.approve(db, model_id, s, (req or ApproveReq()).note)
        except KeyError:
            bad("model not found", 404)
        except ValueError as exc:
            bad(str(exc))
        db.event(None, f"model {m['name']} approved for inference")
        return m

    @app.delete("/api/models/{model_id}")
    def remove_model(model_id: int, delete_file: bool = False):
        """Remove a model from the registry (safe-delete rules in registry.delete_blockers; never the active/approved
        model). Studio-trained checkpoints lose their file; scanned/pretrained weights keep it unless delete_file=true.
        The registry row stays as a tombstone so lineage and history remain readable."""
        try:
            r = registry.delete_model(db, s, model_id, _active_jobs(), delete_file)
        except KeyError:
            bad("model not found", 404)
        except ValueError as exc:
            bad(str(exc))
        db.event(None, f"model #{model_id} deleted" + (" (checkpoint file deleted)" if r["file_deleted"] else ""))
        return r

    def _model_file(model_id: int) -> dict:
        m = registry.model(db, model_id) or bad("model not found", 404)
        if not Path(m["path"]).exists():
            bad("checkpoint file missing on disk", 404)
        return m

    def _dl_name(m: dict, ext: str) -> str:
        return f"{m['name']}" + (f"_v{m['version']}" if m.get("version") else "") + ext

    @app.get("/api/models/{model_id}/download")
    def download_model(model_id: int):
        m = _model_file(model_id)
        return FileResponse(m["path"], filename=_dl_name(m, ".pt"), media_type="application/octet-stream")

    @app.get("/api/models/{model_id}/bundle")
    def model_bundle(model_id: int):
        """ZIP: checkpoint + model_card.json (version, sha256, lineage, metrics, notes) + the run's config/metrics files."""
        import zipfile
        m = _model_file(model_id)
        card = {k: m.get(k) for k in ("id", "name", "version", "sha256", "kind", "created", "metrics", "lineage", "notes",
                                      "tags", "approved", "meta")}
        card["exported"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        tmp = s.sub("tmp") / f"bundle_{model_id}_{int(time.time() * 1000)}.zip"
        run = Path((m.get("lineage") or {}).get("run_dir") or (m.get("meta") or {}).get("run_dir") or "/nonexistent")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(m["path"], _dl_name(m, ".pt"))
            zf.writestr("model_card.json", json.dumps(card, indent=1, default=str))
            for f in ("args.yaml", "train.yaml", "results.csv", "eval.json", "run_record.json", "dataset_manifest.json",
                      "data.yaml", "resources.csv"):
                if (run / f).is_file():
                    zf.write(run / f, f"run/{f}")
        return FileResponse(tmp, filename=_dl_name(m, "_bundle.zip"), media_type="application/zip",
                            background=BackgroundTask(tmp.unlink, missing_ok=True))

    # ----------------------------------------------------------------------------------------- experiments ----
    @app.get("/api/experiments")
    def list_experiments():
        return experiments.list_runs(db, s)

    @app.delete("/api/experiments/{rid}")
    def remove_experiment(rid: str):
        """Delete a Studio experiment folder (not runs from run_dirs); blocked while in use or while a model came from it."""
        try:
            r = experiments.delete_run(db, s, rid, _active_jobs())
        except KeyError:
            bad("experiment not found", 404)
        except ValueError as exc:
            bad(str(exc))
        db.event(None, f"experiment {rid} deleted")
        return r

    @app.get("/api/experiments/compare")
    def compare_experiments(ids: str):
        try:
            return experiments.compare(db, s, [x for x in ids.split(",") if x])
        except KeyError as exc:
            bad(f"run not found: {exc}", 404)
        except ValueError as exc:
            bad(str(exc))

    @app.post("/api/experiments/compare-fp")
    def compare_fp(req: CompareFpReq):
        if len(req.run_ids) < 1:
            bad("pick at least one run")
        for rid in req.run_ids:
            try:
                d = experiments.run_dir(s, rid)
            except KeyError:
                bad(f"run not found: {rid}", 404)
            if not (d / "weights" / "best.pt").exists():
                bad(f"{d.name} has no weights/best.pt (training did not finish)")
        dset = s.asset_root / "datasets" / "mvp" / "logo_watermark_v1"
        if not (dset / "synthetic_test.jsonl").exists():
            bad(f"{dset}/synthetic_test.jsonl not found: the false-positive check needs the MVP synthetic test set")
        jid = db.create_job("compare", {"run_ids": req.run_ids, "dataset": str(dset), "imgsz": req.imgsz},
                            "False positives per video: " + ", ".join(r.split(":", 1)[-1] for r in req.run_ids))
        return db.job(jid)

    @app.post("/api/models/{model_id}/evaluate")
    def evaluate_model(model_id: int, req: EvalReq):
        m = registry.model(db, model_id) or bad("model not found", 404)
        if not req.dataset_ids or any(registry.dataset(db, i) is None for i in req.dataset_ids):
            bad("select one or more datasets")
        jid = db.create_job("eval", {"model_id": model_id, "dataset_ids": req.dataset_ids}, f"Evaluate {m['name']}")
        return db.job(jid)

    # -------------------------------------------------------------------------------------------- training ----
    @app.get("/api/train/defaults")
    def train_defaults():
        base = yaml.safe_load(s.train_config.read_text())
        return {"train": base.get("train", {}), "keys": sorted(jobs.TRAIN_KEYS), "min_free_vram_mb": s.gpu["vram_train_mb"]}

    @app.post("/api/train")
    def start_training(req: TrainReq):
        hp = req.hyperparameters
        rules = {"epochs": (1, 1000), "batch": (-1, 256), "imgsz": (320, 1920), "lr0": (1e-6, 1.0),
                 "patience": (0, 1000), "workers": (0, 32)}
        for k, (lo, hi) in rules.items():
            if k in hp and not (lo <= float(hp[k]) <= hi):
                bad(f"{k} must be between {lo} and {hi}")
        if "imgsz" in hp and int(hp["imgsz"]) % 32:
            bad("imgsz must be a multiple of 32")
        if "batch" in hp and int(hp["batch"]) == 0:
            bad("batch must be -1 (auto) or >= 1")
        try:
            cfg_path = jobs.prepare_experiment(db, s, req.model_dump())
        except (ValueError, KeyError) as exc:
            bad(str(exc))
        jid = db.create_job("train", {"config": str(cfg_path), "name": registry.slug(req.name),
                                      "dataset_ids": req.dataset_ids, "base_model_id": req.base_model_id,
                                      "hyperparameters": hp}, f"Train {registry.slug(req.name)}")
        return db.job(jid)

    @app.post("/api/jobs/{job_id}/resume")
    def resume_training(job_id: int):
        j = db.job(job_id) or bad("job not found", 404)
        if j["kind"] != "train":
            bad("only training jobs can be resumed")
        if j["status"] in ACTIVE:
            bad("job is still active")
        cfg = Path(j["params"]["config"])
        run = s.home / "experiments" / yaml.safe_load(cfg.read_text())["run_name"]
        if not (run / "weights" / "last.pt").exists():
            bad("no weights/last.pt to resume from (training did not finish an epoch)")
        if db.one("select id from jobs where kind='train' and status in (%s) and params like ?" % ",".join("?" * len(ACTIVE)),
                  (*ACTIVE, f'%"config": "{cfg}"%')):
            bad("this experiment already has an active job")
        jid = db.create_job("train", {**j["params"], "resume": True}, f"Resume {j['params'].get('name')}",
                            parent_id=job_id)
        return db.job(jid)

    @app.get("/api/jobs/{job_id}/metrics")
    def job_metrics(job_id: int):
        j = db.job(job_id) or bad("job not found", 404)
        run = (j.get("progress") or {}).get("run_dir")
        if not run and j["kind"] == "train":
            run = str(s.home / "experiments" / yaml.safe_load(Path(j["params"]["config"]).read_text())["run_name"])
        if not run:
            return {"epochs": [], "resources": []}
        return jobs.training_metrics(Path(run))

    # ---------------------------------------------------------------------------------------------- videos ----
    @app.get("/api/process/defaults")
    def process_defaults():
        cfg = yaml.safe_load(s.pipeline_config.read_text()) if s.pipeline_config.exists() else {}
        flat = {}
        for k in jobs.VIDEO_KEYS:
            node = cfg
            for part in k.split("."):
                node = node.get(part) if isinstance(node, dict) else None
            if node is not None:
                flat[k] = node
        from video_logo_masker.mvp.masking import MaskSettings, to_hex
        dm = MaskSettings()   # fill mask.* defaults the YAML may not list (older configs: only mask_color)
        for f in ("type", "color", "opacity", "blur_strength", "pixel_size", "padding_px"):
            flat.setdefault(f"mask.{f}", getattr(dm, f))
        if "mask_color" in flat:   # legacy key wins, as in PipelineConfig.load
            flat["mask.color"] = flat.pop("mask_color")
        try:
            flat["mask.color"] = to_hex(flat["mask.color"])
        except ValueError:
            flat["mask.color"] = "#ffffff"
        return {"settings": flat, "output_dir": str(s.output_dir), "containers": ["same", *[c.lstrip(".") for c in media.CONTAINERS]],
                "input_extensions": sorted(media.INPUT_EXTENSIONS)}

    @app.get("/api/process/mask_preview")
    def mask_preview(path: str | None = None, t: float | None = None, type: str = "solid", color: str = "#ffffff",
                     opacity: float = 1.0, blur_strength: float = 20, pixel_size: int = 16, padding_px: int = 0):
        """One-frame preview of the mask style (JPEG). With `path`: a frame of that video, masked at the target box of
        its latest export (else an example box in the top-right corner). Without: a synthetic sample."""
        from video_logo_masker.mvp.masking import MaskSettings, apply_frame, pad_box
        import cv2
        import numpy as np
        try:
            m = MaskSettings(type=type, color=color, opacity=opacity, blur_strength=blur_strength,
                             pixel_size=pixel_size, padding_px=padding_px).validate()
        except ValueError as exc:
            bad(str(exc))
        box, src_w, where = None, None, "example"
        if path:
            vp = Path(path).expanduser()
            if not vp.is_file():
                bad("file not found", 404)
            try:
                info = media.probe(vp, count_frames=False)
            except Exception as exc:
                bad(f"not a readable video: {exc}")
            src_w = info.width
            ex = db.one("select report from exports where input=? and status='masked' order by id desc limit 1",
                        (str(vp.resolve()),))
            rep = {}
            if ex and ex.get("report") and Path(ex["report"]).exists():
                try:
                    rep = json.loads(Path(ex["report"]).read_text())
                except Exception:
                    rep = {}
            tgt = next((x for x in rep.get("sites") or [] if x.get("is_target")), None)
            if tgt:
                box, where = [int(v) for v in tgt["box"]], "target of the last export"
                if t is None:
                    t = preview.default_time(rep)
            try:
                img = preview.grab(vp, info.duration * 0.3 if t is None else t)
            except Exception as exc:
                bad(str(exc), 500)
        else:  # synthetic sample: textured background + a "LOGO" badge
            yy, xx = np.mgrid[0:270, 0:480]
            img = np.dstack([(xx * 0.5) % 256, (yy * 0.9) % 256, ((xx + yy) * 0.3) % 256]).astype(np.uint8)
            cv2.rectangle(img, (300, 24), (452, 88), (40, 40, 200), -1)
            cv2.putText(img, "LOGO", (318, 72), cv2.FONT_HERSHEY_DUPLEX, 1.3, (255, 255, 255), 2, cv2.LINE_AA)
            box, src_w, where = [300, 24, 452, 88], 480, "sample"
        h, w = img.shape[:2]
        sc = w / (src_w or w)
        if box is None:   # example box where channel logos usually sit
            box = [int(w * 0.80 / sc), int(h * 0.05 / sc), int(w * 0.95 / sc), int(h * 0.15 / sc)]
        b = pad_box(box, m.padding_px, (int(w / sc), int(h / sc)))
        bs = [int(round(v * sc)) for v in b]
        out = apply_frame(img, bs, m, scale=sc)
        crop = out[max(0, bs[1] - 60):bs[3] + 60, max(0, bs[0] - 90):bs[2] + 90]
        marked = out.copy()   # outline the box on the overview only (the zoom shows the pure result)
        cv2.rectangle(marked, (bs[0] - 2, bs[1] - 2), (bs[2] + 1, bs[3] + 1), (0, 215, 255), max(1, int(round(2 / sc)) if sc < 1 else 2))
        full = cv2.resize(marked, (480, int(480 * h / w)), interpolation=cv2.INTER_AREA)
        zoom = cv2.resize(crop, (int(crop.shape[1] * full.shape[0] / crop.shape[0]), full.shape[0]),
                          interpolation=cv2.INTER_NEAREST if m.type == "pixelate" else cv2.INTER_LINEAR)
        sheet = np.hstack([full, np.full((full.shape[0], 6, 3), 255, np.uint8), zoom[:, :480]])
        return Response(preview.jpeg(sheet, 960), media_type="image/jpeg",
                        headers={"Cache-Control": "no-store", "X-Mask-Box": where, "X-Mask-Summary": m.summary()})

    @app.get("/api/videos/probe")
    def probe(path: str):
        p = Path(path).expanduser()
        if not p.is_file():
            bad("file not found", 404)
        try:
            return media.probe(p, count_frames=False).to_dict()
        except Exception as exc:
            bad(f"not a readable video: {exc}")

    @app.post("/api/process")
    def process(req: ProcessReq):
        if not req.inputs:
            bad("select at least one video or folder")
        for p in req.inputs:
            if not Path(p).expanduser().exists():
                bad(f"input not found: {p}")
        try:
            files = pipeline.collect_inputs(req.inputs, req.recursive)
        except FileNotFoundError as exc:
            bad(f"input not found: {exc}")
        if not files:
            bad("no supported video files in the selection")
        m = registry.model(db, req.model_id) if req.model_id else registry.active_model(db, s)
        if m is None:
            bad("no model selected and no approved model")
        if m["kind"] != "trained":
            bad("pick a trained logo_watermark checkpoint (COCO-pretrained YOLO11 weights do not detect logos)")
        if not Path(m["path"]).exists():
            bad(f"checkpoint missing on disk: {m['path']}")
        out_dir = Path(req.output_dir).expanduser() if req.output_dir else s.output_dir
        if not out_dir.is_absolute():
            out_dir = s.repo / out_dir
        _check_writable_dir(out_dir)
        try:
            ov = jobs.video_overrides(req.settings, m["path"])
            jobs.load_pipeline_cfg(s, ov)
        except (ValueError, TypeError) as exc:
            bad(f"invalid settings: {exc}")
        jid = db.create_job("video", {"inputs": req.inputs, "recursive": req.recursive, "model_id": m["id"],
                                      "settings": req.settings, "output_dir": str(out_dir), "files": [str(f) for f in files]},
                            f"Mask {len(files)} video(s)" if len(files) > 1 else f"Mask {files[0].name}")
        return db.job(jid)

    # --------------------------------------------------------------------------------------------- exports ----
    def _export(eid: int) -> dict:
        e = db.one("select * from exports where id=?", (eid,)) or bad("export not found", 404)
        return e

    def _report(e: dict) -> dict:
        if e.get("report") and Path(e["report"]).exists():
            return json.loads(Path(e["report"]).read_text())
        return {}

    @app.get("/api/exports")
    def list_exports(limit: int = 200, status: str | None = None):
        if status:
            return db.q("select * from exports where status=? order by id desc limit ?", (status, limit))
        return db.q("select * from exports order by id desc limit ?", (limit,))

    @app.delete("/api/exports/{eid}")
    def remove_export(eid: int, delete_files: bool = True):
        """Remove a History row and (by default) its output video + sidecars when they live in the Studio folder."""
        try:
            r = registry.delete_export(db, s, eid, delete_files)
        except KeyError:
            bad("export not found", 404)
        except ValueError as exc:
            bad(str(exc))
        db.event(None, f"export #{eid} deleted")
        return r

    @app.get("/api/exports/{eid}")
    def get_export(eid: int):
        e = _export(eid)
        r = _report(e)
        e["report_data"] = {k: r.get(k) for k in ("source", "target", "segments", "encode", "timing", "status",
                                                   "output_note", "config")}
        e["report_data"]["sites"] = [{k: x.get(k) for k in ("site_id", "box", "hits", "static", "verified", "coverage",
                                                            "final_score", "is_target")} for x in r.get("sites") or []]
        v = r.get("validation") or {}
        e["report_data"]["validation"] = {k: v.get(k) for k in ("ok", "errors", "warnings", "output")}
        e["output_exists"] = bool(e.get("output") and Path(e["output"]).exists())
        e["default_time"] = preview.default_time(r) if r else 0
        return e

    @app.get("/api/exports/{eid}/preview")
    def export_preview(eid: int, which: str = "after", t: float | None = None):
        e = _export(eid)
        r = _report(e)
        t = preview.default_time(r) if t is None else t
        if which == "after":
            if not e.get("output") or not Path(e["output"]).exists():
                bad("output video not found", 404)
            src = Path(e["output"])
        else:
            src = Path(e["input"])
        try:
            img = preview.grab(src, t)
            if which == "regions":
                srcinfo = r.get("source") or {}
                img = preview.annotate(img, r.get("sites") or [], (srcinfo.get("width"), srcinfo.get("height"))
                                       if srcinfo.get("width") else None)
            return Response(preview.jpeg(img), media_type="image/jpeg", headers={"Cache-Control": "max-age=60"})
        except Exception as exc:
            bad(str(exc), 500)

    @app.get("/api/exports/{eid}/diagnostics")
    def export_diagnostics(eid: int):
        from . import diag
        e = _export(eid)
        r = _report(e)
        if not r:
            bad("this export has no report.json", 404)
        sc = diag.load_sidecar(r)
        out = {"export_id": eid, "status": r.get("status"), "source": r.get("source"), "segments": r.get("segments"),
               "target": r.get("target"), "analysis": r.get("analysis"), "explain": diag.explain(r),
               "timings": diag.timings(r), "timing": r.get("timing"), "tracks": r.get("tracks"),
               "report_path": e.get("report"), "has_timeline": sc is not None,
               "mask": (r.get("config") or {}).get("mask") or {"type": "solid", "color_rgb": (r.get("config") or {})
                                                                .get("mask_color_rgb", [255, 255, 255]), "legacy": True}}
        if sc:
            out.update(timeline=sc["timeline"], bin_frames=sc["bin_frames"], stride=sc["stride"],
                       n_frames=sc["n_frames"], fps=sc["fps"], diagnostics_path=r.get("diagnostics_file"),
                       track_spans=[{k: t[k] for k in ("track_id", "site_id", "hits", "first_frame", "last_frame",
                                                       "is_target")} for t in sc["tracks"]],
                       mask_runs=len(sc["mask_runs"]))
        else:
            out["note"] = "processed before per-frame diagnostics existed: re-run the video to get the timeline"
        return out

    @app.get("/api/exports/{eid}/frame")
    def export_frame(eid: int, t: float = 0.0, layers: int = 1):
        from . import diag
        e = _export(eid)
        r = _report(e)
        sc = diag.load_sidecar(r) or bad("no diagnostics for this export", 404)
        fps = (r.get("source") or {}).get("fps_float") or sc.get("fps") or 25.0
        f = int(round(max(0.0, t) * fps))
        st = diag.at_frame(sc, f)
        try:
            img = preview.grab(Path(e["input"]), t)
            if layers:
                srcinfo = r.get("source") or {}
                img = diag.overlay(img, st, r.get("sites") or [], (srcinfo.get("width"), srcinfo.get("height")))
            return Response(preview.jpeg(img), media_type="image/jpeg",
                            headers={"Cache-Control": "max-age=60", "X-Frame-State": json.dumps(
                                {"frame": f, "mask": st["mask"] is not None, "detections": len(st["detections"]),
                                 "tracks": len(st["tracks"])})})
        except Exception as exc:
            bad(str(exc), 500)

    @app.get("/api/exports/{eid}/frame-state")
    def export_frame_state(eid: int, t: float = 0.0):
        from . import diag
        e = _export(eid)
        r = _report(e)
        sc = diag.load_sidecar(r) or bad("no diagnostics for this export", 404)
        fps = (r.get("source") or {}).get("fps_float") or sc.get("fps") or 25.0
        return diag.at_frame(sc, int(round(max(0.0, t) * fps)))

    @app.get("/api/exports/{eid}/report.json")
    def export_report(eid: int):
        e = _export(eid)
        if not e.get("report") or not Path(e["report"]).exists():
            bad("report.json not found", 404)
        return FileResponse(e["report"], media_type="application/json", filename=Path(e["report"]).name)

    @app.get("/api/exports/{eid}/diagnostics.json")
    def export_diag_file(eid: int):
        r = _report(_export(eid))
        p = r.get("diagnostics_file")
        if not p or not Path(p).exists():
            bad("diagnostics file not found", 404)
        return FileResponse(p, media_type="application/json", filename=Path(p).name)

    @app.get("/api/exports/{eid}/file")
    def export_file(eid: int):
        e = _export(eid)
        if not e.get("output") or not Path(e["output"]).exists():
            bad("output video not found", 404)
        return FileResponse(e["output"], filename=Path(e["output"]).name)

    @app.post("/api/exports/{eid}/open")
    def open_location(eid: int):
        e = _export(eid)
        if not e.get("output"):
            bad("this export has no output file")
        folder = Path(e["output"]).parent
        opened, note = False, None
        if not folder.exists():
            bad(f"folder no longer exists: {folder}", 404)
        if shutil.which("xdg-open") and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            subprocess.Popen(["xdg-open", str(folder)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             start_new_session=True)
            opened = True
        else:
            note = "no desktop session for the Studio server (DISPLAY unset); open the path manually"
        return {"path": str(folder), "file": e["output"], "opened": opened, "note": note}

    # ------------------------------------------------------------------------------------------- websocket ----
    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        last = 0.0
        try:
            await sock.send_json({"type": "hello", "jobs": db.jobs(None, 100)})
            while True:
                now = time.time()
                changed = await run_in_threadpool(db.jobs, None, 200, last - 2.0 if last else None)
                snap = await run_in_threadpool(system.snapshot, s.gpu["index"], s.home)
                await sock.send_json({"type": "tick", "system": snap, "jobs": changed, "workers": workers()})
                last = now
                await asyncio.sleep(1.5)
        except (WebSocketDisconnect, RuntimeError):
            return

    # ------------------------------------------------------------------------------------- static frontend ----
    dist = s.repo / "frontend" / "dist"

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith("api/"):
            bad("not found", 404)
        if not dist.is_dir():
            return JSONResponse({"error": "frontend not built: run `npm --prefix frontend run build`"}, 404)
        f = (dist / path).resolve()
        if path and f.is_file() and dist.resolve() in f.parents:
            return FileResponse(f)
        return FileResponse(dist / "index.html")

    return app
