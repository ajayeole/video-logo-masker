"""Model and dataset registries backed by the Studio DB (scans existing checkpoints/datasets read-only)."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
from pathlib import Path

import yaml

from . import datasets as ds
from .db import DB
from .settings import Settings

PRETRAINED_RE = re.compile(r"^yolo11[nslmx]\.pt$")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def slug(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("._-")
    if not s:
        raise ValueError("name must contain letters or digits")
    return s[:80]


def _run_metrics(s: Settings) -> dict[str, dict]:
    """release checkpoint path -> eval metrics from existing scripts/train_mvp.py runs."""
    out = {}
    for rd in s.run_dirs:
        for rr in sorted(rd.glob("*/run_record.json")) if rd.is_dir() else []:
            try:
                rec = json.loads(rr.read_text())
            except ValueError:
                continue
            rel = rec.get("release_checkpoint")
            ev = rec.get("eval")
            if ev is None and (rr.parent / "eval.json").exists():
                ev = json.loads((rr.parent / "eval.json").read_text())
            if rel:
                out[str((s.asset_root / rel).resolve())] = {"eval": ev, "run_dir": str(rr.parent),
                                                            "train_seconds": rec.get("train_seconds"),
                                                            "dataset_manifest_sha256": rec.get("dataset_manifest_sha256")}
    return out


def sync_models(db: DB, s: Settings) -> None:
    known = {m["path"] for m in db.q("select path from models")}
    _sync_new(db, s, known)
    ensure_versions(db, s)


def _sync_new(db: DB, s: Settings, known: set) -> None:
    metrics = None
    for d in [*s.model_dirs, s.home / "models"]:
        for pt in sorted(d.glob("*.pt")) if d.is_dir() else []:
            p = str(pt.resolve())
            if p in known or pt.name.startswith("sam"):
                continue
            if metrics is None:
                metrics = _run_metrics(s)
            kind = "pretrained" if PRETRAINED_RE.match(pt.name) else "trained"
            m = metrics.get(p)
            db.exec("insert or ignore into models(name, path, sha256, kind, source, created, metrics, meta) "
                    "values(?,?,?,?,?,?,?,?)",
                    (pt.stem, p, sha256(pt), kind, json.dumps({"type": "scanned", "dir": str(d)}), pt.stat().st_mtime,
                     json.dumps(m) if m else None, json.dumps({})))


def register_model(db: DB, path: Path, name: str, metrics: dict | None, meta: dict, job_id: int | None,
                   s: Settings | None = None) -> int:
    p = str(Path(path).resolve())
    db.exec("insert into models(name, path, sha256, kind, source, created, metrics, meta, job_id, deleted) "
            "values(?,?,?,?,?,?,?,?,?,0) "
            "on conflict(path) do update set sha256=excluded.sha256, metrics=excluded.metrics, meta=excluded.meta, "
            "job_id=excluded.job_id, created=excluded.created, deleted=0, lineage=null, version=null",
            (name, p, sha256(Path(p)), "trained", json.dumps({"type": "studio_training"}), time.time(),
             json.dumps(metrics, default=str), json.dumps(meta, default=str), job_id))
    mid = db.one("select id from models where path=?", (p,))["id"]
    db.exec("insert into model_events(model_id, ts, action, detail) values(?,?,?,?)",
            (mid, time.time(), "registered", json.dumps({"job_id": job_id})))
    if s is not None:
        ensure_versions(db, s)
    return mid


# ------------------------------------------------------------------------------------- versions / lineage ----
def dataset_fingerprint(root: Path) -> str:
    """Content fingerprint of a YOLO dataset: image names + sizes and label file contents, per split."""
    h = hashlib.sha256()
    root = Path(root)
    for split, d in ds.split_dirs(root).items():
        for img in sorted(p for p in d.iterdir() if p.suffix.lower() in ds.IMG_EXT):
            h.update(f"{split}/{img.name}:{img.stat().st_size}\n".encode())
            lab = root / "labels" / split / (img.stem + ".txt")
            if lab.exists():
                h.update(hashlib.sha1(lab.read_bytes()).digest())
    return h.hexdigest()


def _read_json(p: Path) -> dict:
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return {}


def _lineage(db: DB, s: Settings, m: dict) -> tuple[dict, int | None]:
    meta = m.get("meta") or {}
    run_dir = meta.get("run_dir") or ((m.get("metrics") or {}).get("run_dir"))
    rec = _read_json(Path(run_dir) / "run_record.json") if run_dir else {}
    cfg = rec.get("config") or {}
    if meta.get("config") and Path(meta["config"]).exists():
        try:
            cfg = yaml.safe_load(Path(meta["config"]).read_text()) or cfg
        except yaml.YAMLError:
            pass
    parent = None
    base_sha = meta.get("base_model_sha256") or rec.get("base_model_sha256")
    if base_sha:
        parent = db.one("select id, name, sha256, version from models where sha256=? and id<>? order by id limit 1",
                        (base_sha, m["id"]))
    if parent is None and cfg.get("model"):
        bp = Path(cfg["model"])
        bp = bp if bp.is_absolute() else s.asset_root / bp
        parent = db.one("select id, name, sha256, version from models where path=?", (str(bp.resolve()),))
    man = {}
    if run_dir and (Path(run_dir).parent / Path(run_dir).name / "dataset_manifest.json").exists():
        man = _read_json(Path(run_dir) / "dataset_manifest.json")
    lin = {"parent": parent, "base_model_sha256": base_sha, "git_commit": rec.get("git_commit"),
           "dataset_manifest_sha256": rec.get("dataset_manifest_sha256"),
           "datasets": [{"name": d.get("name"), "fingerprint": d.get("fingerprint"), "counts": d.get("counts")}
                        for d in man.get("datasets", [])] or ([{"name": Path(cfg["data"]).parent.name, "data": cfg["data"]}]
                                                               if cfg.get("data") else []),
           "config_path": meta.get("config"), "run_dir": run_dir, "train": cfg.get("train"),
           "train_seconds": rec.get("train_seconds"), "versions": rec.get("versions"),
           "started": rec.get("started"), "finished": rec.get("finished"), "status": rec.get("status")}
    return lin, (parent or {}).get("id")


def ensure_versions(db: DB, s: Settings) -> None:
    """Number trained checkpoints v1, v2, ... in registration order and fill missing lineage."""
    rows = db.q("select * from models order by created, id")
    top = max([r["version"] or 0 for r in rows] or [0])
    for r in rows:
        upd = {}
        if r["kind"] == "trained" and not r["version"]:
            top += 1
            upd["version"] = top
        if r["kind"] == "trained" and r.get("lineage") is None:
            lin, pid = _lineage(db, s, r)
            upd["lineage"] = json.dumps(lin, default=str)
            upd["parent_id"] = pid
        if upd:
            db.exec(f"update models set {', '.join(k + '=?' for k in upd)} where id=?", (*upd.values(), r["id"]))


def model_events(db: DB, model_id: int | None = None, limit: int = 100) -> list[dict]:
    if model_id is None:
        return db.q("select e.*, m.name, m.version from model_events e left join models m on m.id=e.model_id "
                    "order by e.id desc limit ?", (limit,))
    return db.q("select * from model_events where model_id=? order by id desc limit ?", (model_id, limit))


def _event(db: DB, model_id: int | None, action: str, detail: dict) -> None:
    db.exec("insert into model_events(model_id, ts, action, detail) values(?,?,?,?)",
            (model_id, time.time(), action, json.dumps(detail, default=str)))


def models(db: DB, include_deleted: bool = False) -> list[dict]:
    rows = db.q("select * from models" + ("" if include_deleted else " where coalesce(deleted,0)=0") +
                " order by kind desc, created desc")
    for r in rows:
        r["exists"] = Path(r["path"]).exists()
    return rows


def model(db: DB, model_id: int) -> dict | None:
    return db.one("select * from models where id=? and coalesce(deleted,0)=0", (model_id,))


def active_model(db: DB, s: Settings) -> dict | None:
    m = db.one("select * from models where approved=1 and kind='trained' and coalesce(deleted,0)=0 "
               "order by id desc limit 1")
    if m:
        return {**m, "active_source": "approved"}
    try:
        w = (yaml.safe_load(s.pipeline_config.read_text()) or {}).get("detector", {}).get("weights")
    except Exception:
        w = None
    if w:
        p = Path(w) if Path(w).is_absolute() else (s.asset_root / w)
        m = db.one("select * from models where path=? and coalesce(deleted,0)=0", (str(p.resolve()),))
        if m:
            return {**m, "active_source": "pipeline_config"}
    return None


def approve(db: DB, model_id: int, s: Settings | None = None, note: str | None = None, action: str = "approved",
            previous: dict | None = None) -> dict:
    m = model(db, model_id)
    if m is None:
        raise KeyError(model_id)
    if m["kind"] != "trained":
        raise ValueError("only trained logo_watermark checkpoints can be approved for inference")
    if not Path(m["path"]).exists():
        raise ValueError(f"checkpoint missing on disk: {m['path']}")
    prev = active_model(db, s) if s is not None else db.one("select * from models where approved=1")
    db.exec("update models set approved=0")
    db.exec("update models set approved=1 where id=?", (model_id,))
    detail = previous if previous is not None else {
        "previous_id": (prev or {}).get("id"), "previous_name": (prev or {}).get("name"),
        "previous_source": (prev or {}).get("active_source")}
    _event(db, model_id, action, {**detail, "note": note})
    return model(db, model_id)


def rollback(db: DB, s: Settings) -> dict:
    """Make the model that was active before the last approval active again (or fall back to the pipeline config
    default when the previous one was the config default)."""
    cur = active_model(db, s)
    if not cur or cur.get("active_source") != "approved":
        raise ValueError("nothing to roll back: no model was approved in the Studio")
    ev = db.one("select * from model_events where model_id=? and action in ('approved','rollback') order by id desc limit 1",
                (cur["id"],))
    prev_id = ((ev or {}).get("detail") or {}).get("previous_id")
    prev = model(db, prev_id) if prev_id else None
    if prev and prev["id"] != cur["id"] and prev["kind"] == "trained" and Path(prev["path"]).exists() and \
            ((ev.get("detail") or {}).get("previous_source") == "approved"):
        # the restored model inherits *its* predecessor, so repeated rollbacks walk back through the approval history
        before = db.one("select detail from model_events where model_id=? and action in ('approved','rollback') "
                        "order by id desc limit 1", (prev["id"],))
        bd = (before or {}).get("detail") or {}
        approve(db, prev["id"], s, note=f"rollback from {cur['name']}", action="rollback",
                previous={k: bd.get(k) for k in ("previous_id", "previous_name", "previous_source")})
    else:
        db.exec("update models set approved=0")
        _event(db, None, "rollback", {"from_id": cur["id"], "from_name": cur["name"], "to": "pipeline config default"})
    return {"from": {"id": cur["id"], "name": cur["name"]}, "active": active_model(db, s)}


TAG_RE = re.compile(r"^[A-Za-z0-9._:+-]{1,32}$")


def update_info(db: DB, model_id: int, notes: str | None, tags: list[str] | None) -> dict:
    m = model(db, model_id)
    if m is None:
        raise KeyError(model_id)
    if notes is not None:
        if len(notes) > 4000:
            raise ValueError("notes are limited to 4000 characters")
        db.exec("update models set notes=? where id=?", (notes, model_id))
    if tags is not None:
        tags = sorted({t.strip() for t in tags if t.strip()})
        if len(tags) > 12 or not all(TAG_RE.match(t) for t in tags):
            raise ValueError("up to 12 tags of letters, digits and . _ : + - (max 32 characters each)")
        db.exec("update models set tags=? where id=?", (json.dumps(tags), model_id))
    _event(db, model_id, "edited", {"notes": notes is not None, "tags": tags})
    return model(db, model_id)


def is_studio_trained(m: dict) -> bool:
    return m["kind"] == "trained" and (m.get("source") or {}).get("type") == "studio_training"


def delete_blockers(db: DB, s: Settings, m: dict, active_jobs: list[dict]) -> list[str]:
    """Safe-delete rules; an empty list means the model may be removed from the registry (scanned and pretrained
    entries included; their files are only deleted when the caller asks for it)."""
    why = []
    act = active_model(db, s)
    if m["approved"] or (act and act["id"] == m["id"]):
        why.append("it is the active inference model: approve another model or roll back first")
    ev = db.one("select * from model_events where action in ('approved','rollback') order by id desc limit 1")
    if ev and ev.get("model_id") and act and act["id"] == ev["model_id"] and \
            (ev.get("detail") or {}).get("previous_id") == m["id"]:
        why.append("it is the rollback target of the current active model")
    for j in active_jobs:
        p = j.get("params") or {}
        if m["id"] in (p.get("model_id"), p.get("base_model_id")) or m["id"] in (p.get("model_ids") or []):
            why.append(f"used by active job #{j['id']}")
    return why


def _inside(p: Path, roots: list[Path]) -> bool:
    rp = p.resolve()
    return any(r.resolve() in rp.parents for r in roots)


def delete_model(db: DB, s: Settings, model_id: int, active_jobs: list[dict], delete_file: bool = False) -> dict:
    """Studio-trained checkpoints: the file under the Studio folder is always removed. Scanned/pretrained weights:
    the registry entry is removed and the file only when delete_file is set (and it lives in a configured model
    folder). The row stays as a tombstone, so a rescan never re-adds it and lineage stays readable."""
    m = model(db, model_id)
    if m is None:
        raise KeyError(model_id)
    why = delete_blockers(db, s, m, active_jobs)
    if why:
        raise ValueError("; ".join(why))
    p = Path(m["path"])
    deleted = False
    studio = is_studio_trained(m)
    if p.exists() and (_inside(p, [s.home]) if studio else delete_file and _inside(p, [*s.model_dirs, s.home])):
        p.unlink()
        deleted = True
    # keep a tombstone row so lineage (parent/children) and history stay readable
    db.exec("update models set deleted=1, approved=0 where id=?", (model_id,))
    _event(db, model_id, "deleted", {"file_deleted": deleted, "path": str(p)})
    return {"removed": model_id, "file_deleted": deleted, "path": str(p),
            "children": [c["id"] for c in db.q("select id from models where parent_id=?", (model_id,))]}


def sync_datasets(db: DB, s: Settings) -> None:
    known = {d["path"] for d in db.q("select path from datasets")}
    names = {d["name"] for d in db.q("select name from datasets")}
    for p in ds.find_linked(s.dataset_dirs):
        if str(p) in known or s.home in p.parents:
            continue
        name = p.name if p.name not in names else f"{p.parent.name}_{p.name}"
        names.add(name)
        src = {"type": "linked", "path": str(p)}
        conv = p / "CONVERSION.json"
        man = p / "dataset_manifest.json"
        if conv.exists():
            src["conversion"] = json.loads(conv.read_text())
        if man.exists():
            src["manifest"] = str(man)
        db.exec("insert or ignore into datasets(name, kind, path, source, stats, status, created) values(?,?,?,?,?,?,?)",
                (name, "linked", str(p), json.dumps(src), json.dumps({"counts": ds.quick_counts(p)}), "ready",
                 p.stat().st_mtime))


def datasets(db: DB) -> list[dict]:
    return db.q("select * from datasets order by created desc")


def dataset(db: DB, dataset_id: int) -> dict | None:
    return db.one("select * from datasets where id=?", (dataset_id,))


def delete_dataset_blockers(db: DB, s: Settings, d: dict, active_jobs: list[dict]) -> list[str]:
    why = []
    if d["kind"] == "linked" or not _inside(Path(d["path"]), [s.home]):
        why.append("only datasets built or imported into the Studio folder can be deleted (linked datasets live "
                   "outside it and would be re-linked by the next scan)")
    for j in active_jobs:
        p = j.get("params") or {}
        if d["id"] in (p.get("dataset_id"), *(p.get("dataset_ids") or [])):
            why.append(f"used by active job #{j['id']}")
    return why


def delete_dataset(db: DB, s: Settings, dataset_id: int, active_jobs: list[dict]) -> dict:
    d = dataset(db, dataset_id)
    if d is None:
        raise KeyError(dataset_id)
    why = delete_dataset_blockers(db, s, d, active_jobs)
    if why:
        raise ValueError("; ".join(why))
    removed = []
    p = Path(d["path"])
    if p.is_dir() and _inside(p, [s.home]):
        shutil.rmtree(p)
        removed.append(str(p))
    build = s.home / "builds" / d["name"]       # synthetic builds: drop the workspace, keep *.log (job history points at it)
    if build.is_dir() and _inside(build, [s.home]):
        for c in build.iterdir():
            if c.suffix != ".log":
                shutil.rmtree(c) if c.is_dir() else c.unlink()
        removed.append(str(build) + "/ (logs kept)")
    db.exec("delete from datasets where id=?", (dataset_id,))
    return {"removed": dataset_id, "name": d["name"], "paths_deleted": removed}


def delete_export(db: DB, s: Settings, export_id: int, delete_files: bool = True) -> dict:
    """Drop one History row. Its output video and report/diagnostics sidecars are deleted too when they are inside the
    Studio folder and no other row points at the same output (a skipped-exists row shares its output)."""
    e = db.one("select * from exports where id=?", (export_id,))
    if e is None:
        raise KeyError(export_id)
    if e["status"] in ("running", "queued"):
        raise ValueError("export is still running")
    removed = []
    out = Path(e["output"]) if e.get("output") else None
    shared = out and db.one("select id from exports where output=? and id<>?", (e["output"], export_id))
    if delete_files and out and not shared and _inside(out, [s.home]):
        for p in (out, *(out.with_name(out.name + x) for x in (".report.json", ".diagnostics.json"))):
            if p.is_file():
                p.unlink()
                removed.append(str(p))
    db.exec("delete from exports where id=?", (export_id,))
    return {"removed": export_id, "files_deleted": removed, "output_shared_with_other_rows": bool(shared)}
