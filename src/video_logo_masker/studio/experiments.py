"""Experiment comparison: Studio experiments (<home>/experiments/<name>) and existing scripts/train_mvp.py runs
(run_dirs, e.g. runs/mvp/<name>). Curves come from Ultralytics results.csv, configs from args.yaml (the effective
Ultralytics arguments) + train.yaml / run_record.json, test-set metrics from eval.json (scripts/train_mvp.py) and
Studio evaluation jobs, false positives per background video from scripts/compare_checkpoints.py results."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from .db import DB
from .settings import Settings

CURVE_KEYS = ["metrics/mAP50(B)", "metrics/mAP50-95(B)", "metrics/precision(B)", "metrics/recall(B)",
              "train/box_loss", "train/cls_loss", "train/dfl_loss", "val/box_loss", "val/cls_loss", "val/dfl_loss"]
NOISY = {"save_dir", "name", "project", "exist_ok", "plots", "verbose", "show", "show_labels", "show_conf",
         "show_boxes", "save_txt", "save_conf", "save_crop", "save_frames", "save_json", "save_hybrid", "tracker",
         "visualize", "embed", "stream_buffer", "vid_stride", "line_width", "source", "format", "keras", "optimize",
         "int8", "dynamic", "simplify", "opset", "workspace", "nms", "boxes", "retina_masks", "mode", "task"}


def _roots(s: Settings) -> list[tuple[str, Path]]:
    return [("studio", s.home / "experiments"), *[("runs", d) for d in s.run_dirs]]


def run_dir(s: Settings, rid: str) -> Path:
    kind, _, name = rid.partition(":")
    for k, root in _roots(s):
        if k == kind and (root / name / "results.csv").exists() and "/" not in name and ".." not in name:
            return root / name
    raise KeyError(rid)


def _json(p: Path):
    try:
        return json.loads(p.read_text()) if p.exists() else None
    except ValueError:
        return None


def _yaml(p: Path):
    try:
        return yaml.safe_load(p.read_text()) if p.exists() else None
    except yaml.YAMLError:
        return None


def _curves(d: Path) -> list[dict]:
    from .jobs import training_metrics
    return training_metrics(d)["epochs"]


def _job_for(db: DB, d: Path) -> dict | None:
    cfg = str(d / "train.yaml")
    j = db.one("select id, status from jobs where kind='train' and params like ? order by id desc limit 1",
               (f'%"config": "{cfg}"%',))
    return j


def _model_for(db: DB, d: Path, rec: dict | None) -> dict | None:
    for m in db.q("select id, name, version, path, approved, meta from models where coalesce(deleted,0)=0"):
        meta = m.get("meta") or {}
        if meta.get("run_dir") == str(d):
            return {k: m[k] for k in ("id", "name", "version", "approved")}
    rel = (rec or {}).get("release_checkpoint")
    if rel:
        for m in db.q("select id, name, version, path, approved from models where coalesce(deleted,0)=0"):
            if m["path"].endswith("/" + Path(rel).name):
                return {k: m[k] for k in ("id", "name", "version", "approved")}
    return None


def list_runs(db: DB, s: Settings) -> list[dict]:
    out = []
    for kind, root in _roots(s):
        if not root.is_dir():
            continue
        for d in sorted(p for p in root.iterdir() if (p / "results.csv").exists()):
            ep = _curves(d)
            rec = _json(d / "run_record.json") or {}
            best = max(ep, key=lambda r: r.get("metrics/mAP50-95(B)", -1)) if ep else {}
            args = _yaml(d / "args.yaml") or {}
            job = _job_for(db, d) if kind == "studio" else None
            status = rec.get("status") or ("done" if rec.get("finished") else None)
            if job and job["status"] in ("queued", "starting", "waiting_gpu", "running"):
                status = "running"
            out.append({"id": f"{kind}:{d.name}", "kind": kind, "name": d.name, "run_dir": str(d),
                        "epochs": len(ep), "epochs_planned": args.get("epochs"), "status": status or "incomplete",
                        "best": {k: best.get(k) for k in ("epoch", "metrics/mAP50(B)", "metrics/mAP50-95(B)")},
                        "has_eval": (d / "eval.json").exists(), "model": _model_for(db, d, rec),
                        "base": Path(str(args.get("model") or "")).name or None, "imgsz": args.get("imgsz"),
                        "job": job, "created": (d / "results.csv").stat().st_mtime,
                        "has_weights": (d / "weights" / "best.pt").exists()})
    out.sort(key=lambda r: -r["created"])
    return out


def _flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in (d or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flat(v, key + "."))
        else:
            out[key] = v
    return out


def config(d: Path) -> dict:
    args = {k: v for k, v in (_yaml(d / "args.yaml") or {}).items() if k not in NOISY}
    tr = _yaml(d / "train.yaml") or (_json(d / "run_record.json") or {}).get("config") or {}
    extra = {f"cfg.{k}": v for k, v in _flat({k: tr.get(k) for k in ("model", "data", "fp_conf", "min_free_vram_mb")
                                              if tr.get(k) is not None}).items()}
    if tr.get("eval_sets"):
        extra["cfg.eval_sets"] = ", ".join(sorted(tr["eval_sets"]))
    if (tr.get("studio") or {}).get("dataset_ids"):
        extra["cfg.studio.datasets"] = (tr["studio"].get("dataset_names") or tr["studio"]["dataset_ids"])
    rec = _json(d / "run_record.json") or {}
    for k in ("git_commit", "dataset_manifest_sha256", "train_seconds", "peak_vram_used_mb_nvidia_smi"):
        if rec.get(k) is not None:
            extra[f"record.{k}"] = rec[k]
    return {**{f"args.{k}": v for k, v in args.items()}, **extra}


def compare_results(s: Settings) -> dict[str, dict]:
    """run_dir -> latest fp_by_video from Studio compare jobs (<home>/compare/*.json)."""
    out: dict[str, dict] = {}
    cdir = s.home / "compare"
    for f in sorted(cdir.glob("*.json"), key=lambda p: p.stat().st_mtime) if cdir.is_dir() else []:
        data = _json(f) or {}
        for name, r in data.items():
            if isinstance(r, dict) and r.get("run_dir") and r.get("fp_by_video"):
                out[str(Path(r["run_dir"]))] = {"fp_by_video": r["fp_by_video"], "file": str(f),
                                                "measured": f.stat().st_mtime}
    return out


def compare(db: DB, s: Settings, ids: list[str]) -> dict:
    if len(ids) < 2:
        raise ValueError("pick at least two runs")
    runs = []
    fps = compare_results(s)
    for rid in ids:
        d = run_dir(s, rid)
        rec = _json(d / "run_record.json") or {}
        ev = _json(d / "eval.json") or rec.get("eval") or {}
        model = _model_for(db, d, rec)
        extra_evals = []
        if model:
            m = db.one("select metrics from models where id=?", (model["id"],))
            extra_evals = ((m or {}).get("metrics") or {}).get("evals") or []
        ep = _curves(d)
        runs.append({"id": rid, "name": d.name, "run_dir": str(d), "model": model,
                     "curves": {k: [r.get(k) for r in ep] for k in ["epoch", *CURVE_KEYS]},
                     "config": config(d), "eval": {k: v for k, v in ev.items() if isinstance(v, dict)},
                     "studio_evals": extra_evals, "fp_by_video": fps.get(str(d)),
                     "has_weights": (d / "weights" / "best.pt").exists()})
    keys = sorted({k for r in runs for k in r["config"]})
    diff, same = [], []
    for k in keys:
        vals = [r["config"].get(k) for r in runs]
        (diff if len({json.dumps(v, sort_keys=True, default=str) for v in vals}) > 1 else same).append(
            {"key": k, "values": vals})
    sets = sorted({k for r in runs for k in r["eval"]})
    table = []
    for st in sets:
        row = {"set": st, "values": []}
        for r in runs:
            m = r["eval"].get(st) or {}
            op = m.get("at_conf_0.25") or {}
            row["values"].append({k: m.get(k) for k in ("precision", "recall", "mAP50", "mAP50_95", "images")} |
                                 {"fp_image_rate": op.get("fp_image_rate"), "tp": op.get("tp"), "fp": op.get("fp"),
                                  "fn": op.get("fn")} if m and "mAP50" in m else None)
        table.append(row)
    return {"runs": runs, "config_diff": diff, "config_same": same, "eval_table": table, "curve_keys": CURVE_KEYS}


def delete_run(db: DB, s: Settings, rid: str, active_jobs: list[dict]) -> dict:
    """Delete a Studio experiment folder (<home>/experiments/<name>). Runs from run_dirs (scripts/train_mvp.py) are
    never touched. Blocked while a job trains in it or while a registered (non-deleted) model came from it. The
    train_<name>.log next to the folder stays, because job history rows point at it."""
    import shutil
    kind, _, name = rid.partition(":")
    if kind != "studio":
        raise ValueError("only Studio experiments can be deleted (runs from run_dirs are left alone)")
    d = run_dir(s, rid)
    why = []
    if any(str(d / "train.yaml") in json.dumps(j.get("params") or {}) for j in active_jobs):
        why.append("a job is using this experiment")
    m = _model_for(db, d, _json(d / "run_record.json"))
    if m:
        why.append(f"model #{m['id']} {m['name']} was trained here: delete that model first")
    if why:
        raise ValueError("; ".join(why))
    shutil.rmtree(d)
    return {"removed": rid, "path": str(d)}
