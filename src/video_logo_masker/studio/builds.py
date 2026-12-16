"""Synthetic dataset generation from the Studio: settings over configs/mvp_dataset.yaml, preview sheets, builds.

Inputs (background frames, logo library, optional Roboflow conversions, real annotated clips) are read from the
asset root's datasets/ folder and never modified. Outputs go under the Studio home:
  builds/<name>/config.yaml      the exact builder config used (reproducible: same config => same images)
  datasets/<name>/               the built dataset (registered as a Studio dataset when done)
  builds/preview_<job>/          preview sheets (deleted with the job's folder, never registered)
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import yaml

STYLE_KEYS = ("original", "white", "dark", "gray", "tint", "outline_white")
SPLITS = ("train", "val", "test")
EDITABLE = {  # key: (kind, lo, hi)
    "positive_fraction": ("float", 0.0, 1.0), "second_logo_prob": ("float", 0.0, 1.0),
    "negative_overlay_prob": ("float", 0.0, 1.0), "corner_prob": ("float", 0.0, 1.0),
    "partial_out_prob": ("float", 0.0, 1.0), "min_contrast": ("float", 0.0, 255.0),
    "out_long_side": ("int", 320, 1920), "min_visible_box_px": ("int", 1, 200),
    "logo_width_frac": ("range", 0.005, 0.5), "opacity": ("range", 0.05, 1.0), "jpeg_quality": ("irange", 10, 100),
}
MAX_COUNT = 50000


def base_config(s) -> dict:
    return yaml.safe_load((s.repo / "configs" / "mvp_dataset.yaml").read_text())


def asset_dirs(s) -> dict:
    mvp = s.asset_root / "datasets" / "mvp"
    return {"frames": mvp / "frames", "logos": mvp / "logos", "roboflow": mvp / "roboflow",
            "real": s.asset_root / "datasets" / "annotated"}


def defaults(s) -> dict:
    cfg = base_config(s)
    d = asset_dirs(s)
    videos, sources = [], {}
    if (d["frames"] / "manifest.json").exists():
        fman = json.loads((d["frames"] / "manifest.json").read_text())
        videos = [{"name": k, "split": v["role"], "frames": len(list((d["frames"] / k).glob("*.jpg")))}
                  for k, v in fman.items()]
    if (d["logos"] / "manifest.json").exists():
        for m in json.loads((d["logos"] / "manifest.json").read_text())["logos"]:
            sources.setdefault(m["source"], {"train": 0, "val": 0, "test": 0})[m["split"]] += 1
    roboflow = sorted(p.name for p in d["roboflow"].iterdir() if p.is_dir()) if d["roboflow"].is_dir() else []
    sc = cfg["synthetic"]
    return {"synthetic": {k: sc.get(k) for k in (*EDITABLE, "counts", "styles")}, "seed": cfg.get("seed", 0),
            "videos": videos, "logo_sources": sources, "roboflow_projects": roboflow,
            "real_available": d["real"].is_dir(), "inputs": {k: str(v) for k, v in d.items()},
            "notes": {"hard_negative": "negative_overlay_prob = chance of a text/graphic hard negative on images "
                                       "WITH a logo; logo-free images get one 80% of the time",
                      "positive_fraction": "share of images that contain a logo (the rest are hard negatives)"}}


def validate(s, req: dict) -> dict:
    """User settings -> full builder config. Raises ValueError with a readable message."""
    cfg = base_config(s)
    sc = cfg["synthetic"]
    u = req.get("synthetic") or {}
    for k, v in u.items():
        if k in ("counts", "styles"):
            continue
        if k not in EDITABLE:
            raise ValueError(f"unknown setting synthetic.{k}")
        kind, lo, hi = EDITABLE[k]
        if kind in ("range", "irange"):
            if not (isinstance(v, (list, tuple)) and len(v) == 2):
                raise ValueError(f"{k} must be [min, max]")
            a, b = (int(v[0]), int(v[1])) if kind == "irange" else (float(v[0]), float(v[1]))
            if not (lo <= a <= b <= hi):
                raise ValueError(f"{k} must satisfy {lo} <= min <= max <= {hi}")
            sc[k] = [a, b]
        else:
            x = int(v) if kind == "int" else float(v)
            if not lo <= x <= hi:
                raise ValueError(f"{k} must be between {lo} and {hi}")
            sc[k] = x
    if "counts" in u:
        counts = {}
        for sp in SPLITS:
            n = int(u["counts"].get(sp, 0))
            if not 0 <= n <= MAX_COUNT:
                raise ValueError(f"counts.{sp} must be between 0 and {MAX_COUNT}")
            counts[sp] = n
        if counts["train"] < 1 or counts["val"] < 1:
            raise ValueError("train and val need at least 1 image each")
        sc["counts"] = counts
    if "styles" in u:
        st = {}
        for k, w in u["styles"].items():
            if k not in STYLE_KEYS:
                raise ValueError(f"unknown tint/style mode {k!r} (known: {', '.join(STYLE_KEYS)})")
            if float(w) < 0:
                raise ValueError("style weights must be >= 0")
            if float(w) > 0:
                st[k] = float(w)
        if not st:
            raise ValueError("enable at least one tint/style mode")
        sc["styles"] = st
    if "seed" in req:
        cfg["seed"] = int(req["seed"])
    d = asset_dirs(s)
    info = defaults(s)
    vids = req.get("videos") or []
    known = {v["name"]: v["split"] for v in info["videos"]}
    if any(v not in known for v in vids):
        raise ValueError(f"unknown background video(s): {[v for v in vids if v not in known]}")
    srcs = req.get("logo_sources") or []
    if any(x not in info["logo_sources"] for x in srcs):
        raise ValueError(f"unknown logo source(s): {[x for x in srcs if x not in info['logo_sources']]}")
    for sp, n in sc["counts"].items():
        if n and vids and not any(known[v] == sp for v in vids):
            raise ValueError(f"no selected background video for the {sp} split (videos are split-disjoint: "
                             f"{', '.join(k for k, r in known.items() if r == sp)})")
        if n and srcs and not sum(info["logo_sources"][x][sp] for x in srcs):
            raise ValueError(f"the selected logo sources have no {sp} logos")
    sc["videos"], sc["logo_sources"] = vids, srcs
    sc["progress_chunk"] = 100
    cfg["frames_root"], cfg["logos_root"] = str(d["frames"]), str(d["logos"])
    cfg["roboflow_root"] = str(d["roboflow"]) if req.get("include_roboflow") else str(s.home / "builds" / "_none")
    cfg["asset_root"] = str(s.asset_root)
    ra = cfg.setdefault("real_annotated", {})
    if not req.get("include_real"):
        ra["groups"] = {}
    if ra.get("root") and not Path(ra["root"]).is_absolute():
        ra["root"] = str(s.asset_root / ra["root"])
    cfg.setdefault("preview", {})["count"] = int(req.get("preview_count", 24))
    if not 1 <= cfg["preview"]["count"] <= 60:
        raise ValueError("preview_count must be between 1 and 60")
    return cfg


def steps(req: dict) -> list[str]:
    return ["synth", *(["real"] if req.get("include_real") or req.get("include_roboflow") else []), "yaml"]


def write_config(cfg: dict, path: Path, output_root: Path, version: str) -> Path:
    c = copy.deepcopy(cfg)
    c["output_root"], c["version"] = str(output_root), version
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(c, sort_keys=False))
    return path
