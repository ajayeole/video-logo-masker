#!/usr/bin/env python3
"""Compare detector checkpoints on the same test sets: eval.json metrics + false positives per background video.

Usage: .venv-training/bin/python scripts/compare_checkpoints.py --run v1=runs/mvp/yolo11s_lw_v1 \
          --run v2=runs/mvp/yolo11s_lw_v2_hn [--out runs/mvp/compare.json] [--dataset datasets/mvp/logo_watermark_v1]
Each run dir must contain weights/best.pt (written by scripts/train_mvp.py); eval.json is included when present.
The GPU lease (mvp.gpu) is taken unless --no-gpu-lock (the Studio's training worker already holds it).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import signal
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DS = Path(os.environ.get("VLM_ASSET_ROOT") or REPO) / "datasets/mvp/logo_watermark_v1"


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def fp_by_video(weights: Path, confs=(0.25, 0.4, 0.5, 0.6), imgsz=960, ds: Path = DS) -> dict:
    """Logo-free synthetic test images (synthetic_test.jsonl with no logos), grouped by background video:
    {conf: {video: [images with a detection >= conf, images]}}."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    negs = [r for r in (json.loads(l) for l in open(ds / "synthetic_test.jsonl")) if not r["logos"]]
    maxconf = []
    for r in negs:
        p = model.predict(str(ds / "images/test" / r["file"]), imgsz=imgsz, conf=min(confs), verbose=False)[0]
        maxconf.append((Path(r["background"]).parent.name, float(p.boxes.conf.max()) if len(p.boxes) else 0.0))
    out = {}
    for c in confs:
        tot = collections.Counter(v for v, _ in maxconf)
        fp = collections.Counter(v for v, x in maxconf if x >= c)
        out[str(c)] = {v: [fp[v], tot[v]] for v in sorted(tot)}
    return out


def compare(runs: dict[str, Path], imgsz: int = 960, ds: Path = DS) -> dict:
    res = {}
    for name, d in runs.items():
        ev = d / "eval.json"
        res[name] = {"run_dir": str(d), "eval": json.loads(ev.read_text()) if ev.exists() else None,
                     "fp_by_video": fp_by_video(d / "weights/best.pt", imgsz=imgsz, ds=ds)}
        print(f"compared {name}", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="name=run_dir")
    ap.add_argument("--out", default="runs/mvp/compare.json")
    ap.add_argument("--dataset", default=str(DS), help="dataset with synthetic_test.jsonl + images/test")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--no-gpu-lock", action="store_true")
    a = ap.parse_args()
    ds = Path(a.dataset) if Path(a.dataset).is_absolute() else REPO / a.dataset
    if not (ds / "synthetic_test.jsonl").exists():
        sys.exit(f"{ds}/synthetic_test.jsonl not found (pass --dataset)")
    runs = {}
    for item in a.run:
        name, d = item.split("=", 1)
        runs[name] = REPO / d
        if not (runs[name] / "weights/best.pt").exists():
            sys.exit(f"{runs[name]}/weights/best.pt not found")
    sys.path.insert(0, str(REPO / "src"))
    from video_logo_masker.mvp.gpu import GpuLease

    signal.signal(signal.SIGTERM, _interrupt)
    try:
        with GpuLease("compare", enabled=not a.no_gpu_lock):
            res = compare(runs, a.imgsz, ds)
    except KeyboardInterrupt:
        print("CANCELLED: comparison stopped on request.", flush=True)
        sys.exit(130)
    out = Path(a.out) if Path(a.out).is_absolute() else REPO / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    keys = ["precision", "recall", "mAP50", "mAP50_95"]
    for name, r in res.items():
        for s, m in (r["eval"] or {}).items():
            if "mAP50" not in m:
                continue
            op = m.get("at_conf_0.25", {})
            print(f"{name:4s} {s:14s} " + " ".join(f"{k}={m[k]:.3f}" for k in keys) +
                  f"  @0.25 tp/fp/fn={op.get('tp')}/{op.get('fp')}/{op.get('fn')}")
        for c, t in r["fp_by_video"].items():
            print(f"{name:4s} FP@{c}: " + ", ".join(f"{v} {x[0]}/{x[1]}" for v, x in t.items()))


if __name__ == "__main__":
    main()
