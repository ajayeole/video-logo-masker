#!/usr/bin/env python3
"""Hard-negative mining: find logo-free training crops where a trained detector fires, add them as negatives.

Crops come from TRAIN-role background frames only (whole-video split preserved), avoiding each video's
own logo zone, with synthetic text/graphics overlays (subtitles, scoreboards...) on part of them.
Mined images are written as `hn_*.jpg` with empty labels into the train split and logged to hard_negatives.jsonl.

Usage: .venv-training/bin/python scripts/mine_hard_negatives.py --weights runs/mvp/<run>/weights/best.pt \
         [--crops 6000] [--conf 0.25] [--max-keep 1500]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("bmd", REPO / "scripts/dataset/build_mvp_dataset.py")
bmd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bmd)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/mvp_dataset.yaml")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--crops", type=int, default=6000)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--max-keep", type=int, default=1500)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    from ultralytics import YOLO

    cfg = yaml.safe_load((REPO / a.config).read_text())
    out_root = REPO / cfg["output_root"]
    ds = out_root / cfg["version"]
    fman = json.loads((out_root / "frames" / "manifest.json").read_text())
    frames = [(f, v["exclude"]) for name, v in fman.items() if v["role"] == "train"
              for f in sorted((out_root / "frames" / name).glob("*.jpg"))]
    rng = random.Random(a.seed)
    fonts = bmd._fonts()
    model = YOLO(a.weights)
    for old in (ds / "images" / "train").glob("hn_*"):
        old.unlink()
    for old in (ds / "labels" / "train").glob("hn_*"):
        old.unlink()
    kept, scanned, batch = [], 0, []

    def run_batch():
        res = model.predict([b[0] for b in batch], imgsz=a.imgsz, conf=a.conf, verbose=False, half=True)
        for (img, meta), r in zip(batch, res):
            if r.boxes is not None and len(r.boxes) and len(kept) < a.max_keep:
                name = f"hn_{len(kept):05d}.jpg"
                cv2.imwrite(str(ds / "images" / "train" / name), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                (ds / "labels" / "train" / name.replace(".jpg", ".txt")).write_text("")
                meta.update({"file": name, "fp_conf": [round(float(c), 3) for c in r.boxes.conf.cpu().numpy()]})
                kept.append(meta)
        batch.clear()

    while scanned < a.crops and len(kept) < a.max_keep:
        fpath, zones = rng.choice(frames)
        fr = cv2.imread(str(fpath))
        c = bmd.pick_crop(fr.shape, zones, rng, cfg["synthetic"]["crop_min_area"])
        if c is None:
            continue
        x, y, w, h = c
        img = fr[y:y + h, x:x + w]
        s = cfg["synthetic"]["out_long_side"] / max(img.shape[:2])
        img = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)))
        neg = None
        if rng.random() < 0.5:
            pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            neg = bmd.draw_hard_negative(pil, rng, fonts)
            img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        batch.append((img, {"background": str(fpath.relative_to(REPO)), "crop": [x, y, w, h], "overlay": neg}))
        scanned += 1
        if len(batch) == 32:
            run_batch()
    if batch:
        run_batch()
    with open(ds / "hard_negatives.jsonl", "w") as fh:
        for m in kept:
            fh.write(json.dumps(m) + "\n")
    print(json.dumps({"scanned_crops": scanned, "hard_negatives_kept": len(kept),
                      "fp_rate_on_logo_free_crops": round(len(kept) / max(1, scanned), 4)}))


if __name__ == "__main__":
    main()
