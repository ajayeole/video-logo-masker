#!/usr/bin/env python3
"""Train + evaluate the MVP YOLO11 logo_watermark detector with resource monitoring and a run record.

Usage:
  .venv-training/bin/python scripts/train_mvp.py --config configs/mvp_train.yaml          # train + eval + release
  .venv-training/bin/python scripts/train_mvp.py --config configs/mvp_train.yaml --eval-only runs/mvp/<run>/weights/best.pt
Outputs (runs/mvp/<run_name>/): Ultralytics results, resources.csv, run_record.json, eval.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def rel(path: Path) -> str:
    """Repo-relative path when inside the repo, else absolute (Studio experiments may live anywhere)."""
    p = Path(path).resolve()
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


def _interrupt(signum, frame):  # SIGTERM -> same clean stop as Ctrl+C / SIGINT
    raise KeyboardInterrupt


def gpu_stats() -> dict:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        used, total, util, temp, power = [x.strip() for x in out.splitlines()[0].split(",")]
        return {"vram_used_mb": float(used), "vram_total_mb": float(total), "gpu_util": float(util),
                "temp_c": float(temp), "power_w": float(power) if power not in ("[N/A]", "") else None}
    except Exception as exc:  # no GPU / driver issue
        return {"error": str(exc)}


def ram_stats() -> dict:
    info = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":")
        info[k] = int(v.split()[0]) // 1024
    return {"ram_total_mb": info["MemTotal"], "ram_available_mb": info["MemAvailable"],
            "load1": float(Path("/proc/loadavg").read_text().split()[0])}


class Monitor(threading.Thread):
    def __init__(self, path: Path, interval: float):
        super().__init__(daemon=True)
        self.path, self.interval, self.stop_flag = path, interval, threading.Event()
        self.peak_vram = 0.0

    def run(self):
        with open(self.path, "a") as fh:
            if fh.tell() == 0:
                fh.write("time,vram_used_mb,gpu_util,temp_c,power_w,ram_available_mb,load1\n")
            while not self.stop_flag.is_set():
                g, r = gpu_stats(), ram_stats()
                self.peak_vram = max(self.peak_vram, g.get("vram_used_mb", 0))
                fh.write(f"{time.strftime('%H:%M:%S')},{g.get('vram_used_mb')},{g.get('gpu_util')},{g.get('temp_c')},"
                         f"{g.get('power_w')},{r['ram_available_mb']},{r['load1']}\n")
                fh.flush()
                self.stop_flag.wait(self.interval)


def evaluate(weights: Path, cfg: dict, out_dir: Path) -> dict:
    """mAP/P/R per eval set + image-level false positives on logo-free images at the operating confidence."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    imgsz = cfg["train"]["imgsz"]
    results = {}
    for name, data in cfg["eval_sets"].items():
        dpath = REPO / data
        if not dpath.exists():
            results[name] = {"skipped": f"missing {data}"}
            continue
        m = model.val(data=str(dpath), split="val", imgsz=imgsz, batch=16, conf=0.001, iou=0.6, plots=False,
                      project=str(out_dir / "eval"), name=name, exist_ok=True, verbose=False)
        res = {"precision": float(m.box.mp), "recall": float(m.box.mr), "mAP50": float(m.box.map50),
               "mAP50_95": float(m.box.map)}
        # operating-point check: recall and false positives at fp_conf on each image
        dcfg = yaml.safe_load(dpath.read_text())
        img_dir = Path(dcfg["path"]) / dcfg["val"]
        imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        tp = fn = fp = neg_imgs = neg_imgs_fp = 0
        for i in range(0, len(imgs), 32):
            batch = imgs[i:i + 32]
            preds = model.predict([str(p) for p in batch], imgsz=imgsz, conf=cfg["fp_conf"], verbose=False)
            for p, pr in zip(batch, preds):
                lab = Path(str(p.parent).replace("/images/", "/labels/")) / (p.stem + ".txt")
                gts = [list(map(float, l.split()[1:])) for l in lab.read_text().splitlines() if l.strip()] if lab.exists() else []
                h, w = pr.orig_shape
                gt = [((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h) for cx, cy, bw, bh in gts]
                det = pr.boxes.xyxy.cpu().numpy().tolist() if pr.boxes is not None else []
                matched = set()
                for d in det:
                    best, bj = 0.0, -1
                    for j, g in enumerate(gt):
                        ix = max(0, min(d[2], g[2]) - max(d[0], g[0]))
                        iy = max(0, min(d[3], g[3]) - max(d[1], g[1]))
                        inter = ix * iy
                        u = (d[2] - d[0]) * (d[3] - d[1]) + (g[2] - g[0]) * (g[3] - g[1]) - inter
                        iou = inter / u if u > 0 else 0
                        if iou > best and j not in matched:
                            best, bj = iou, j
                    if best >= 0.5:
                        matched.add(bj)
                        tp += 1
                    else:
                        fp += 1
                fn += len(gt) - len(matched)
                if not gt:
                    neg_imgs += 1
                    neg_imgs_fp += 1 if det else 0
        res.update({f"at_conf_{cfg['fp_conf']}": {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None,
            "negative_images": neg_imgs, "negative_images_with_fp": neg_imgs_fp,
            "fp_image_rate": neg_imgs_fp / neg_imgs if neg_imgs else None}, "images": len(imgs)})
        results[name] = res
        print(name, json.dumps(res), flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/mvp_train.yaml")
    ap.add_argument("--eval-only", help="evaluate this checkpoint instead of training")
    ap.add_argument("--resume", action="store_true", help="resume an interrupted run from last.pt")
    ap.add_argument("--gpu-wait-timeout", type=float, default=None,
                    help="seconds to wait if a video worker holds the GPU lease (default: wait)")
    ap.add_argument("--no-gpu-lock", action="store_true")
    a = ap.parse_args()
    from video_logo_masker.mvp.gpu import GpuLease

    def note(ev):
        print(f"waiting for GPU lease (held by {ev.get('holder')}) {ev.get('waited_s')}s", flush=True)

    signal.signal(signal.SIGTERM, _interrupt)
    try:
        with GpuLease("training" if not a.eval_only else "evaluation", timeout=a.gpu_wait_timeout, progress=note,
                      enabled=not a.no_gpu_lock):
            _run(a)
    except KeyboardInterrupt:
        what = "evaluation" if a.eval_only else "training"
        print(f"CANCELLED: {what} stopped on request." + ("" if a.eval_only else
              " The last completed epoch is kept in weights/last.pt; continue with --resume."), flush=True)
        sys.exit(130)


def _run(a) -> None:
    cfg = yaml.safe_load((REPO / a.config).read_text())
    out_dir = REPO / cfg["project"] / cfg["run_name"]
    out_dir.mkdir(parents=True, exist_ok=True)

    if a.eval_only:
        ev = evaluate(Path(a.eval_only), cfg, out_dir)
        (out_dir / "eval.json").write_text(json.dumps(ev, indent=1))
        return

    g = gpu_stats()
    free = g.get("vram_total_mb", 0) - g.get("vram_used_mb", 0)
    if free < cfg["min_free_vram_mb"]:
        sys.exit(f"Refusing to train: only {free:.0f} MB VRAM free (need {cfg['min_free_vram_mb']}). GPU stats: {g}")

    import torch
    import ultralytics
    from ultralytics import YOLO

    data_yaml = REPO / cfg["data"]
    manifest = data_yaml.parent / "dataset_manifest.json"
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    record = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_commit": commit, "config": cfg,
              "dataset_manifest_sha256": sha256(manifest) if manifest.exists() else None,
              "base_model_sha256": sha256(REPO / cfg["model"]), "versions": {
                  "python": sys.version.split()[0], "torch": torch.__version__, "ultralytics": ultralytics.__version__,
                  "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
              "gpu_before": g, "ram_before": ram_stats()}
    (out_dir / "run_record.json").write_text(json.dumps(record, indent=1))

    mon = Monitor(out_dir / "resources.csv", cfg["monitor_interval_s"])
    mon.start()
    t0 = time.time()
    try:
        if a.resume:
            model = YOLO(str(out_dir / "weights" / "last.pt"))
            model.train(resume=True)
        else:
            model = YOLO(str(REPO / cfg["model"]))
            model.train(data=str(data_yaml), project=str(REPO / cfg["project"]), name=cfg["run_name"], exist_ok=True,
                        **cfg["train"])
    except KeyboardInterrupt:
        record.update({"status": "cancelled", "cancelled": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                       "train_seconds": round(time.time() - t0), "peak_vram_used_mb_nvidia_smi": mon.peak_vram})
        (out_dir / "run_record.json").write_text(json.dumps(record, indent=1))
        raise
    finally:
        mon.stop_flag.set()
    train_s = time.time() - t0
    best = out_dir / "weights" / "best.pt"
    ev = evaluate(best, cfg, out_dir)
    (out_dir / "eval.json").write_text(json.dumps(ev, indent=1))
    rel_ckpt = REPO / cfg["release_checkpoint"]
    rel_ckpt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, rel_ckpt)
    record.update({"status": "done", "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "train_seconds": round(train_s),
                   "peak_vram_used_mb_nvidia_smi": mon.peak_vram, "best_checkpoint": rel(best),
                   "release_checkpoint": rel(rel_ckpt), "release_sha256": sha256(rel_ckpt), "eval": ev})
    (out_dir / "run_record.json").write_text(json.dumps(record, indent=1))
    print("DONE", json.dumps({"train_seconds": round(train_s), "release": str(rel_ckpt), "eval": ev}), flush=True)


if __name__ == "__main__":
    main()
