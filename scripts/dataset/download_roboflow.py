#!/usr/bin/env python3
"""Download Roboflow Universe datasets (YOLO format) and convert all classes to `logo_watermark`.

Needs a Roboflow API key in the ROBOFLOW_API_KEY environment variable (never hardcode it).
Originals are kept untouched under datasets/external/raw/roboflow-<project>-v<version>/;
converted single-class copies go to datasets/mvp/roboflow/<project>/ and are picked up by
`scripts/dataset/build_mvp_dataset.py real yaml`.

Usage:
  export ROBOFLOW_API_KEY=...   # from https://app.roboflow.com/settings/api
  python scripts/dataset/download_roboflow.py                       # projects from configs/mvp_dataset.yaml
  python scripts/dataset/download_roboflow.py --project hager7n1/channel-logo-detection --version 2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
# Versions chosen after inspecting Universe metadata (2026-12-07):
#  channel-logo-detection v2: 418 imgs (372/31/15), 6 TV-channel classes, CC BY 4.0, train-only augmentation.
#  logo-dataset-3itmd v9: 27,628 imgs (16,731/10,897), 352 brand classes, Public Domain on Universe
#    (derived from academic-only QMUL-OpenLogo), no augmentation. Scene/product logos, so we cap how many
#    images enter the mixed dataset to keep video-overlay data dominant.
DEFAULT_PROJECTS = [
    {"project": "hager7n1/channel-logo-detection", "version": 2, "max_per_split": None},
    {"project": "raveesh-gupta/logo-dataset-3itmd", "version": 9, "max_per_split": {"train": 4000, "val": 300}},
]
SPLIT_MAP = {"train": "train", "valid": "val", "val": "val", "test": "test"}


def api_get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.loads(r.read().decode())


def latest_version(ws: str, proj: str, key: str) -> int:
    info = api_get(f"https://api.roboflow.com/{ws}/{proj}?api_key={urllib.parse.quote(key)}")
    versions = info.get("project", {}).get("versions") or info.get("versions") or []
    nums = [int(str(v.get("id", "")).rsplit("/", 1)[-1]) for v in versions if v.get("id")]
    if not nums:
        raise SystemExit(f"No versions visible for {ws}/{proj}: {list(info)}")
    return max(nums)


def download(ws: str, proj: str, version: int, key: str, raw_root: Path) -> Path:
    dest = raw_root / f"roboflow-{proj}-v{version}"
    if (dest / "data.yaml").exists():
        print(f"already downloaded: {dest}")
        return dest
    meta = api_get(f"https://api.roboflow.com/{ws}/{proj}/{version}/yolov8?api_key={urllib.parse.quote(key)}")
    for _ in range(60):  # Roboflow may need time to generate the export
        if meta.get("export", {}).get("link"):
            break
        time.sleep(10)
        meta = api_get(f"https://api.roboflow.com/{ws}/{proj}/{version}/yolov8?api_key={urllib.parse.quote(key)}")
    link = meta.get("export", {}).get("link")
    if not link:
        raise SystemExit(f"Roboflow did not return an export link for {ws}/{proj}/{version}: {meta}")
    dest.mkdir(parents=True, exist_ok=True)
    zpath = dest.with_suffix(".zip")
    t0 = time.time()
    urllib.request.urlretrieve(link, zpath)
    print(f"downloaded {zpath.name}: {zpath.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.0f}s", flush=True)
    digest = hashlib.sha256(zpath.read_bytes()).hexdigest()
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(dest)
    (dest / "PROVENANCE.json").write_text(json.dumps({
        "source": f"https://universe.roboflow.com/{ws}/{proj}", "version": version, "format": "yolov8",
        "archive_sha256": digest, "downloaded": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "license": api_get(f"https://api.roboflow.com/{ws}/{proj}?api_key={urllib.parse.quote(key)}")
        .get("project", {}).get("license", "see Universe page"),
    }, indent=1))
    return dest


def convert(src: Path, out: Path, max_per_split: dict | None = None, seed: int = 42) -> dict:
    """Copy images and rewrite every label class id to 0 (logo_watermark), boxes unchanged.

    `max_per_split` optionally keeps a deterministic random subset per split (representative sample).
    """
    import random
    if out.exists():
        shutil.rmtree(out)
    stats = {}
    names = yaml.safe_load((src / "data.yaml").read_text()).get("names")
    for sdir in sorted(p for p in src.iterdir() if p.is_dir() and p.name in SPLIT_MAP):
        split = SPLIT_MAP[sdir.name]
        n_img = n_box = 0
        imgs = sorted((sdir / "images").glob("*"))
        available = len(imgs)
        cap = (max_per_split or {}).get(split)
        if cap and available > cap:
            imgs = sorted(random.Random(f"{seed}:{src.name}:{split}").sample(imgs, cap))
        for img in imgs:
            lab = sdir / "labels" / (img.stem + ".txt")
            lines = []
            if lab.exists():
                for line in lab.read_text().splitlines():
                    parts = line.split()
                    if len(parts) == 5:  # bbox rows only; polygons would need conversion
                        lines.append("0 " + " ".join(parts[1:]))
            (out / "images" / split).mkdir(parents=True, exist_ok=True)
            (out / "labels" / split).mkdir(parents=True, exist_ok=True)
            shutil.copy2(img, out / "images" / split / img.name)
            (out / "labels" / split / (img.stem + ".txt")).write_text("".join(l + "\n" for l in lines))
            n_img += 1
            n_box += len(lines)
        stats[split] = {"images": n_img, "boxes": n_box, "available": available}
    (out / "CONVERSION.json").write_text(json.dumps({"from": str(src.relative_to(REPO)), "original_names": names,
                                                     "max_per_split": max_per_split, "seed": seed,
                                                     "mapped_to": {0: "logo_watermark"}, "splits": stats}, indent=1))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", help="workspace/project (default: both MVP projects)")
    ap.add_argument("--version", type=int)
    a = ap.parse_args()
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        sys.exit("ROBOFLOW_API_KEY is not set. Create a free key at https://app.roboflow.com/settings/api, "
                 "export it, and rerun. Continuing without Roboflow data is supported.")
    projects = [{"project": a.project, "version": a.version, "max_per_split": None}] if a.project else DEFAULT_PROJECTS
    raw_root = REPO / "datasets/external/raw"
    for p in projects:
        ws, proj = p["project"].split("/")
        ver = p["version"] or latest_version(ws, proj, key)
        src = download(ws, proj, ver, key, raw_root)
        stats = convert(src, REPO / "datasets/mvp/roboflow" / proj, p.get("max_per_split"))
        print(f"{ws}/{proj} v{ver}: {stats}")
    print("Now run: python scripts/dataset/build_mvp_dataset.py real yaml")


if __name__ == "__main__":
    main()
