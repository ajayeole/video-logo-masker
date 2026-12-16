#!/usr/bin/env python3
"""Fetch a representative subset of github.com/revanks/logo-images-dataset (no full clone).

The repository holds ~556K scraped images; we only take the cleaner `logodix` folder and at most
N images per brand (default 4 -> ~2.5K files). Uses one GitHub tree API call plus raw downloads.
Output: datasets/external/raw/revanks-logo-images/<folder>/<brand>/<file> + PROVENANCE.json.
Usage: python scripts/dataset/fetch_revanks_subset.py [--per-brand 4] [--folder logodix]
"""
from __future__ import annotations

import argparse
import json
import random
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OWNER_REPO = "revanks/logo-images-dataset"
API = f"https://api.github.com/repos/{OWNER_REPO}"


def get_json(url: str):
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json", "User-Agent": "vlm-dataset"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="logodix")
    ap.add_argument("--per-brand", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = REPO / "datasets/external/raw/revanks-logo-images"
    repo = get_json(API)
    branch = repo["default_branch"]
    commit = get_json(f"{API}/commits/{branch}")["sha"]
    root = get_json(f"{API}/git/trees/{commit}")
    folder_sha = next(t["sha"] for t in root["tree"] if t["path"] == a.folder)
    tree = get_json(f"{API}/git/trees/{folder_sha}?recursive=1")
    files = [t["path"] for t in tree["tree"] if t["type"] == "blob"]
    by_brand: dict[str, list[str]] = {}
    for f in files:
        if "/" in f:
            by_brand.setdefault(f.split("/", 1)[0], []).append(f)
    rng = random.Random(a.seed)
    chosen = [f for b, fl in sorted(by_brand.items()) for f in rng.sample(sorted(fl), min(a.per_brand, len(fl)))]
    print(f"{a.folder}: {len(files)} files, {len(by_brand)} brands (tree truncated={tree.get('truncated')}); fetching {len(chosen)}")

    def fetch(rel: str):
        dst = out / a.folder / rel
        if dst.exists() and dst.stat().st_size:
            return True
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/{OWNER_REPO}/{commit}/{a.folder}/{urllib.parse.quote(rel)}"
        for attempt in range(3):
            try:
                urllib.request.urlretrieve(url, dst)
                return True
            except Exception:
                time.sleep(2 * (attempt + 1))
        return False

    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        ok = list(ex.map(fetch, chosen))
    (out / "PROVENANCE.json").write_text(json.dumps({
        "source": f"https://github.com/{OWNER_REPO}", "commit": commit, "folder": a.folder,
        "folder_files": len(files), "brands": len(by_brand), "per_brand": a.per_brand, "seed": a.seed,
        "requested": len(chosen), "downloaded": sum(ok), "failed": len(ok) - sum(ok),
        "fetched": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "license": "Repository states educational/research use only; original creators retain copyright.",
    }, indent=1))
    print(f"downloaded {sum(ok)}/{len(chosen)} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
