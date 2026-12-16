"""Build before/after review sheets for masked outputs (visual QA for P5).

  python scripts/review_masked.py data/output/mvp/*.report.json --out data/temp/mvp/p5 [--frames 8] [--png-frames 3]

For each report: decodes source and output, picks frames evenly over the video, and writes
<name>_sheet.jpg (rows: source | masked). Also writes full-resolution before/after PNGs for --png-frames frames.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def grab(path: str, idx: list[int]) -> dict[int, np.ndarray]:
    want, out = set(idx), {}
    cap = cv2.VideoCapture(path)
    i = 0
    while want - out.keys():
        ok = cap.grab()
        if not ok:
            break
        if i in want:
            _, f = cap.retrieve()
            out[i] = f
        i += 1
    cap.release()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("reports", nargs="+")
    ap.add_argument("--out", default="data/temp/mvp/p5")
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--png-frames", type=int, default=0)
    ap.add_argument("--width", type=int, default=480)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for rp in a.reports:
        r = json.loads(Path(rp).read_text())
        if not r.get("output") or not Path(r["output"]).exists():
            continue
        n = r["source"]["frames"]
        segs = r.get("segments") or []
        idx = sorted(set(np.linspace(0, n - 1, a.frames + 2).astype(int)[1:-1].tolist()))
        src, dst = grab(r["input"], idx), grab(r["output"], idx)
        name = Path(r["output"]).name
        tiles = []
        for i in idx:
            if i not in src or i not in dst:
                continue
            s, d = src[i], dst[i]
            h = int(s.shape[0] * a.width / s.shape[1])
            pair = np.vstack([cv2.resize(s, (a.width, h)), cv2.resize(d, (a.width, h))])
            masked = any(lo <= i <= hi for lo, hi in segs)
            cv2.putText(pair, f"f{i} t={i / r['source']['fps_float']:.1f}s {'MASK' if masked else '-'}", (6, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            tiles.append(pair)
        if not tiles:
            continue
        cols = 4
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[k:k + cols]) for k in range(0, len(tiles), cols)])
        cv2.imwrite(str(out / f"{name}_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        for j, i in enumerate([i for i in idx if i in src][:a.png_frames]):
            cv2.imwrite(str(out / f"{Path(name).stem}_f{i:06d}_before.png"), src[i])
            cv2.imwrite(str(out / f"{Path(name).stem}_f{i:06d}_after.png"), dst[i])
        print(name, "segments", segs, "->", out / f"{name}_sheet.jpg")


if __name__ == "__main__":
    main()
