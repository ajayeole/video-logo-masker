"""Dataset quality analytics for YOLO-format logo datasets (read-only; results are stored under the Studio home).

analyze(root) -> {
  splits:      per split images / labeled / negatives (no boxes) / missing or empty label files / boxes-per-image
  classes:     box count per class id per split (+ names from data.yaml)
  boxes:       per split + "all": center heatmap (32x18 grid over the image), width x height heatmap (log bins),
               aspect-ratio and area histograms, pixel-size percentiles
  sources:     images per source and split (synthetic_<split>.jsonl background video / logo style when present,
               else the file-name prefix)
  issues:      tiny / out-of-bounds / degenerate / overlapping / duplicate boxes, wrong class, invalid rows,
               missing label files, unreadable images (counts + capped examples with the offending boxes)
  duplicates:  exact (sha1) groups and near-duplicate clusters (64-bit dHash, Hamming distance <= near_bits),
               clustered with union-find
  leakage:     clusters / exact groups that span two splits (train-val, train-test, val-test)
}
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .datasets import _images, _names, _parse_rows, split_dirs

GRID_W, GRID_H = 32, 18
SIZE_EDGES = np.geomspace(0.002, 1.0, 21)           # normalised box width / height bins
AR_EDGES = np.arange(-3.0, 5.01, 0.5)                # log2(width_px / height_px)
AREA_EDGES = np.arange(-5.0, 0.01, 0.25)             # log10(box area / image area)
TINY_PX = 8                                          # min side below this (pixels) = tiny
TINY_AREA = 1e-4                                     # or area below 0.01 % of the image
OOB_TOL = 0.002
OVERLAP_IOU, DUP_IOU = 0.3, 0.9
MAX_EXAMPLES = 150
MAX_CLUSTERS = 300


def _dhash_bytes(data: bytes):
    from PIL import Image
    try:
        im = Image.open(io.BytesIO(data))
        size = im.size
        im.draft("L", (64, 64))
        px = np.asarray(im.convert("L").resize((9, 8)), dtype=np.int16)
    except Exception:
        return None, None
    bits = (px[:, :-1] > px[:, 1:]).ravel()
    return int.from_bytes(np.packbits(bits).tobytes(), "big"), size


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def _sidecars(root: Path) -> dict[tuple[str, str], dict]:
    """(split, file) -> {source, style} from build_mvp_dataset.py sidecars (synthetic_<split>.jsonl)."""
    out = {}
    for f in root.glob("synthetic_*.jsonl"):
        split = f.stem.split("_", 1)[1]
        for line in f.read_text(errors="replace").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            bg = r.get("background") or ""
            styles = sorted({l.get("style", "?") for l in r.get("logos") or []}) or ["no logo"]
            out[(split, r.get("file"))] = {"source": f"synthetic · {Path(bg).parent.name or '?'}",
                                           "style": "+".join(styles)}
    return out


PREFIX_RE = re.compile(r"^([A-Za-z]+(?:[_-][A-Za-z]+)*)")


def _prefix_source(name: str) -> str:
    m = PREFIX_RE.match(Path(name).stem)
    return (m.group(1).lower()[:32] if m else "other")


class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def _hist(values, edges) -> list[int]:
    if not len(values):
        return [0] * (len(edges) - 1)
    v = np.clip(np.asarray(values, dtype=float), edges[0], edges[-1] - 1e-9)
    return np.histogram(v, bins=edges)[0].astype(int).tolist()


def _pct(values) -> dict:
    if not len(values):
        return {}
    a = np.asarray(values, dtype=float)
    return {f"p{q}": round(float(np.percentile(a, q)), 1) for q in (5, 25, 50, 75, 95)} | {"min": round(float(a.min()), 1),
                                                                                         "max": round(float(a.max()), 1)}


def analyze(root: Path, progress=None, cancel=None, near_bits: int = 4) -> dict:
    root = Path(root)
    splits = split_dirs(root)
    if not splits:
        raise ValueError(f"{root} has no images/<split> folders")
    names = _names(root)
    single_class = len(names) <= 1
    side = _sidecars(root)
    t0 = time.time()
    total = sum(len(_images(d)) for d in splits.values())
    files: list[tuple[str, str]] = []           # (split, name) per image index
    dh: list[int] = []
    dh_idx: list[int] = []
    sha_groups: dict[str, list[int]] = defaultdict(list)
    per_split: dict = {}
    classes: dict = {}
    sources: dict = defaultdict(Counter)
    styles: dict = defaultdict(Counter)
    issues: dict = defaultdict(list)
    issue_n: Counter = Counter()
    box = {s: {"cx": [], "cy": [], "w": [], "h": [], "wpx": [], "hpx": [], "ar": [], "area": []} for s in [*splits, "all"]}
    done = 0

    def issue(kind, split, name, detail="", boxes=None):
        issue_n[kind] += 1
        if len(issues[kind]) < MAX_EXAMPLES:
            issues[kind].append({"split": split, "image": name, "detail": detail, **({"boxes": boxes} if boxes else {})})

    for s, idir in splits.items():
        ldir = root / "labels" / s
        st = {"images": 0, "labeled": 0, "negatives": 0, "missing_label_file": 0, "empty_label_file": 0, "boxes": 0,
              "boxes_per_image": Counter()}
        cls_c = Counter()
        for img in _images(idir):
            done += 1
            if done % 250 == 0:
                if cancel and cancel():
                    raise InterruptedError("cancelled during analysis")
                if progress:
                    progress({"stage": "scan", "done": done, "total": total})
            idx = len(files)
            files.append((s, img.name))
            st["images"] += 1
            data = img.read_bytes()
            sha_groups[hashlib.sha1(data).hexdigest()].append(idx)
            h, size = _dhash_bytes(data)
            if h is None:
                issue("unreadable_image", s, img.name)
            else:
                dh.append(h)
                dh_idx.append(idx)
            W, H = size or (0, 0)
            sc = side.get((s, img.name))
            sources[s][sc["source"] if sc else _prefix_source(img.name)] += 1
            if sc:
                styles[s][sc["style"]] += 1
            lab = ldir / (img.stem + ".txt")
            rows = []
            if not lab.exists():
                st["missing_label_file"] += 1
                issue("missing_label_file", s, img.name, "no .txt label file (treated as a negative)")
            else:
                text = lab.read_text(errors="replace")
                rows, bad = _parse_rows(text)
                if bad:
                    issue("invalid_row", s, img.name, f"{bad} unparsable row(s)")
                if not text.strip():
                    st["empty_label_file"] += 1
            st["boxes_per_image"][min(len(rows), 5)] += 1
            if rows:
                st["labeled"] += 1
            else:
                st["negatives"] += 1
            xyxy = []
            for cls, (cx, cy, w, h_) in rows:
                st["boxes"] += 1
                cls_c[cls] += 1
                bx = [round(cx, 5), round(cy, 5), round(w, 5), round(h_, 5)]
                if cls != 0 and single_class:
                    issue("wrong_class", s, img.name, f"class {cls} in a single-class dataset", [bx])
                if w <= 0 or h_ <= 0:
                    issue("degenerate_box", s, img.name, f"w={w:.4f} h={h_:.4f}", [bx])
                    continue
                x1, y1, x2, y2 = cx - w / 2, cy - h_ / 2, cx + w / 2, cy + h_ / 2
                if x1 < -OOB_TOL or y1 < -OOB_TOL or x2 > 1 + OOB_TOL or y2 > 1 + OOB_TOL:
                    issue("out_of_bounds", s, img.name, f"x {x1:.3f}..{x2:.3f} y {y1:.3f}..{y2:.3f}", [bx])
                wpx, hpx = w * W, h_ * H
                if W and (min(wpx, hpx) < TINY_PX or w * h_ < TINY_AREA):
                    issue("tiny_box", s, img.name, f"{wpx:.0f}x{hpx:.0f} px", [bx])
                for key in (s, "all"):
                    b = box[key]
                    b["cx"].append(min(max(cx, 0), 0.9999))
                    b["cy"].append(min(max(cy, 0), 0.9999))
                    b["w"].append(w)
                    b["h"].append(h_)
                    if W:
                        b["wpx"].append(wpx)
                        b["hpx"].append(hpx)
                        b["ar"].append(math.log2(max(wpx, 1e-3) / max(hpx, 1e-3)))
                    b["area"].append(math.log10(max(w * h_, 1e-6)))
                xyxy.append((x1, y1, x2, y2, bx))
            for i in range(len(xyxy)):
                for j in range(i + 1, len(xyxy)):
                    iou = _iou(xyxy[i][:4], xyxy[j][:4])
                    if iou >= DUP_IOU:
                        issue("duplicate_box", s, img.name, f"IoU {iou:.2f}", [xyxy[i][4], xyxy[j][4]])
                    elif iou >= OVERLAP_IOU:
                        issue("overlapping_boxes", s, img.name, f"IoU {iou:.2f}", [xyxy[i][4], xyxy[j][4]])
        st["boxes_per_image"] = {("5+" if k == 5 else str(k)): v for k, v in sorted(st["boxes_per_image"].items())}
        per_split[s] = st
        classes[s] = {str(k): v for k, v in sorted(cls_c.items())}
    if progress:
        progress({"stage": "duplicates", "done": total, "total": total})

    # ---- box geometry summaries
    boxes_out = {}
    for key, b in box.items():
        grid = np.zeros((GRID_H, GRID_W), dtype=int)
        if b["cx"]:
            gx = (np.asarray(b["cx"]) * GRID_W).astype(int)
            gy = (np.asarray(b["cy"]) * GRID_H).astype(int)
            np.add.at(grid, (gy, gx), 1)
        wh = np.zeros((len(SIZE_EDGES) - 1, len(SIZE_EDGES) - 1), dtype=int)
        if b["w"]:
            w = np.clip(np.asarray(b["w"]), SIZE_EDGES[0], 1 - 1e-9)
            h = np.clip(np.asarray(b["h"]), SIZE_EDGES[0], 1 - 1e-9)
            wh = np.histogram2d(h, w, bins=[SIZE_EDGES, SIZE_EDGES])[0].astype(int)
        boxes_out[key] = {"count": len(b["cx"]), "center_grid": grid.tolist(), "wh_grid": wh.tolist(),
                          "aspect_hist": _hist(b["ar"], AR_EDGES), "area_hist": _hist(b["area"], AREA_EDGES),
                          "width_px": _pct(b["wpx"]), "height_px": _pct(b["hpx"])}

    # ---- duplicates: exact groups + near-duplicate clusters on dHash
    exact = [g for g in sha_groups.values() if len(g) > 1]
    uf = _UF(len(files))
    for g in exact:
        for x in g[1:]:
            uf.union(g[0], x)
    near_pairs = 0
    if dh:
        arr = np.array(dh, dtype=np.uint64)
        for i in range(len(arr) - 1):
            if i % 2000 == 0 and cancel and cancel():
                raise InterruptedError("cancelled during duplicate search")
            d = np.bitwise_count(arr[i + 1:] ^ arr[i])
            for j in np.nonzero(d <= near_bits)[0]:
                uf.union(dh_idx[i], dh_idx[i + 1 + int(j)])
                near_pairs += 1
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(len(files)):
        groups[uf.find(i)].append(i)
    clusters = []
    exact_sets = [set(g) for g in exact]
    leak = Counter()
    leak_exact = Counter()
    for members in groups.values():
        if len(members) < 2:
            continue
        sp = Counter(files[i][0] for i in members)
        pairs = sorted({"-".join(sorted((a, b))) for a in sp for b in sp if a < b})
        for p in pairs:
            leak[p] += 1
        clusters.append({"size": len(members), "splits": dict(sp), "cross_split": len(sp) > 1, "pairs": pairs,
                         "members": [{"split": files[i][0], "image": files[i][1]} for i in members[:12]]})
    for g in exact_sets:
        sp = {files[i][0] for i in g}
        for p in sorted({"-".join(sorted((a, b))) for a in sp for b in sp if a < b}):
            leak_exact[p] += 1
    clusters.sort(key=lambda c: (not c["cross_split"], -c["size"]))
    in_clusters = sum(c["size"] for c in clusters)
    return {
        "analyzed": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "seconds": round(time.time() - t0, 1), "root": str(root),
        "images": total, "names": {str(k): v for k, v in names.items()},
        "splits": per_split, "classes": classes,
        "sources": {"by": "synthetic_<split>.jsonl background" if side else "file-name prefix",
                    "counts": {s: dict(c.most_common(25)) for s, c in sources.items()},
                    "styles": {s: dict(c.most_common(12)) for s, c in styles.items()}},
        "boxes": boxes_out,
        "bins": {"size_edges": [round(float(x), 4) for x in SIZE_EDGES], "aspect_edges_log2": AR_EDGES.tolist(),
                 "area_edges_log10": AREA_EDGES.tolist(), "grid": [GRID_W, GRID_H]},
        "thresholds": {"tiny_px": TINY_PX, "tiny_area": TINY_AREA, "out_of_bounds_tol": OOB_TOL,
                       "overlap_iou": OVERLAP_IOU, "duplicate_box_iou": DUP_IOU, "near_duplicate_bits": near_bits},
        "issues": {"counts": dict(issue_n), "examples": dict(issues)},
        "duplicates": {"exact_groups": len(exact), "exact_images": sum(len(g) for g in exact),
                       "near_pairs": near_pairs, "clusters": len(clusters), "images_in_clusters": in_clusters,
                       "cross_split_clusters": sum(c["cross_split"] for c in clusters),
                       "list": clusters[:MAX_CLUSTERS], "truncated": len(clusters) > MAX_CLUSTERS},
        "leakage": {"clusters_by_pair": dict(leak), "exact_by_pair": dict(leak_exact),
                    "ok": not leak, "note": "a cluster spanning two splits means near-identical images are in both "
                                            "(train/test leakage inflates metrics)"},
    }


def summary(a: dict) -> dict:
    return {"analyzed": a["analyzed"], "images": a["images"], "issues": a["issues"]["counts"],
            "clusters": a["duplicates"]["clusters"], "cross_split_clusters": a["duplicates"]["cross_split_clusters"],
            "negatives": sum(s["negatives"] for s in a["splits"].values()), "leakage_ok": a["leakage"]["ok"]}
