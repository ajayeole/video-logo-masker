"""Dataset import / conversion / validation for YOLO-format logo datasets.

Studio dataset layout (Ultralytics): <root>/images/<split>/*.jpg + <root>/labels/<split>/*.txt, class 0 = logo_watermark.
Sources are never modified: folders are read in place, ZIPs are kept under <dataset>/original/, Roboflow exports
are downloaded to <dataset>/original/ by scripts/dataset/download_roboflow.py.
"""
from __future__ import annotations

import hashlib
import json
import random
import shutil
import time
import zipfile
from collections import Counter
from pathlib import Path

import yaml

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_ALIASES = {"train": "train", "valid": "val", "val": "val", "validation": "val", "test": "test"}
CLASS_NAME = "logo_watermark"


class DatasetError(ValueError):
    pass


def _images(d: Path) -> list[Path]:
    return sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXT) if d.is_dir() else []


def _names(root: Path) -> dict[int, str]:
    for cand in [root / "data.yaml", root / "dataset.yaml", *root.glob("*.yaml")]:
        if cand.is_file():
            try:
                y = yaml.safe_load(cand.read_text()) or {}
            except yaml.YAMLError:
                continue
            n = y.get("names")
            if isinstance(n, list):
                return dict(enumerate(map(str, n)))
            if isinstance(n, dict):
                return {int(k): str(v) for k, v in n.items()}
    return {}


def find_root(path: Path, depth: int = 3) -> Path:
    """Locate the dataset root inside an extracted archive (first dir with a known YOLO layout)."""
    if detect_layout(path)["splits"]:
        return path
    if depth:
        for sub in sorted(p for p in path.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
            try:
                return find_root(sub, depth - 1)
            except DatasetError:
                continue
    raise DatasetError(f"no YOLO layout (images/ + labels/) found under {path}")


def detect_layout(root: Path) -> dict:
    """Return {"layout": ..., "splits": {split: (images_dir, labels_dir)}} for the supported YOLO layouts."""
    root = Path(root)
    splits: dict[str, tuple[Path, Path]] = {}
    layout = None
    # A) Roboflow export: <split>/images, <split>/labels
    for d in sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []:
        s = SPLIT_ALIASES.get(d.name.lower())
        if s and (d / "images").is_dir():
            splits[s] = (d / "images", d / "labels")
            layout = "roboflow"
    # B) Ultralytics: images/<split>, labels/<split>
    if not splits and (root / "images").is_dir():
        for d in sorted(p for p in (root / "images").iterdir() if p.is_dir()):
            splits[SPLIT_ALIASES.get(d.name.lower(), d.name)] = (d, root / "labels" / d.name)
            layout = "ultralytics"
        # C) flat: images/*.jpg + labels/*.txt (no split folders)
        if not splits and _images(root / "images"):
            splits["all"] = (root / "images", root / "labels")
            layout = "flat"
    return {"layout": layout, "splits": splits}


def _parse_rows(text: str) -> tuple[list[tuple[int, list[float]]], int]:
    rows, bad = [], 0
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        try:
            cls, vals = int(float(parts[0])), [float(x) for x in parts[1:]]
        except ValueError:
            bad += 1
            continue
        if len(vals) == 4:
            rows.append((cls, vals))
        elif len(vals) >= 6 and len(vals) % 2 == 0:  # polygon -> bounding box
            xs, ys = vals[0::2], vals[1::2]
            x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
            rows.append((cls, [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]))
        else:
            bad += 1
    return rows, bad


def inspect(path: str | Path, sample_labels: int = 3000) -> dict:
    """Fast read-only look at a folder: layout, splits, image counts, original class names and a class histogram."""
    root = Path(path).expanduser()
    if not root.is_dir():
        raise DatasetError(f"not a directory: {root}")
    root = find_root(root)
    lay = detect_layout(root)
    names = _names(root)
    hist: Counter = Counter()
    splits = {}
    seen = 0
    for s, (idir, ldir) in lay["splits"].items():
        imgs = _images(idir)
        labs = sorted(ldir.glob("*.txt")) if ldir.is_dir() else []
        splits[s] = {"images": len(imgs), "label_files": len(labs), "images_dir": str(idir)}
        for lab in labs:
            if seen >= sample_labels:
                break
            seen += 1
            for cls, _ in _parse_rows(lab.read_text(errors="replace"))[0]:
                hist[cls] += 1
    classes = [{"id": c, "name": names.get(c, str(c)), "boxes_sampled": hist.get(c, 0)}
               for c in sorted(set(names) | set(hist))]
    return {"root": str(root), "layout": lay["layout"], "splits": splits, "classes": classes,
            "labels_sampled": seen}


def _split_of(name: str, val_frac: float, seed: int) -> str:
    h = int(hashlib.md5(f"{seed}:{name}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "val" if h < val_frac else "train"


def convert(src_root: Path, dest: Path, keep_classes: list[int] | None = None, val_frac: float = 0.1, seed: int = 42,
            progress=None, cancel=None) -> dict:
    """Copy images and write single-class labels (class 0 = logo_watermark); boxes preserved, polygons -> boxes,
    coordinates clipped to [0,1]. Creates a deterministic val split if the source has none. Source is read-only."""
    lay = detect_layout(src_root)
    if not lay["splits"]:
        raise DatasetError(f"no YOLO layout found in {src_root}")
    keep = set(keep_classes) if keep_classes else None
    has_val = "val" in lay["splits"]
    work = []
    for s, (idir, ldir) in lay["splits"].items():
        for img in _images(idir):
            out_split = s if s in ("train", "val", "test") else s
            if s in ("all", "train") and not has_val:
                out_split = _split_of(img.name, val_frac, seed)
            elif s == "all":
                out_split = "train"
            work.append((img, ldir / (img.stem + ".txt"), out_split))
    stats: dict = {}
    dropped = Counter()
    for i, (img, lab, split) in enumerate(work):
        if cancel and i % 200 == 0 and cancel():
            raise InterruptedError("cancelled during conversion")
        if progress and i % 200 == 0:
            progress({"stage": "convert", "done": i, "total": len(work)})
        (dest / "images" / split).mkdir(parents=True, exist_ok=True)
        (dest / "labels" / split).mkdir(parents=True, exist_ok=True)
        target = dest / "images" / split / img.name
        if target.exists():  # same file name in two source splits: keep both
            target = target.with_name(f"{img.stem}_{hashlib.md5(str(img).encode()).hexdigest()[:6]}{img.suffix}")
        shutil.copy2(img, target)
        rows, _bad = _parse_rows(lab.read_text(errors="replace")) if lab.exists() else ([], 0)
        out = []
        for cls, (cx, cy, w, h) in rows:
            if keep is not None and cls not in keep:
                dropped[cls] += 1
                continue
            x1, y1 = max(0.0, cx - w / 2), max(0.0, cy - h / 2)
            x2, y2 = min(1.0, cx + w / 2), min(1.0, cy + h / 2)
            if x2 - x1 <= 0 or y2 - y1 <= 0:
                continue
            out.append(f"0 {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")
        (dest / "labels" / split / (target.stem + ".txt")).write_text("".join(l + "\n" for l in out))
        st = stats.setdefault(split, {"images": 0, "boxes": 0})
        st["images"] += 1
        st["boxes"] += len(out)
    write_yaml(dest)
    info = {"from": str(src_root), "layout": lay["layout"], "original_names": _names(src_root),
            "kept_classes": sorted(keep) if keep is not None else "all", "dropped_boxes": dict(dropped),
            "mapped_to": {0: CLASS_NAME}, "created_val_split": not has_val, "val_frac": val_frac, "seed": seed,
            "splits": stats, "converted": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (dest / "CONVERSION.json").write_text(json.dumps(info, indent=1))
    return info


def write_yaml(root: Path) -> Path:
    splits = split_dirs(root)
    y = {"path": str(root), "names": {0: CLASS_NAME}}
    for s in ("train", "val", "test"):
        if s in splits:
            y[s] = f"images/{s}"
    p = root / "data.yaml"
    p.write_text(yaml.safe_dump(y, sort_keys=False))
    return p


def split_dirs(root: Path) -> dict[str, Path]:
    d = Path(root) / "images"
    return {p.name: p for p in sorted(d.iterdir()) if p.is_dir()} if d.is_dir() else {}


def quick_counts(root: Path) -> dict:
    out = {}
    for s, d in split_dirs(root).items():
        n = sum(1 for p in d.iterdir() if p.suffix.lower() in IMG_EXT)
        out[s] = {"images": n}
    return out


def extract_zip(zpath: Path, dest: Path) -> Path:
    if not zipfile.is_zipfile(zpath):
        raise DatasetError(f"not a ZIP archive: {zpath}")
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as zf:
        for m in zf.infolist():  # zip-slip guard (extractall also sanitises, be explicit)
            t = (dest / m.filename).resolve()
            if not str(t).startswith(str(dest.resolve())):
                raise DatasetError(f"unsafe path in archive: {m.filename}")
        zf.extractall(dest)
    return find_root(dest)


def _dhash(path: Path) -> int | None:
    try:
        from PIL import Image
        import numpy as np
        px = np.asarray(Image.open(path).convert("L").resize((9, 8)), dtype=np.int16).ravel().tolist()
    except Exception:
        return None
    v = 0
    for r in range(8):
        for c in range(8):
            v = (v << 1) | (px[r * 9 + c] > px[r * 9 + c + 1])
    return v


def validate(root: Path, progress=None, cancel=None, check_images: bool = True, max_issues: int = 200) -> dict:
    """Annotation + image checks and exact / perceptual duplicate detection (within and across splits)."""
    from PIL import Image
    root = Path(root)
    splits = split_dirs(root)
    if not splits:
        raise DatasetError(f"{root} has no images/<split> folders")
    issues: list[dict] = []
    per: dict = {}
    sha_seen: dict[str, tuple[str, str]] = {}
    dh_seen: dict[int, tuple[str, str]] = {}
    dup_exact = dup_exact_cross = dup_percept = dup_percept_cross = 0
    dup_examples: list[dict] = []
    size_bins = Counter()
    total = sum(len(_images(d)) for d in splits.values())
    done = 0

    def issue(kind, split, name, detail=""):
        if len(issues) < max_issues:
            issues.append({"kind": kind, "split": split, "image": name, "detail": detail})

    for s, idir in splits.items():
        ldir = root / "labels" / s
        st = {"images": 0, "boxes": 0, "negatives": 0, "missing_labels": 0, "invalid_rows": 0, "wrong_class": 0,
              "out_of_range": 0, "unreadable": 0}
        for img in _images(idir):
            done += 1
            if cancel and done % 200 == 0 and cancel():
                raise InterruptedError("cancelled during validation")
            if progress and done % 200 == 0:
                progress({"stage": "validate", "done": done, "total": total})
            st["images"] += 1
            lab = ldir / (img.stem + ".txt")
            if not lab.exists():
                st["missing_labels"] += 1
                issue("missing_label", s, img.name)
                rows = []
            else:
                rows, bad = _parse_rows(lab.read_text(errors="replace"))
                if bad:
                    st["invalid_rows"] += bad
                    issue("invalid_row", s, img.name, f"{bad} unparsable rows")
            if not rows:
                st["negatives"] += 1
            for cls, (cx, cy, w, h) in rows:
                st["boxes"] += 1
                if cls != 0:
                    st["wrong_class"] += 1
                    issue("wrong_class", s, img.name, f"class {cls}")
                if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
                    st["out_of_range"] += 1
                    issue("out_of_range", s, img.name, f"{cx:.3f} {cy:.3f} {w:.3f} {h:.3f}")
                a = w * h
                size_bins["tiny (<0.1%)" if a < 0.001 else "small (<1%)" if a < 0.01 else
                          "medium (<10%)" if a < 0.1 else "large"] += 1
            data = img.read_bytes()
            if check_images:
                try:
                    with Image.open(img) as im:
                        im.verify()
                except Exception as exc:
                    st["unreadable"] += 1
                    issue("unreadable_image", s, img.name, str(exc)[:120])
            sha = hashlib.sha1(data).hexdigest()
            if sha in sha_seen:
                dup_exact += 1
                cross = sha_seen[sha][0] != s
                dup_exact_cross += cross
                if len(dup_examples) < 30:
                    dup_examples.append({"type": "exact", "a": f"{sha_seen[sha][0]}/{sha_seen[sha][1]}",
                                         "b": f"{s}/{img.name}", "cross_split": cross})
            else:
                sha_seen[sha] = (s, img.name)
                dh = _dhash(img)
                if dh is not None:
                    if dh in dh_seen:
                        dup_percept += 1
                        cross = dh_seen[dh][0] != s
                        dup_percept_cross += cross
                        if len(dup_examples) < 30:
                            dup_examples.append({"type": "perceptual", "a": f"{dh_seen[dh][0]}/{dh_seen[dh][1]}",
                                                 "b": f"{s}/{img.name}", "cross_split": cross})
                    else:
                        dh_seen[dh] = (s, img.name)
        per[s] = st
    totals = Counter()
    for st in per.values():
        totals.update(st)
    problems = sum(totals[k] for k in ("missing_labels", "invalid_rows", "wrong_class", "out_of_range", "unreadable"))
    return {"validated": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "splits": per, "totals": dict(totals),
            "box_sizes": dict(size_bins), "ok": problems == 0,
            "duplicates": {"exact": dup_exact, "exact_cross_split": dup_exact_cross, "perceptual": dup_percept,
                           "perceptual_cross_split": dup_percept_cross, "examples": dup_examples,
                           "note": "perceptual = identical 64-bit dHash; cross-split duplicates are train/test leakage"},
            "issues": issues, "issues_truncated": problems > len(issues)}


def samples(root: Path, split: str, offset: int = 0, limit: int = 48, which: str = "all", seed: int = 0) -> dict:
    root = Path(root)
    idir = root / "images" / split
    if not idir.is_dir():
        raise DatasetError(f"split {split!r} not found")
    imgs = _images(idir)
    if seed:
        random.Random(seed).shuffle(imgs)
    out = []
    skipped = 0
    for img in imgs:
        lab = root / "labels" / split / (img.stem + ".txt")
        rows = _parse_rows(lab.read_text(errors="replace"))[0] if lab.exists() else []
        if (which == "positive" and not rows) or (which == "negative" and rows):
            continue
        if skipped < offset:
            skipped += 1
            continue
        out.append({"name": img.name, "boxes": [[c, *v] for c, v in rows]})
        if len(out) >= limit:
            break
    return {"split": split, "total": len(imgs), "offset": offset, "items": out}


def find_linked(dataset_dirs: list[Path]) -> list[Path]:
    """Existing YOLO datasets on disk (read-only): <dir>/*/ with images/<split>."""
    found = []
    for base in dataset_dirs:
        if not base.is_dir():
            continue
        for cand in [base, *sorted(p for p in base.iterdir() if p.is_dir()),
                     *sorted(q for p in base.iterdir() if p.is_dir() for q in p.iterdir() if q.is_dir())]:
            if split_dirs(cand) and (cand / "labels").is_dir():
                found.append(cand.resolve())
    return found
