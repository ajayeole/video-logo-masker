#!/usr/bin/env python3
"""Build the single-class `logo_watermark` YOLO dataset for the MVP.

Steps (run all with `all`, or individually):
  logos  - copy/extract logo artwork sources, derive alpha, dedupe, identity-disjoint split
  frames - sample frames from repo videos (whole-video split) for synthetic backgrounds
  synth  - composite watermark-style logos + hard negatives onto real video frames
  real   - convert reviewed real annotations (and Roboflow exports if present) to logo_watermark
  yaml   - write data.yaml files and the dataset manifest

Originals are never modified: archives are copied, outputs go to `output_root`.
Usage: python scripts/dataset/build_mvp_dataset.py --config configs/mvp_dataset.yaml all
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

LOG = logging.getLogger("build_mvp_dataset")
REPO = Path(__file__).resolve().parents[2]
IMG_EXT = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}
BRAND_STOP = {"logo", "logos", "vector", "icon", "new", "old", "preview", "symbol", "emblem", "free",
              "download", "png", "eps", "svg", "ai", "the", "transparent", "hd", "official", "image"}


# ----------------------------------------------------------------------------- helpers
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash(gray: np.ndarray) -> int:
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int(sum(1 << i for i, b in enumerate(bits) if b))


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def brand_key(name: str) -> str:
    tokens = [t for t in re.split(r"[^a-z0-9]+", name.lower()) if t]
    tokens = [t for t in tokens if t not in BRAND_STOP and not re.fullmatch(r"\d+x\d+|\d{1,2}", t)]
    return " ".join(tokens[:3]) or name.lower()


def rel_repo(path) -> str:
    """Repo-relative path when inside the repo, else absolute (inputs may live in another checkout)."""
    p = Path(path)
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


def roots(cfg: dict) -> tuple[Path, Path, Path]:
    """(frames_root, logos_root, roboflow_root): inputs of synth/real/yaml. Default: under output_root."""
    out_root = resolve(cfg["output_root"])
    return (resolve(cfg["frames_root"]) if cfg.get("frames_root") else out_root / "frames",
            resolve(cfg["logos_root"]) if cfg.get("logos_root") else out_root / "logos",
            resolve(cfg["roboflow_root"]) if cfg.get("roboflow_root") else out_root / "roboflow")


def progress(**kw) -> None:
    """Machine-readable progress line for the Studio (scripts/studio parses lines starting with PROGRESS)."""
    print("PROGRESS " + json.dumps(kw), flush=True)


def resolve(path: str) -> Path:
    p = Path(os.path.expanduser(path))
    return p if p.is_absolute() else REPO / p


def to_rgba_with_alpha(img: Image.Image) -> np.ndarray | None:
    """Return RGBA uint8 array; derive alpha from a uniform border background when absent."""
    img = img.convert("RGBA")
    arr = np.array(img)
    alpha = arr[..., 3]
    if (alpha < 250).mean() > 0.02:  # real transparency present
        out = arr
    else:
        rgb = arr[..., :3].astype(np.int16)
        border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
        bg = np.median(border, axis=0)
        if np.abs(border - bg).max(axis=1).mean() > 25:
            out = arr  # non-uniform background: keep as opaque plate (realistic boxed bug)
            out[..., 3] = 255
        else:
            dist = np.abs(rgb - bg).max(axis=2).astype(np.float32)
            a = np.clip((dist - 12.0) / 30.0, 0, 1)
            out = arr.copy()
            out[..., 3] = (a * 255).astype(np.uint8)
    ys, xs = np.where(out[..., 3] > 20)
    if len(xs) == 0:
        return None
    out = out[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    h, w = out.shape[:2]
    if min(h, w) < 16 or (out[..., 3] > 20).mean() < 0.03:
        return None
    s = 512 / max(h, w)
    if s < 1:
        out = cv2.resize(out, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    return out


def logo_hash(rgba: np.ndarray) -> int:
    a = rgba[..., 3:4].astype(np.float32) / 255
    gray = cv2.cvtColor(rgba[..., :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
    comp = gray * a[..., 0] + 128 * (1 - a[..., 0])
    return dhash(comp.astype(np.uint8))


# ----------------------------------------------------------------------------- step: logos
def step_logos(cfg: dict) -> None:
    out_root = resolve(cfg["output_root"])
    ext_root = resolve(cfg["external_root"])
    rng = random.Random(cfg["seed"])
    items: list[dict] = []
    sources_meta = {}

    kag = cfg["logo_sources"].get("kaggle_popular_brand_logos")
    if kag:
        arch = next((resolve(p) for p in kag["archive_candidates"] if resolve(p).exists()), None)
        if arch is None:
            LOG.warning("Kaggle archive not found (candidates %s); skipping", kag["archive_candidates"])
        else:
            digest = sha256_file(arch)
            dest_dir = ext_root / "kaggle-popular-brand-logos"
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / f"archive-{digest[:12]}.zip"
            if not dest.exists():
                shutil.copy2(arch, dest)
            sources_meta["kaggle_popular_brand_logos"] = {
                "url": kag["url"], "archive_copied_from": str(arch.name), "archive_sha256": digest,
                "license": kag["license"]}
            with zipfile.ZipFile(dest) as zf:
                names = {}
                if "LogoDatabase.csv" in zf.namelist():
                    for row in csv.DictReader(io.TextIOWrapper(zf.open("LogoDatabase.csv"), "utf-8", errors="replace")):
                        names[row.get("fileName", "").strip()] = row.get("logoName", "").strip()
                for n in zf.namelist():
                    p = Path(n)
                    if p.suffix.lower() not in IMG_EXT:
                        continue
                    brand = names.get(p.name) or p.stem
                    items.append({"source": "kaggle_popular_brand_logos", "orig": n, "brand": brand,
                                  "loader": ("zip", str(dest), n)})

    rev = cfg["logo_sources"].get("revanks_logo_images")
    if rev:
        root = ext_root / rev["clone_dir"]
        files = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT and ".git" not in p.parts) if root.exists() else []
        if not files:
            LOG.warning("revanks clone missing or empty at %s; skipping", root)
        else:
            prov = root / "PROVENANCE.json"
            provenance = json.loads(prov.read_text()) if prov.exists() else {}
            sources_meta["revanks_logo_images"] = {"url": rev["url"], "commit": provenance.get("commit"),
                                                   "subset": provenance, "license": rev["license"],
                                                   "files_available": len(files)}
            by_brand: dict[str, list[Path]] = {}
            for f in files:
                rel = f.relative_to(root)
                brand = rel.parts[-2] if len(rel.parts) > 1 else re.sub(r"[_\-\d]+$", "", f.stem)
                by_brand.setdefault(brand, []).append(f)
            for brand, fl in sorted(by_brand.items()):
                for f in rng.sample(fl, min(len(fl), rev["max_images_per_brand"])):
                    items.append({"source": "revanks_logo_images", "orig": str(f.relative_to(root)), "brand": brand,
                                  "loader": ("file", str(f))})
    LOG.info("logo candidates: %d", len(items))

    # load + alpha + hash
    kept = []
    rejected = 0
    zcache: dict[str, zipfile.ZipFile] = {}
    for it in items:
        try:
            if it["loader"][0] == "zip":
                zf = zcache.setdefault(it["loader"][1], zipfile.ZipFile(it["loader"][1]))
                raw = zf.read(it["loader"][2])
            else:
                raw = Path(it["loader"][1]).read_bytes()
            img = Image.open(io.BytesIO(raw))
            img.seek(0)
            rgba = to_rgba_with_alpha(img)
        except Exception as exc:  # corrupt/unsupported image
            LOG.debug("reject %s: %s", it["orig"], exc)
            rgba = None
        if rgba is None:
            rejected += 1
            continue
        it["sha256"] = hashlib.sha256(raw).hexdigest()
        it["dhash"] = logo_hash(rgba)
        it["key"] = brand_key(it["brand"])
        it["rgba"] = rgba
        kept.append(it)
    LOG.info("loaded %d logos, rejected %d (corrupt/too small/empty)", len(kept), rejected)

    # exact + near duplicate removal; near-dups also merge identity groups
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    uniq, seen_sha, dupes = [], set(), 0
    hashes = []
    for it in kept:
        if it["sha256"] in seen_sha:
            dupes += 1
            continue
        near = [j for j, h in enumerate(hashes) if hamming(h, it["dhash"]) <= cfg["dedupe_hamming"]]
        if near:
            dupes += 1
            parent[find(it["key"])] = find(uniq[near[0]]["key"])  # same visual identity => same split
            continue
        seen_sha.add(it["sha256"])
        hashes.append(it["dhash"])
        uniq.append(it)
    LOG.info("after dedupe: %d unique (%d duplicates removed)", len(uniq), dupes)

    # identity-disjoint split by brand group
    groups = sorted({find(it["key"]) for it in uniq})
    ratios = cfg["identity_split"]
    held = [s.lower() for s in cfg["heldout_brand_substrings"]]
    assign = {}
    for g in groups:
        if any(s in g for s in held):
            assign[g] = "test"
            continue
        u = int(hashlib.md5(f"{cfg['seed']}:{g}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        assign[g] = "train" if u < ratios["train"] else ("val" if u < ratios["train"] + ratios["val"] else "test")
    logo_dir = out_root / "logos"
    if logo_dir.exists():
        shutil.rmtree(logo_dir)
    manifest = []
    for i, it in enumerate(uniq):
        split = assign[find(it["key"])]
        lid = f"{it['source'][:3]}_{i:05d}"
        p = logo_dir / split / f"{lid}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(it["rgba"]).save(p)
        manifest.append({"id": lid, "split": split, "source": it["source"], "original": it["orig"],
                         "brand": it["brand"], "identity_group": find(it["key"]), "sha256": it["sha256"],
                         "dhash": f"{it['dhash']:016x}", "size": list(it["rgba"].shape[:2][::-1])})
    counts = {s: sum(1 for m in manifest if m["split"] == s) for s in ("train", "val", "test")}
    gcounts = {s: len({m["identity_group"] for m in manifest if m["split"] == s}) for s in ("train", "val", "test")}
    # leakage check: no identity group in more than one split
    gsplits: dict[str, set] = {}
    for m in manifest:
        gsplits.setdefault(m["identity_group"], set()).add(m["split"])
    leaks = [g for g, s in gsplits.items() if len(s) > 1]
    assert not leaks, f"identity leakage across splits: {leaks[:5]}"
    (logo_dir / "manifest.json").write_text(json.dumps({
        "sources": sources_meta, "candidates": len(items), "rejected": rejected, "duplicates_removed": dupes,
        "logos_per_split": counts, "identity_groups_per_split": gcounts, "logos": manifest}, indent=1))
    LOG.info("logos per split %s; identity groups %s", counts, gcounts)


# ----------------------------------------------------------------------------- step: frames
def step_frames(cfg: dict) -> None:
    out_root = resolve(cfg["output_root"]) / "frames"
    fc = cfg["frames"]
    meta = {}
    for name, v in fc["videos"].items():
        src = resolve(v["path"])
        d = out_root / name
        if not src.exists():
            LOG.warning("video %s missing (%s); skipping", name, src)
            continue
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(src), "-vf", f"fps=1/{fc['every_seconds']}",
                        "-q:v", "2", str(d / "f_%05d.jpg")], check=True)
        kept_hashes, removed = [], 0
        for f in sorted(d.glob("*.jpg")):
            g = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            h = dhash(g)
            if any(hamming(h, k) <= fc["dedupe_hamming"] for k in kept_hashes):
                f.unlink()
                removed += 1
            else:
                kept_hashes.append(h)
        meta[name] = {"path": v["path"], "sha256": sha256_file(src), "role": v["role"], "exclude": v["exclude"],
                      "frames": len(kept_hashes), "near_duplicates_removed": removed}
        LOG.info("frames %s: kept %d removed %d", name, len(kept_hashes), removed)
    (out_root / "manifest.json").write_text(json.dumps(meta, indent=1))


# ----------------------------------------------------------------------------- synthetic composition
WORDS = ("news live breaking update report today world sport match final score city weather market tech "
         "interview special coverage episode season highlights replay studio channel exclusive morning night "
         "president minister team league cup goal win loss election science health music show talk").split()
NAMES = ["Sarah Lee", "John Carter", "Amina Bello", "Raj Patel", "Maria Lopez", "Chen Wei", "Omar Haddad",
         "Heather Murdock", "Bill France", "Quinton M.", "Ana Silva", "Kenji Sato"]


def _fonts() -> list[str]:
    fonts = []
    for d in ("dejavu", "liberation", "ubuntu", "freefont", "noto"):
        for f in Path("/usr/share/fonts/truetype", d).glob("*.ttf"):
            n = f.name
            if re.search(r"(Sans|Serif|Mono|Ubuntu|Free)", n) and not re.search(r"(Noto(Sans|Serif)[A-Z][a-z]+[A-Z]|Math|Symbol|Emoji)", n):
                fonts.append(str(f))
    return sorted(fonts)[:60]


def _font(rng, fonts, size):
    if fonts:
        try:
            return ImageFont.truetype(rng.choice(fonts), size)
        except OSError:
            pass
    return ImageFont.load_default()


def _text(rng, n=None):
    n = n or rng.randint(2, 6)
    t = " ".join(rng.choice(WORDS) for _ in range(n))
    return t.upper() if rng.random() < 0.4 else t.capitalize()


def draw_hard_negative(img: Image.Image, rng: random.Random, fonts: list[str]) -> str:
    """Draw an unlabeled overlay that a watermark detector must ignore."""
    W, H = img.size
    d = ImageDraw.Draw(img, "RGBA")
    kind = rng.choice(["subtitle", "subtitle", "lower_third", "lower_third", "scoreboard", "scoreboard", "tag", "tag",
                       "ticker", "shapes", "shapes", "big_text"])
    if kind == "subtitle":
        size = int(H * rng.uniform(0.035, 0.06))
        f = _font(rng, fonts, size)
        lines = [_text(rng, rng.randint(3, 7)) for _ in range(rng.randint(1, 2))]
        y = H * rng.uniform(0.78, 0.9)
        col = rng.choice([(255, 255, 255, 255), (255, 235, 60, 255), (240, 240, 240, 230)])
        for i, line in enumerate(lines):
            tw = d.textlength(line, font=f)
            d.text(((W - tw) / 2, y + i * size * 1.2), line, font=f, fill=col, stroke_width=max(1, size // 12),
                   stroke_fill=(0, 0, 0, 255))
    elif kind == "lower_third":
        x0, y0 = W * rng.uniform(0.02, 0.1), H * rng.uniform(0.7, 0.85)
        w, h = W * rng.uniform(0.25, 0.55), H * rng.uniform(0.07, 0.12)
        col = tuple(rng.randint(0, 255) for _ in range(3)) + (rng.randint(170, 255),)
        d.rectangle([x0, y0, x0 + w, y0 + h], fill=col)
        f1, f2 = _font(rng, fonts, int(h * 0.42)), _font(rng, fonts, int(h * 0.25))
        d.text((x0 + h * 0.2, y0 + h * 0.05), rng.choice(NAMES).upper(), font=f1, fill=(255, 255, 255, 255))
        d.text((x0 + h * 0.2, y0 + h * 0.6), _text(rng, 4), font=f2, fill=(255, 255, 255, 230))
    elif kind == "scoreboard":
        w, h = W * rng.uniform(0.18, 0.32), H * rng.uniform(0.05, 0.08)
        corner = rng.choice(["tl", "tr", "bl", "br", "tc"])
        x0 = {"tl": W * 0.03, "bl": W * 0.03, "tr": W * 0.97 - w, "br": W * 0.97 - w, "tc": (W - w) / 2}[corner]
        y0 = H * 0.04 if corner in ("tl", "tr", "tc") else H * 0.9 - h
        d.rectangle([x0, y0, x0 + w, y0 + h], fill=(rng.randint(0, 40),) * 3 + (rng.randint(170, 240),))
        f = _font(rng, fonts, int(h * 0.6))
        a, b = ("".join(rng.choice("ABCDEFGHIJKLMNOPRSTUVWXYZ") for _ in range(3)) for _ in range(2))
        s = f"{a} {rng.randint(0, 9)} - {rng.randint(0, 9)} {b}  {rng.randint(0, 90):02d}:{rng.randint(0, 59):02d}"
        d.text((x0 + h * 0.2, y0 + h * 0.15), s, font=f, fill=(255, 255, 255, 255))
    elif kind == "tag":
        size = int(H * rng.uniform(0.022, 0.04))
        f = _font(rng, fonts, size)
        corner = rng.random() < 0.3
        x0 = W * (0.03 if rng.random() < 0.5 else 0.7) if corner else W * rng.uniform(0.1, 0.6)
        y0 = H * (0.04 if rng.random() < 0.5 else 0.88) if corner else H * rng.uniform(0.15, 0.75)
        lines = [rng.choice(["Mosul, Iraq", "London, UK", "Lagos, Nigeria", "Paris", "Tokyo, Japan", "LIVE"]),
                 rng.choice(["July 3, 2017", "10:42 AM", "Archive footage", "Courtesy: Reuters"])]
        if rng.random() < 0.5:
            d.rectangle([x0 - 4, y0 - 4, x0 + size * 8, y0 + size * 2.6], fill=(0, 0, 0, rng.randint(80, 200)))
        for i, l in enumerate(lines):
            d.text((x0, y0 + i * size * 1.25), l, font=f, fill=(255, 255, 255, 240))
    elif kind == "ticker":
        h = H * rng.uniform(0.05, 0.08)
        y0 = H - h - H * rng.uniform(0, 0.05)
        d.rectangle([0, y0, W, y0 + h], fill=tuple(rng.randint(0, 200) for _ in range(3)) + (230,))
        f = _font(rng, fonts, int(h * 0.6))
        d.text((W * 0.02, y0 + h * 0.15), "  •  ".join(_text(rng, 5) for _ in range(4)), font=f, fill=(255, 255, 255, 255))
    elif kind == "big_text":
        size = int(H * rng.uniform(0.07, 0.14))
        f = _font(rng, fonts, size)
        d.text((W * rng.uniform(0.05, 0.4), H * rng.uniform(0.2, 0.6)), _text(rng, rng.randint(1, 3)), font=f,
               fill=(255, 255, 255, rng.randint(180, 255)), stroke_width=rng.choice([0, 2]), stroke_fill=(0, 0, 0, 255))
    else:  # ordinary graphics
        for _ in range(rng.randint(1, 4)):
            x0, y0 = rng.uniform(0, W * 0.8), rng.uniform(0, H * 0.8)
            w, h = rng.uniform(W * 0.05, W * 0.3), rng.uniform(H * 0.02, H * 0.2)
            col = tuple(rng.randint(0, 255) for _ in range(3)) + (rng.randint(80, 220),)
            if rng.random() < 0.5:
                d.rectangle([x0, y0, x0 + w, y0 + h], fill=col)
            else:
                d.line([x0, y0, x0 + w, y0 + h], fill=col, width=rng.randint(2, 8))
    return kind


def style_logo(rgba: np.ndarray, rng: random.Random, styles: dict) -> tuple[np.ndarray, str]:
    out = rgba.astype(np.float32).copy()
    style = rng.choices(list(styles), weights=list(styles.values()))[0]
    if style == "white":
        out[..., :3] = 255
    elif style == "dark":
        out[..., :3] = rng.uniform(10, 60)
    elif style == "gray":
        g = out[..., :3] @ np.array([0.299, 0.587, 0.114], np.float32)
        out[..., :3] = g[..., None]
    elif style == "tint":
        out[..., :3] = np.array([rng.uniform(0, 255) for _ in range(3)], np.float32)
    elif style == "outline_white":
        out[..., :3] = 255
    else:
        out[..., :3] = np.clip(out[..., :3] * rng.uniform(0.75, 1.25), 0, 255)
    return out, style


def paste_logo(canvas: np.ndarray, logo: np.ndarray, rng: random.Random, sc: dict, style: str) -> tuple | None:
    H, W = canvas.shape[:2]
    lh, lw = logo.shape[:2]
    lo, hi = sc["logo_width_frac"]
    wf = math.exp(rng.uniform(math.log(lo), math.log(hi)))
    tw = max(8, int(W * wf))
    th = int(tw * lh / lw)
    if th > 0.3 * H:
        th = int(0.3 * H)
        tw = int(th * lw / lh)
    if tw < 6 or th < 6:
        return None
    lg = cv2.resize(logo, (tw, th), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.3:
        k = rng.choice([3, 5])
        lg = cv2.GaussianBlur(lg, (k, k), rng.uniform(0.3, 1.0))
    op = rng.uniform(*sc["opacity"]) if rng.random() < 0.6 else rng.uniform(0.75, 1.0)
    alpha = lg[..., 3:4] / 255.0 * op
    if rng.random() < sc["corner_prob"]:
        mx, my = W * rng.uniform(0.01, 0.07), H * rng.uniform(0.01, 0.08)
        x = mx if rng.random() < 0.5 else W - tw - mx
        y = my if rng.random() < 0.5 else H - th - my
    else:
        x, y = rng.uniform(0, W - tw), rng.uniform(0, H - th)
    if rng.random() < sc["partial_out_prob"]:
        side = rng.choice(["l", "r", "t", "b"])
        frac = rng.uniform(0.0, 0.5)
        x = -tw * frac if side == "l" else (W - tw * (1 - frac) if side == "r" else x)
        y = -th * frac if side == "t" else (H - th * (1 - frac) if side == "b" else y)
    x, y = int(x), int(y)
    x1, y1, x2, y2 = max(0, x), max(0, y), min(W, x + tw), min(H, y + th)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    sl = (slice(y1 - y, y2 - y), slice(x1 - x, x2 - x))
    a = alpha[sl]
    before = canvas[y1:y2, x1:x2].copy()
    if style == "outline_white":  # soft dark shadow under white logo
        sh = cv2.GaussianBlur(a[..., 0], (0, 0), 2)[..., None] * 0.6
        canvas[y1:y2, x1:x2] = canvas[y1:y2, x1:x2] * (1 - sh)
    canvas[y1:y2, x1:x2] = canvas[y1:y2, x1:x2] * (1 - a) + lg[sl][..., :3] * a
    # reject (and undo) logos that end up practically invisible against this background
    m = a[..., 0] > 0.1
    contrast = float(np.abs(canvas[y1:y2, x1:x2] - before).max(axis=2)[m].mean()) if m.any() else 0.0
    if contrast < sc.get("min_contrast", 8):
        canvas[y1:y2, x1:x2] = before
        return None
    vis = a[..., 0] > 0.04
    ys, xs = np.where(vis)
    if len(xs) == 0:
        return None
    bx1, by1, bx2, by2 = x1 + xs.min(), y1 + ys.min(), x1 + xs.max() + 1, y1 + ys.max() + 1
    if (bx2 - bx1) < sc["min_visible_box_px"] or (by2 - by1) < sc["min_visible_box_px"]:
        return None
    if (x2 - x1) * (y2 - y1) < 0.5 * tw * th:
        return None
    return (bx1, by1, bx2, by2, round(op, 3))


def pick_crop(shape, zones, rng, min_area):
    H, W = shape[:2]
    zpx = [(z[0] * W, z[1] * H, z[2] * W, z[3] * H) for z in zones]
    for _ in range(40):
        area = rng.uniform(min_area, 1.0)
        ar = rng.uniform(0.8, 1.25)
        cw = int(min(W, W * math.sqrt(area) * ar))
        ch = int(min(H, H * math.sqrt(area) / ar))
        x, y = rng.randint(0, W - cw), rng.randint(0, H - ch)
        if all(x + cw <= zx1 or x >= zx2 or y + ch <= zy1 or y >= zy2 for zx1, zy1, zx2, zy2 in zpx):
            return x, y, cw, ch
    return None


def _synth_worker(args):
    split, start, n, cfg, frames, logos, out_dir, fonts = args
    sc = cfg["synthetic"]
    rng = random.Random(f"{cfg['seed']}:{split}:{start}")
    recs = []
    logo_cache: dict[str, np.ndarray] = {}
    i = start
    attempts = 0
    while i < start + n and attempts < n * 20:
        attempts += 1
        fpath, zones = rng.choice(frames)
        frame = cv2.imread(fpath)
        if frame is None:
            continue
        crop = pick_crop(frame.shape, zones, rng, sc["crop_min_area"])
        if crop is None:
            continue
        x, y, cw, ch = crop
        img = frame[y:y + ch, x:x + cw]
        s = sc["out_long_side"] / max(img.shape[:2])
        img = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        rec = {"file": f"syn_{split}_{i:06d}.jpg", "background": rel_repo(fpath), "crop": [x, y, cw, ch],
               "logos": [], "negatives": []}
        positive = rng.random() < sc["positive_fraction"]
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if (not positive and rng.random() < 0.8) or (positive and rng.random() < sc["negative_overlay_prob"]):
            rec["negatives"].append(draw_hard_negative(pil, rng, fonts))
        canvas = np.array(pil).astype(np.float32)
        boxes = []
        if positive:
            for _ in range(2 if rng.random() < sc["second_logo_prob"] else 1):
                lp = rng.choice(logos)
                if lp not in logo_cache:
                    logo_cache[lp] = np.array(Image.open(lp).convert("RGBA"))
                lg, style = style_logo(logo_cache[lp], rng, sc["styles"])
                b = paste_logo(canvas, lg, rng, sc, style)
                if b and all(b[2] <= o[0] or b[0] >= o[2] or b[3] <= o[1] or b[1] >= o[3] for o in boxes):
                    boxes.append(b)
                    rec["logos"].append({"logo": Path(lp).stem, "style": style, "opacity": b[4], "box": list(map(int, b[:4]))})
            if not boxes:
                continue
        # global photometric + compression augmentation
        if rng.random() < 0.5:
            canvas = canvas * rng.uniform(0.8, 1.2) + rng.uniform(-20, 20)
        if rng.random() < 0.2:
            canvas = canvas + np.random.default_rng(i).normal(0, rng.uniform(2, 6), canvas.shape)
        out = cv2.cvtColor(np.clip(canvas, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        if rng.random() < 0.2:  # resolution degradation
            f = rng.uniform(0.4, 0.8)
            h0, w0 = out.shape[:2]
            out = cv2.resize(cv2.resize(out, (int(w0 * f), int(h0 * f))), (w0, h0))
        q = rng.randint(*sc["jpeg_quality"])
        cv2.imwrite(str(out_dir / "images" / split / rec["file"]), out, [cv2.IMWRITE_JPEG_QUALITY, q])
        h0, w0 = out.shape[:2]
        lines = [f"0 {(b[0] + b[2]) / 2 / w0:.6f} {(b[1] + b[3]) / 2 / h0:.6f} {(b[2] - b[0]) / w0:.6f} {(b[3] - b[1]) / h0:.6f}" for b in boxes]
        (out_dir / "labels" / split / rec["file"].replace(".jpg", ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        rec["jpeg_quality"] = q
        recs.append(rec)
        i += 1
    return recs


def _split_inputs(cfg: dict, split: str, fman: dict, frames_root: Path, logos_root: Path):
    """Background frames and logo files for one split, honouring the optional synthetic.videos /
    synthetic.logo_sources filters (they can only narrow the split-disjoint pools, never mix splits)."""
    sc = cfg["synthetic"]
    vids = set(sc.get("videos") or [])
    frames = [(str(f), v["exclude"]) for name, v in fman.items() if v["role"] == split and (not vids or name in vids)
              for f in sorted((frames_root / name).glob("*.jpg"))]
    logos = [str(p) for p in sorted((logos_root / split).glob("*.png"))]
    srcs = set(sc.get("logo_sources") or [])
    if srcs:
        lman = json.loads((logos_root / "manifest.json").read_text())
        src_of = {m["id"]: m["source"] for m in lman["logos"]}
        logos = [p for p in logos if src_of.get(Path(p).stem) in srcs]
    return frames, logos


def step_synth(cfg: dict) -> None:
    out_root = resolve(cfg["output_root"])
    frames_root, logos_root, _ = roots(cfg)
    ds = out_root / cfg["version"]
    fman = json.loads((frames_root / "manifest.json").read_text())
    fonts = _fonts()
    LOG.info("fonts for hard negatives: %d", len(fonts))
    all_recs = {}
    counts = {k: int(v) for k, v in cfg["synthetic"]["counts"].items() if int(v) > 0}
    total, done = sum(counts.values()), 0
    for split, n in counts.items():
        frames, logos = _split_inputs(cfg, split, fman, frames_root, logos_root)
        if not frames or not logos:
            raise SystemExit(f"split {split}: frames={len(frames)} logos={len(logos)} - cannot synthesize")
        for sub in ("images", "labels"):
            d = ds / sub / split
            if d.exists():
                for f in d.glob("syn_*"):
                    f.unlink()
            d.mkdir(parents=True, exist_ok=True)
        workers = max(1, min(16, (os.cpu_count() or 2) - 2))
        # each chunk is seeded by (seed, split, start), so the output depends on the chunk size: the default keeps
        # the original one-chunk-per-worker layout; synthetic.progress_chunk (Studio) gives frequent progress
        chunk = int(cfg["synthetic"].get("progress_chunk") or math.ceil(n / workers))
        jobs = [(split, k, min(chunk, n - k), cfg, frames, logos, ds, fonts) for k in range(0, n, chunk)]
        t0 = time.time()
        parts: dict[int, list] = {}
        with ProcessPoolExecutor(workers) as ex:
            futs = {ex.submit(_synth_worker, j): j[1] for j in jobs}
            try:
                for fut in as_completed(futs):
                    parts[futs[fut]] = fut.result()
                    done += len(parts[futs[fut]])
                    progress(step="synth", split=split, done=done, total=total)
            except BaseException:
                ex.shutdown(wait=False, cancel_futures=True)
                raise
        recs = [r for k in sorted(parts) for r in parts[k]]
        pos = sum(1 for r in recs if r["logos"])
        LOG.info("synth %s: %d images (%d positive, %d negative) from %d frames, %d logos in %.0fs",
                 split, len(recs), pos, len(recs) - pos, len(frames), len(logos), time.time() - t0)
        all_recs[split] = recs
        with open(ds / f"synthetic_{split}.jsonl", "w") as fh:
            for r in recs:
                fh.write(json.dumps(r) + "\n")


def step_preview(cfg: dict) -> None:
    """A contact sheet of a few samples with the current settings (nothing in the dataset is touched):
    <output_root>/<version>/_preview/{sheet.jpg, preview.json}. preview: {count: 24, split: train}."""
    out_root = resolve(cfg["output_root"])
    frames_root, logos_root, _ = roots(cfg)
    pv = cfg.get("preview") or {}
    split, n = pv.get("split", "train"), int(pv.get("count", 24))
    out = out_root / cfg["version"] / "_preview"
    if out.exists():
        shutil.rmtree(out)
    for sub in ("images", "labels"):
        (out / sub / split).mkdir(parents=True, exist_ok=True)
    fman = json.loads((frames_root / "manifest.json").read_text())
    frames, logos = _split_inputs(cfg, split, fman, frames_root, logos_root)
    if not frames or not logos:
        raise SystemExit(f"split {split}: frames={len(frames)} logos={len(logos)} - cannot preview")
    progress(step="preview", done=0, total=n)
    recs = _synth_worker((split, 0, n, cfg, frames, logos, out, _fonts()))
    progress(step="preview", done=len(recs), total=n)
    cols, tw, th, lab = 6, 320, 200, 18      # fixed cells: image letterboxed into tw x th, label strip below
    tiles = []
    for r in recs:
        img = cv2.imread(str(out / "images" / split / r["file"]))
        s = min(tw / img.shape[1], th / img.shape[0])
        w, h = int(img.shape[1] * s), int(img.shape[0] * s)
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        for lg in r["logos"]:
            x1, y1, x2, y2 = [int(v * s) for v in lg["box"]]
            cv2.rectangle(img, (x1, y1), (x2, y2), (60, 220, 60), 2)
        cell = np.full((th + lab, tw, 3), 40, np.uint8)
        ox, oy = (tw - w) // 2, (th - h) // 2
        cell[oy:oy + h, ox:ox + w] = img
        label = (", ".join(f"{l['style']} {l['opacity']:.2f}" for l in r["logos"]) or "no logo") + \
            (" +neg" if r["negatives"] else "")
        cell[th:] = 0
        cv2.putText(cell, label[:44], (4, th + lab - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(cell)
    rows = []
    for k in range(0, len(tiles), cols):
        row = list(tiles[k:k + cols])
        row += [np.zeros((th + lab, tw, 3), np.uint8)] * (cols - len(row))
        rows.append(cv2.hconcat([cv2.copyMakeBorder(t, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                                 for t in row]))
    cv2.imwrite(str(out / "sheet.jpg"), cv2.vconcat(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    pos = sum(1 for r in recs if r["logos"])
    (out / "preview.json").write_text(json.dumps({"split": split, "samples": recs, "positive": pos,
                                                   "frames_available": len(frames), "logos_available": len(logos)},
                                                  indent=1))
    LOG.info("preview: %d samples (%d with logos) -> %s", len(recs), pos, out / "sheet.jpg")


# ----------------------------------------------------------------------------- step: real
def step_real(cfg: dict) -> None:
    out_root = resolve(cfg["output_root"])
    ds = out_root / cfg["version"]
    ra = cfg["real_annotated"]
    root = resolve(ra["root"])
    stats = {}
    for d in ds.glob("*/*/real_*"):
        d.unlink()
    for d in ds.glob("*/*/rf_*"):
        d.unlink()
    for group, split in ra["groups"].items():
        imgs = sorted((root / "images" / group).glob("*"))
        reps = ra.get("train_repeat", 1) if split == "train" else 1
        nbox = 0
        for img in imgs:
            lab = root / "labels" / group / (img.stem + ".txt")
            lines = [l.split() for l in lab.read_text().splitlines() if l.strip()] if lab.exists() else []
            assert all(l[0] == "0" and len(l) == 5 for l in lines), f"unexpected label format in {lab}"
            nbox += len(lines)
            for r in range(reps):
                stem = f"real_{group}_{img.stem}" + (f"_r{r}" if reps > 1 else "")
                for sub in ("images", "labels"):
                    (ds / sub / split).mkdir(parents=True, exist_ok=True)
                dst = ds / "images" / split / (stem + img.suffix)
                if not dst.exists():
                    os.link(img, dst) if img.stat().st_dev == dst.parent.stat().st_dev else shutil.copy2(img, dst)
                (ds / "labels" / split / (stem + ".txt")).write_text("".join(" ".join(l) + "\n" for l in lines))
        stats[group] = {"split": split, "images": len(imgs), "boxes": nbox, "repeat": reps}
    # Roboflow exports converted by scripts/dataset/download_roboflow.py (optional)
    _, logos_root, rf_root = roots(cfg)
    if rf_root.exists():
        # Identity leakage guard: drop Roboflow images whose ORIGINAL class names match a brand that is
        # held out (val/test) in the synthetic logo split, so "unseen-logo" test identities stay unseen.
        lman = json.loads((logos_root / "manifest.json").read_text())
        held_tokens = {m["identity_group"].split()[0] for m in lman["logos"] if m["split"] != "train"}
        held_tokens |= {s.split()[0].lower() for s in cfg["heldout_brand_substrings"]}
        for proj in sorted(p for p in rf_root.iterdir() if p.is_dir()):
            conv = json.loads((proj / "CONVERSION.json").read_text())
            names = conv.get("original_names") or []
            names = list(names.values()) if isinstance(names, dict) else list(names)
            raw = resolve(cfg["asset_root"]) / conv["from"] if cfg.get("asset_root") else REPO / conv["from"]
            blocked_ids = {i for i, n in enumerate(names) if brand_key(str(n)).split()[:1] and brand_key(str(n)).split()[0] in held_tokens}
            dropped = 0
            for split_src, split in (("train", "train"), ("val", "val"), ("test", "test_roboflow")):
                n = 0
                raw_split = raw / {"val": "valid"}.get(split_src, split_src)
                for img in sorted((proj / "images" / split_src).glob("*")):
                    rlab = raw_split / "labels" / (img.stem + ".txt")
                    if blocked_ids and rlab.exists():
                        ids = {int(l.split()[0]) for l in rlab.read_text().splitlines() if l.strip()}
                        if ids & blocked_ids:
                            dropped += 1
                            continue
                    stem = f"rf_{proj.name}_{img.stem}"
                    for sub in ("images", "labels"):
                        (ds / sub / split).mkdir(parents=True, exist_ok=True)
                    shutil.copy2(img, ds / "images" / split / (stem + img.suffix))
                    lab = proj / "labels" / split_src / (img.stem + ".txt")
                    shutil.copy2(lab, ds / "labels" / split / (stem + ".txt")) if lab.exists() else \
                        (ds / "labels" / split / (stem + ".txt")).write_text("")
                    n += 1
                stats[f"roboflow:{proj.name}:{split_src}"] = {"split": split, "images": n}
            stats[f"roboflow:{proj.name}:identity_guard"] = {
                "blocked_classes": sorted(names[i] for i in blocked_ids), "images_dropped": dropped}
    (ds / "real_sources.json").write_text(json.dumps(stats, indent=1))
    LOG.info("real/roboflow: %s", stats)


# ----------------------------------------------------------------------------- step: yaml + manifest
def step_yaml(cfg: dict) -> None:
    out_root = resolve(cfg["output_root"])
    ds = out_root / cfg["version"]
    names = {0: cfg["class_name"]}
    base = {"path": str(ds), "names": names}
    (ds / "data.yaml").write_text(yaml.safe_dump({**base, "train": "images/train", "val": "images/val",
                                                  "test": "images/test"}, sort_keys=False))
    extra = {"data_test_unseen.yaml": "images/test", "data_test_real.yaml": "images/test_real"}
    if (ds / "images" / "test_roboflow").exists():
        extra["data_test_roboflow.yaml"] = "images/test_roboflow"
    for fname, sub in extra.items():
        if not (ds / sub).exists():
            continue
        (ds / fname).write_text(yaml.safe_dump({**base, "train": "images/train", "val": sub}, sort_keys=False))
    summary = {}
    for split_dir in sorted((ds / "images").iterdir()):
        labs = list((ds / "labels" / split_dir.name).glob("*.txt"))
        nb = [len([l for l in p.read_text().splitlines() if l.strip()]) for p in labs]
        summary[split_dir.name] = {"images": len(list(split_dir.glob("*"))), "labels": len(labs),
                                   "positive_images": sum(1 for x in nb if x), "boxes": sum(nb)}
    # leakage checks: background videos and logo identities are split-disjoint by construction; verify
    frames_root, logos_root, _ = roots(cfg)
    fman = json.loads((frames_root / "manifest.json").read_text())
    lman = json.loads((logos_root / "manifest.json").read_text())
    logo_split = {m["id"]: m["split"] for m in lman["logos"]}
    leaks = []
    for split in cfg["synthetic"]["counts"]:
        f = ds / f"synthetic_{split}.jsonl"
        if not f.exists():
            continue
        for line in f.open():
            r = json.loads(line)
            vid = Path(r["background"]).parent.name
            if fman[vid]["role"] != split:
                leaks.append(("background", split, r["file"]))
            leaks += [("logo", split, r["file"]) for l in r["logos"] if logo_split[l["logo"]] != split]
    manifest = {"version": cfg["version"], "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "class_names": names,
                "config": cfg, "splits": summary, "leakage_violations": len(leaks),
                "logo_sources": lman["sources"], "logos_per_split": lman["logos_per_split"],
                "identity_groups_per_split": lman["identity_groups_per_split"],
                "background_videos": fman, "real_sources": json.loads((ds / "real_sources.json").read_text())
                if (ds / "real_sources.json").exists() else {}}
    (ds / "dataset_manifest.json").write_text(json.dumps(manifest, indent=1))
    LOG.info("dataset summary: %s; leakage violations: %d", json.dumps(summary), len(leaks))
    if leaks:
        raise SystemExit(f"leakage detected: {leaks[:5]}")


STEPS = {"logos": step_logos, "frames": step_frames, "synth": step_synth, "real": step_real, "yaml": step_yaml}
EXTRA_STEPS = {"preview": step_preview}   # not part of "all"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/mvp_dataset.yaml")
    ap.add_argument("steps", nargs="+", choices=[*STEPS, *EXTRA_STEPS, "all"])
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = yaml.safe_load(resolve(a.config).read_text())
    try:
        for s in (list(STEPS) if "all" in a.steps else a.steps):
            t0 = time.time()
            progress(step=s, state="start")
            {**STEPS, **EXTRA_STEPS}[s](cfg)
            LOG.info("step %s done in %.1fs", s, time.time() - t0)
            progress(step=s, state="done")
    except KeyboardInterrupt:
        print("CANCELLED: dataset build stopped on request; the output folder is incomplete.", flush=True)
        sys.exit(130)


if __name__ == "__main__":
    main()
