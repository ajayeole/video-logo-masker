"""OpenCV presence verification for static logo sites (one extra decode pass, crops only).

The detector misses faint/semi-transparent watermarks on many frames. A static overlay keeps its edges while
the background changes, so for each candidate site we build a gradient-magnitude template from the frames where
the detector fired (median => background edges average out), then score every frame by normalised
cross-correlation (small shifts allowed). Frames scoring >= max(verify_min_score, verify_rel_score * median
score on detector frames) count as "logo present"; a majority filter removes flicker.
"""
from __future__ import annotations

import math

import numpy as np

from . import media
from .temporal import Site, TemporalConfig


def _grad(patch_bgr: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    import cv2

    g = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)
    if (g.shape[1], g.shape[0]) != size:
        g = cv2.resize(g, size, interpolation=cv2.INTER_AREA)
    g = g.astype(np.float32)
    mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    return np.clip(mag * 0.25, 0, 255).astype(np.uint8)


def _balanced(pos: np.ndarray, binsize: int, cap: int = 200) -> np.ndarray:
    """One frame per time bin, so a long still scene cannot dominate the median template."""
    bins = pos // binsize
    _, first = np.unique(bins, return_index=True)
    ends = np.append(first[1:], len(pos))
    use = pos[(first + ends - 1) // 2]
    return use if len(use) <= cap else use[np.linspace(0, len(use) - 1, cap).astype(int)]


def verify_sites(info: media.VideoInfo, sites: list[Site], n_frames: int, cfg: TemporalConfig,
                 hooks=None, hwaccel: str = "none") -> dict:
    """Fills site.presence (bool per frame) and site.coverage; returns diagnostics."""
    import cv2

    W, H = info.width, info.height
    regions = []
    for s in sites:
        x1, y1, x2, y2 = s.box
        slack = max(6.0, cfg.verify_slack_frac * max(x2 - x1, y2 - y1))
        rx1, ry1 = int(max(0, math.floor(x1 - slack))), int(max(0, math.floor(y1 - slack)))
        rx2, ry2 = int(min(W, math.ceil(x2 + slack))), int(min(H, math.ceil(y2 + slack)))
        rw, rh = rx2 - rx1, ry2 - ry1
        if rw < 8 or rh < 8:
            regions.append(None)
            continue
        sc = min(1.0, math.sqrt(cfg.verify_max_px / float(rw * rh)))
        size = (max(8, int(round(rw * sc))), max(8, int(round(rh * sc))))
        inner = (int((x1 - rx1) * sc), int((y1 - ry1) * sc), int(math.ceil((x2 - rx1) * sc)), int(math.ceil((y2 - ry1) * sc)))
        regions.append({"rect": (rx1, ry1, rx2, ry2), "size": size, "inner": inner})
    per_frame = sum(r["size"][0] * r["size"][1] for r in regions if r)
    if not per_frame:
        return {"sites": []}
    stride = max(1, math.ceil(n_frames * per_frame / (cfg.verify_memory_mb * 2**20)))
    crops: list[list[np.ndarray]] = [[] for _ in regions]
    idx: list[int] = []
    # decode only the union of the regions (ffmpeg crops before colour conversion => small pipe)
    live = [r for r in regions if r]
    ux1, uy1 = min(r["rect"][0] for r in live), min(r["rect"][1] for r in live)
    ux2, uy2 = max(r["rect"][2] for r in live), max(r["rect"][3] for r in live)
    ux1, uy1 = ux1 - ux1 % 2, uy1 - uy1 % 2
    ux2, uy2 = min(W, ux2 + ux2 % 2), min(H, uy2 + uy2 % 2)
    crop = None if (ux2 - ux1) * (uy2 - uy1) > 0.8 * W * H else (ux1, uy1, ux2, uy2)
    ox, oy = (ux1, uy1) if crop else (0, 0)
    for i, frame in enumerate(media.FrameReader(info, hwaccel=hwaccel, crop=crop)):
        if hooks:
            hooks.tick("verify", i, n_frames)
        if i % stride:
            continue
        idx.append(i)
        for k, r in enumerate(regions):
            if r:
                x1, y1, x2, y2 = r["rect"]
                crops[k].append(_grad(frame[y1 - oy:y2 - oy, x1 - ox:x2 - ox], r["size"]))
    idx_arr = np.array(idx)
    diag = {"stride": stride, "sites": []}
    win = max(1, int(round(cfg.verify_window_s * float(info.fps) / stride)) | 1)
    binsize = max(1, int(round(cfg.verify_template_bin_s * float(info.fps) / stride)))
    for s, r, cr in zip(sites, regions, crops):
        if not r or not cr:
            continue
        stack = np.stack(cr).astype(np.float32)
        pos = np.unique(np.clip(np.searchsorted(idx_arr, s.det_frames), 0, len(idx_arr) - 1))
        det_pos = pos
        ix1, iy1, ix2, iy2 = r["inner"]
        rounds = []
        scores = thr = pos_med = None
        for it in range(1 + max(0, cfg.verify_refine_iters)):
            use = _balanced(pos, binsize)
            tpl = np.percentile(stack[use][:, iy1:iy2, ix1:ix2], cfg.verify_template_percentile, axis=0).astype(np.float32)
            if tpl.size == 0 or float(tpl.std()) < 1.0:
                break
            scores = np.nan_to_num(np.array([cv2.minMaxLoc(cv2.matchTemplate(c, tpl, cv2.TM_CCOEFF_NORMED))[1]
                                             for c in stack], dtype=np.float64), nan=0.0)
            pos_med = float(np.median(scores[det_pos]))
            thr = min(max(cfg.verify_min_score, cfg.verify_rel_score * pos_med), cfg.verify_max_threshold)
            new_pos = np.flatnonzero(scores >= thr)
            rounds.append({"template_frames": int(len(use)), "threshold": round(thr, 3), "present": int(len(new_pos))})
            # self-training: rebuild the template from all confidently present frames (diverse backgrounds
            # average out, so the template keeps only the overlay's own edges)
            if len(new_pos) <= len(pos) * 1.05:
                break
            pos = new_pos
        if scores is None:
            diag["sites"].append({"site_id": s.site_id, "skipped": "flat template"})
            continue
        present = (scores >= thr).astype(np.float32)
        if win > 1 and len(present) >= win:
            k = win // 2
            padded = np.pad(present, k, mode="edge")
            present = np.convolve(padded, np.ones(win) / win, mode="valid")
        present = present >= 0.5
        nearest = np.clip(np.round(np.arange(n_frames) / stride).astype(int), 0, len(present) - 1)
        s.scores = scores[nearest]
        s.presence = present[nearest]
        s.template_quality = pos_med
        s.coverage = float(s.presence.mean())
        diag["sites"].append({"site_id": s.site_id, "rounds": rounds,
                              "threshold": round(thr, 3), "det_frame_median": round(pos_med, 3),
                              "all_frame_median": round(float(np.median(scores)), 3), "coverage": round(s.coverage, 4)})
    return diag
