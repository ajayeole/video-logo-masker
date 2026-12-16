"""Per-video processing diagnostics (written next to the report as <output>.diagnostics.json).

Compact enough for long videos: per-bin timeline arrays (<= max_bins bins), sampled raw detections, the main tracks'
observations on the sampling grid, the final mask as runs of identical boxes, and per-site presence-verification
scores. Everything is derived from data the pipeline already computes; nothing changes the masking result."""
from __future__ import annotations

import math

import numpy as np

SRC_CODE = {"det": 3, "tpl": 2, "verify": 1}


def _even(items: list, cap: int) -> list:
    if len(items) <= cap:
        return items
    idx = np.linspace(0, len(items) - 1, cap).astype(int)
    return [items[i] for i in idx]


def build(tracks, sites, target, boxes, det_log, n_frames: int, fps: float, stride: int, max_bins: int = 1500,
          max_det_frames: int = 6000, max_tracks: int = 25) -> dict:
    n = max(1, n_frames)
    bin_frames = max(1, math.ceil(n / max_bins))
    nb = math.ceil(n / bin_frames)
    det_n = np.zeros(nb, int)
    det_max = np.zeros(nb)
    for f, dets in det_log:
        b = min(nb - 1, f // bin_frames)
        det_n[b] += len(dets)
        if dets:
            det_max[b] = max(det_max[b], max(d[4] for d in dets))
    tgt = np.zeros(nb, int)
    if target is not None:
        for f, o in target.obs.items():
            if f < n:
                b = f // bin_frames
                tgt[b] = max(tgt[b], SRC_CODE.get(o.source, 1))
    mask = np.zeros(nb)
    for f, bx in enumerate(boxes or []):
        if bx is not None:
            mask[min(nb - 1, f // bin_frames)] += 1
    mask = mask / bin_frames
    site_scores = {}
    for s in sites[:8]:
        if s.scores is not None:
            sc = np.asarray(s.scores, dtype=float)
            pad = (-len(sc)) % bin_frames
            sc = np.pad(sc, (0, pad), constant_values=np.nan).reshape(-1, bin_frames)
            site_scores[str(s.site_id)] = [None if np.isnan(v) else round(float(v), 3) for v in np.nanmax(sc, axis=1)]
    dets = _even([[int(f), [[int(d[0]), int(d[1]), int(d[2]), int(d[3]), round(float(d[4]), 3)]
                            for d in sorted(ds, key=lambda d: -d[4])[:8]]] for f, ds in det_log], max_det_frames)
    site_of = {tid: s.site_id for s in sites for tid in s.track_ids}
    target_ids = set(target.track_ids) if target is not None else set()
    top = sorted(tracks, key=lambda t: -len(t.det_frames))[:max_tracks]
    tr = []
    for t in top:
        obs = [[int(f), *[int(v) for v in o.box], round(float(o.conf), 3), SRC_CODE.get(o.source, 1)]
               for f, o in sorted(t.obs.items()) if f % stride == 0 or o.source == "det"]
        tr.append({"track_id": t.track_id, "site_id": site_of.get(t.track_id), "hits": len(t.det_frames),
                   "first_frame": min(t.obs) if t.obs else None, "last_frame": max(t.obs) if t.obs else None,
                   "is_target": t.track_id in target_ids, "obs": _even(obs, 3000)})
    runs = []
    for i, b in enumerate(boxes or []):
        if b is None:
            continue
        b = [int(v) for v in b]
        if runs and runs[-1][1] == i - 1 and runs[-1][2:] == b:
            runs[-1][1] = i
        else:
            runs.append([i, i, *b])
    return {"version": 1, "n_frames": n_frames, "fps": fps, "stride": stride, "bin_frames": bin_frames,
            "timeline": {"detections": det_n.tolist(), "max_conf": [round(float(v), 3) for v in det_max],
                         "target_source": tgt.tolist(), "mask_fraction": [round(float(v), 3) for v in mask],
                         "site_scores": site_scores, "source_codes": {"det": 3, "template": 2, "verify": 1, "none": 0}},
            "detections": dets, "detections_sampled": len(dets) < len(det_log), "tracks": tr,
            "mask_runs": _even(runs, 5000)}
