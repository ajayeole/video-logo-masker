"""Processing diagnostics for one export: why the target was chosen, stage timings, timeline, overlay frames."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SRC_NAMES = {3: "detector", 2: "template", 1: "verify", 0: "none"}


def load_sidecar(report: dict) -> dict | None:
    p = report.get("diagnostics_file")
    if not p:
        out = report.get("output") or ""
        p = (out + ".diagnostics.json") if out else None
    if p and Path(p).exists():
        return json.loads(Path(p).read_text())
    return None


def explain(report: dict) -> dict:
    """Per-site gate checks and a plain-language reason for the selection, from the report alone."""
    t = ((report.get("config") or {}).get("temporal")) or {}
    sites = report.get("sites") or []
    rows = []
    for s in sites:
        checks = [
            {"name": "detector hits", "value": s.get("hits"), "need": t.get("min_hits"), "op": ">="},
            {"name": "span (s)", "value": s.get("span_s"), "need": t.get("min_duration_s"), "op": ">="},
            {"name": "evidence (sum conf)", "value": s.get("evidence"), "need": t.get("min_target_score"), "op": ">="},
        ]
        for c in checks:
            c["ok"] = None if c["value"] is None or c["need"] is None else c["value"] >= c["need"]
        rows.append({**s, "checks": checks})
    tgt = next((s for s in rows if s.get("is_target")), None)
    w = t.get("verify_coverage_weight")
    if tgt:
        others = [s for s in rows if s.get("verified") and not s.get("is_target")]
        why = (f"Site {tgt['site_id']} passed all gates and has the highest final score {tgt.get('final_score')} "
               f"= evidence {tgt.get('evidence')} × prior {tgt.get('prior')} (static/edge/centre) × "
               f"(1 + {w} × coverage {tgt.get('coverage') if tgt.get('coverage') is not None else 'n/a'}).")
        if others:
            best = max(others, key=lambda s: s.get("final_score") or 0)
            why += f" Runner-up: site {best['site_id']} with {best.get('final_score')}."
        else:
            why += " No other site passed the gates."
    elif rows:
        best = rows[0]
        failed = [c["name"] for c in best["checks"] if c["ok"] is False]
        why = (f"No site passed verification; the strongest candidate (site {best['site_id']}) failed: "
               f"{', '.join(failed) or 'verification'}.")
    else:
        why = "The detector produced no tracked candidates."
    return {"sites": rows, "why": why, "thresholds": {k: t.get(k) for k in (
        "min_hits", "min_duration_s", "min_target_score", "verify_coverage_weight", "static_bonus", "edge_bonus",
        "center_penalty", "verify_presence")}}


def timings(report: dict) -> list[dict]:
    tm = report.get("timing") or {}
    total = tm.get("total_s") or 0
    parts = [("decode + track", tm.get("decode_track_s")), ("detector", tm.get("detect_s")),
             ("presence verify", tm.get("verify_s")), ("render + encode", tm.get("render_s"))]
    if tm.get("decode_track_s") is None and tm.get("analyze_s") is not None:
        parts = [("analyze", tm.get("analyze_s")), ("render + encode", tm.get("render_s"))]
    known = sum(v or 0 for _, v in parts)
    out = [{"stage": k, "seconds": v} for k, v in parts if v is not None]
    if total and total - known > 0.05:
        out.append({"stage": "probe/validate/other", "seconds": round(total - known, 2)})
    return out


def at_frame(sc: dict, f: int) -> dict:
    """Detections, tracks and mask box at (or nearest sampled to) frame f."""
    stride = sc.get("stride") or 1
    det_frames = [d[0] for d in sc.get("detections") or []]
    dets, df = [], None
    if det_frames:
        k = int(np.clip(np.searchsorted(det_frames, f), 0, len(det_frames) - 1))
        if k > 0 and abs(det_frames[k - 1] - f) <= abs(det_frames[k] - f):
            k -= 1
        if abs(det_frames[k] - f) <= max(stride, 1) * 2:
            df, dets = det_frames[k], sc["detections"][k][1]
    tracks = []
    for t in sc.get("tracks") or []:
        obs = t["obs"]
        fr = [o[0] for o in obs]
        if not fr or f < t["first_frame"] or f > t["last_frame"]:
            continue
        k = int(np.clip(np.searchsorted(fr, f), 0, len(fr) - 1))
        if k > 0 and abs(fr[k - 1] - f) <= abs(fr[k] - f):
            k -= 1
        if abs(fr[k] - f) <= max(stride, 1) * 2:
            o = obs[k]
            tracks.append({"track_id": t["track_id"], "site_id": t["site_id"], "is_target": t["is_target"],
                           "box": o[1:5], "conf": o[5], "source": SRC_NAMES.get(o[6], "?")})
    mask = None
    for r in sc.get("mask_runs") or []:
        if r[0] <= f <= r[1]:
            mask = r[2:6]
            break
    return {"frame": f, "det_frame": df, "detections": dets, "tracks": tracks, "mask": mask}


def overlay(img, st: dict, sites: list[dict], scale_from):
    import cv2
    h, w = img.shape[:2]
    sx = w / scale_from[0] if scale_from and scale_from[0] else 1.0
    sy = h / scale_from[1] if scale_from and scale_from[1] else 1.0
    img = img.copy()

    def box(b, color, th=1, label=None, dashed=False):
        p1, p2 = (int(b[0] * sx), int(b[1] * sy)), (int(b[2] * sx), int(b[3] * sy))
        if dashed:
            for x in range(p1[0], p2[0], 8):
                cv2.line(img, (x, p1[1]), (min(x + 4, p2[0]), p1[1]), color, th)
                cv2.line(img, (x, p2[1]), (min(x + 4, p2[0]), p2[1]), color, th)
            for y in range(p1[1], p2[1], 8):
                cv2.line(img, (p1[0], y), (p1[0], min(y + 4, p2[1])), color, th)
                cv2.line(img, (p2[0], y), (p2[0], min(y + 4, p2[1])), color, th)
        else:
            cv2.rectangle(img, p1, p2, color, th)
        if label:
            cv2.putText(img, label, (p1[0], max(12, p1[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    for s in sites:
        box(s["box"], (150, 150, 150), 1, f"site {s['site_id']}", dashed=True)
    for d in st["detections"]:
        box(d[:4], (0, 165, 255), 1, f"det {d[4]:.2f}")
    for t in st["tracks"]:
        box(t["box"], (60, 200, 60) if t["is_target"] else (255, 140, 0), 2,
            f"T{t['track_id']} {t['source']}" + (" target" if t["is_target"] else ""))
    if st["mask"]:
        box(st["mask"], (60, 60, 255), 2, "MASK")
    cv2.rectangle(img, (0, 0), (w, 22), (0, 0, 0), -1)
    cv2.putText(img, f"frame {st['frame']}  dets@{st['det_frame']}: {len(st['detections'])}  tracks: "
                     f"{len(st['tracks'])}  mask: {'on' if st['mask'] else 'off'}", (6, 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img
