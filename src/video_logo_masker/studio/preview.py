"""Single-frame previews (before / after / detected regions) extracted with FFmpeg and annotated with OpenCV."""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np


def grab(video: Path, t: float, max_w: int = 960) -> np.ndarray:
    import cv2
    out = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(0.0, t):.3f}", "-i", str(video), "-frames:v", "1",
                          "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True, timeout=60)
    if out.returncode or not out.stdout:
        raise RuntimeError(f"ffmpeg could not read a frame at {t:.2f}s: {out.stderr.decode(errors='replace')[-300:]}")
    img = cv2.imdecode(np.frombuffer(out.stdout, np.uint8), cv2.IMREAD_COLOR)
    return img


def annotate(img: np.ndarray, sites: list[dict], scale_from: tuple[int, int] | None) -> np.ndarray:
    import cv2
    h, w = img.shape[:2]
    sx = w / scale_from[0] if scale_from else 1.0
    sy = h / scale_from[1] if scale_from else 1.0
    img = img.copy()
    for s in sites:
        x1, y1, x2, y2 = s["box"]
        p1, p2 = (int(x1 * sx), int(y1 * sy)), (int(x2 * sx), int(y2 * sy))
        tgt = s.get("is_target")
        color = (60, 200, 60) if tgt else (0, 160, 255)
        cv2.rectangle(img, p1, p2, color, 3 if tgt else 1)
        label = ("TARGET " if tgt else "") + f"site {s.get('site_id')} hits {s.get('hits')}"
        cv2.putText(img, label, (p1[0], max(14, p1[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return img


def jpeg(img: np.ndarray, max_w: int = 1280) -> bytes:
    import cv2
    h, w = img.shape[:2]
    if w > max_w:
        img = cv2.resize(img, (max_w, int(h * max_w / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return buf.tobytes()


def default_time(report: dict) -> float:
    fps = (report.get("source") or {}).get("fps_float") or 25.0
    segs = report.get("segments") or []
    if segs:
        a, b = segs[0]
        return (a + b) / 2 / fps
    return ((report.get("source") or {}).get("duration") or 0) / 2
