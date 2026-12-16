"""Estimate translation and scale using forward-backward pyramidal Lucas–Kanade."""

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from video_logo_masker.core.models import BoundingBox, VideoFrame

Gray = NDArray[np.uint8]


@dataclass(frozen=True, slots=True)
class Motion:
    """A validated local motion measurement for the Kalman filter."""

    dx: float
    dy: float
    scale: float
    confidence: float


def grayscale(frame: VideoFrame) -> Gray:
    """Convert a packed RGB frame to grayscale for motion estimation."""
    rgb = np.frombuffer(frame.pixels, dtype=np.uint8).reshape(frame.height, frame.width, 3)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def scene_signature(gray: Gray) -> Gray:
    """Return a compact scene signature for frame-to-frame cut detection."""
    return cv2.resize(gray, (48, 32), interpolation=cv2.INTER_AREA)


def estimate_motion(previous: Gray, current: Gray, box: BoundingBox) -> Motion | None:
    """Measure a coherent motion supported by corners within the prior logo box."""
    roi = previous[box.y1:box.y2, box.x1:box.x2]
    if min(roi.shape) < 3:
        return None
    # Select features in the real frame with two pixels of context around the box.
    x, y = max(0, box.x1 - 2), max(0, box.y1 - 2)
    crop = previous[y:box.y2 + 2, x:box.x2 + 2]
    points = cv2.goodFeaturesToTrack(crop, maxCorners=32, qualityLevel=0.02, minDistance=3)
    if points is None or len(points) < 2:
        return None
    points += np.array([x, y], dtype=np.float32)
    options = {"winSize": (15, 15), "maxLevel": 2}
    forward, ok_forward, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None, **options)
    if forward is None or ok_forward is None:
        return None
    usable = (ok_forward.ravel() == 1) & np.isfinite(forward[:, 0]).all(axis=1)
    if usable.sum() < 2:
        return None
    forward = forward[usable]
    back, ok_back, _ = cv2.calcOpticalFlowPyrLK(current, previous, forward, None, **options)
    if back is None or ok_back is None:
        return None
    start, end = points[usable, 0], forward[:, 0]
    status = ok_back.ravel() == 1
    status &= np.linalg.norm(back[:, 0] - start, axis=1) <= 1.25
    if status.sum() < 2:
        return None
    start, end = start[status], end[status]
    shifts = end - start
    center_shift = np.median(shifts, axis=0)
    coherent = np.linalg.norm(shifts - center_shift, axis=1) <= 2.5
    confidence = float(coherent.sum()) / len(points)
    if coherent.sum() < 2:
        return None
    start, end = start[coherent], end[coherent]
    start_span = float(np.linalg.norm(np.ptp(start, axis=0)))
    end_span = float(np.linalg.norm(np.ptp(end, axis=0)))
    scale = float(np.clip(end_span / max(1.0, start_span), 0.8, 1.25)) if len(start) >= 3 else 1.0
    dx, dy = np.median(end - start, axis=0)
    return Motion(float(dx), float(dy), scale, confidence)
