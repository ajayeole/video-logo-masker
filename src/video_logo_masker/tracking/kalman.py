"""Constant-velocity Kalman filtering of box center and dimensions."""

import cv2
import numpy as np
from numpy.typing import NDArray

from video_logo_masker.core.models import BoundingBox

State = NDArray[np.float32]


def measurement(box: BoundingBox) -> State:
    """Convert a pixel box into a center and size measurement."""
    return np.array([
        (box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2,
        box.x2 - box.x1, box.y2 - box.y1,
    ], dtype=np.float32)


class BoxFilter:
    """Estimate center, dimensions, and their change per second."""

    def __init__(self, box: BoundingBox) -> None:
        self._filter = cv2.KalmanFilter(8, 4)
        self._filter.measurementMatrix = np.eye(4, 8, dtype=np.float32)
        self._filter.measurementNoiseCov = np.eye(4, dtype=np.float32) * 0.15
        self._filter.processNoiseCov = np.diag([1.0] * 4 + [10.0] * 4).astype(np.float32)
        self._filter.errorCovPost = np.diag([1.0] * 4 + [100.0] * 4).astype(np.float32)
        self._filter.statePost = np.concatenate((measurement(box), np.zeros(4, np.float32)))[:, None]

    def predict(self, elapsed: float) -> State:
        """Predict box center and size using elapsed presentation time."""
        transition = np.eye(8, dtype=np.float32)
        transition[:4, 4:] = np.eye(4, dtype=np.float32) * elapsed
        self._filter.transitionMatrix = transition
        return self._filter.predict()[:4, 0].copy()

    def correct(self, observed: State) -> State:
        """Correct a prediction with a supported image measurement."""
        return self._filter.correct(observed[:, None])[:4, 0].copy()
