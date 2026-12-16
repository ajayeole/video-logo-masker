"""Compare the expected contour of a stationary overlay with the current frame."""

from dataclasses import dataclass
from enum import StrEnum

import cv2
import numpy as np
from numpy.typing import NDArray

from video_logo_masker.tracking.optical_flow import Gray


class Visibility(StrEnum):
    PRESENT = "present"
    FAINT = "faint"
    CONTRADICTED = "contradicted"
    UNCERTAIN = "uncertain"


@dataclass(frozen=True, slots=True)
class LogoEdges:
    dx: NDArray[np.float32]
    dy: NDArray[np.float32]
    edges: NDArray[np.bool_]

    @classmethod
    def from_template(cls, image: Gray, mask: Gray | None) -> "LogoEdges | None":
        blurred = cv2.GaussianBlur(image, (3, 3), 0)
        dx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0)
        dy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1)
        magnitude = np.hypot(dx, dy)
        selected = magnitude >= max(18.0, float(np.percentile(magnitude, 75)))
        if mask is not None:
            selected &= cv2.erode(mask, np.ones((3, 3), np.uint8)) != 0
        if np.count_nonzero(selected) < 16:
            return None
        lengths = magnitude[selected]
        return cls((dx[selected] / lengths).astype(np.float32), (dy[selected] / lengths).astype(np.float32), selected)

    def _strengths(self, image: Gray) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
        height, width = self.edges.shape
        scaled = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        blurred = cv2.GaussianBlur(scaled, (3, 3), 0)
        dx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0)[self.edges]
        dy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1)[self.edges]
        magnitude = np.hypot(dx, dy)
        return magnitude, dx * self.dx + dy * self.dy >= 0.7 * magnitude

    def score(self, image: Gray) -> float:
        """Return the fraction of strong edges with matching direction."""
        magnitude, aligned = self._strengths(image)
        return float(((magnitude >= 18) & aligned).mean())

    def visibility(self, image: Gray) -> Visibility:
        """Separate faint matching structure from strong contradictory structure."""
        magnitude, aligned = self._strengths(image)
        strong = magnitude >= 18
        if (strong & aligned).mean() >= 0.55:
            return Visibility.PRESENT
        weak_support = ((magnitude >= 4) & aligned).mean()
        if weak_support >= 0.52:
            return Visibility.FAINT
        if strong.mean() >= 0.50 and weak_support <= 0.28:
            return Visibility.CONTRADICTED
        return Visibility.UNCERTAIN
