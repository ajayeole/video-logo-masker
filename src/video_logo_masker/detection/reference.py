"""Find one explicitly supplied logo by multiscale template matching."""

from dataclasses import dataclass
from functools import cached_property, lru_cache
from math import ceil, floor
from pathlib import Path
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from video_logo_masker.core.exceptions import ModelError
from video_logo_masker.core.models import BoundingBox
from video_logo_masker.detection.visibility import LogoEdges
from video_logo_masker.tracking.geometry import iou
from video_logo_masker.tracking.optical_flow import Gray


@dataclass(frozen=True, slots=True)
class ReferenceMatch:
    bbox: BoundingBox
    confidence: float
    unclipped: BoundingBox | None = None
    feature_based: bool = False


class ReferenceMatcher:
    """Search compact grayscale images globally and verify positions at source resolution."""

    def __init__(
        self, reference: Path | Gray, *, minimum_scale: float, maximum_scale: float, scale_steps: int,
        ambiguity_margin: float, features: bool = True,
    ) -> None:
        try:
            raw = cv2.imread(str(reference), cv2.IMREAD_UNCHANGED) if isinstance(reference, Path) else reference
        except cv2.error as exc:
            raise ModelError(f"Cannot read reference image {reference}: {exc}") from exc
        if raw is None or raw.dtype != np.uint8 or min(raw.shape[:2]) < 8:
            raise ModelError("Use an 8-bit reference image with both dimensions at least 8 pixels")
        image = cast(Gray, raw)
        self._alpha: Gray | None = None
        if image.ndim == 3 and image.shape[2] == 4:
            alpha = image[:, :, 3]
            visible = cv2.findNonZero((alpha >= 32).astype(np.uint8))
            if visible is None:
                raise ModelError("Reference image has no sufficiently opaque pixels")
            x, y, w, h = cv2.boundingRect(visible)
            image = image[y:y + h, x:x + w]
            alpha = alpha[y:y + h, x:x + w]
            if np.any(alpha < 32):
                self._alpha = alpha
        self._gray = image if image.ndim == 2 else cast(Gray, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        visible_gray = self._gray if self._alpha is None else self._gray[self._alpha >= 32]
        if min(self._gray.shape) < 8 or visible_gray.size < 16 or visible_gray.std() < 4:
            raise ModelError("Reference image needs visible grayscale detail across at least 8 × 8 pixels")
        self._scales = tuple(float(scale) for scale in np.geomspace(minimum_scale, maximum_scale, scale_steps))
        self._margin = ambiguity_margin
        self._template = lru_cache(maxsize=32)(self._resize_template)
        self.visibility_edges = lru_cache(maxsize=16)(self._visibility_edges)
        self._use_features = features

    def _resize_template(self, width: int, height: int) -> tuple[Gray, Gray | None]:
        interpolation = cv2.INTER_AREA if width < self._gray.shape[1] else cv2.INTER_LINEAR
        gray = cast(Gray, cv2.resize(self._gray, (width, height), interpolation=interpolation))
        if self._alpha is None:
            return gray, None
        alpha = cv2.resize(self._alpha, (width, height), interpolation=interpolation)
        return gray, (alpha >= 32).astype(np.uint8)

    def _sizes(self, ratio: float) -> set[tuple[int, int]]:
        h, w = self._gray.shape
        return {(round(w * scale * ratio), round(h * scale * ratio)) for scale in self._scales}

    def _visibility_edges(self, width: int, height: int) -> LogoEdges | None:
        template, alpha = self._template(width, height)
        return LogoEdges.from_template(template, alpha)

    def _candidates(
        self, image: Gray, sizes: set[tuple[int, int]], threshold: float,
    ) -> list[ReferenceMatch]:
        candidates = []
        for width, height in sorted(sizes):
            if not (6 <= width <= image.shape[1] and 6 <= height <= image.shape[0]):
                continue
            template, alpha = self._template(width, height)
            _, deviation = cv2.meanStdDev(template, mask=alpha)
            if deviation.item() < 3:
                continue
            scores = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED, mask=alpha)
            if alpha is not None:
                invalid = ~np.isfinite(scores) | (scores > 1.001)
                scores[invalid] = -1
            # Keep the best two spatially distinct peaks at each scale.
            for _ in range(2):
                _, score, _, (x, y) = cv2.minMaxLoc(scores)
                if score < threshold:
                    break
                region = image[y:y + height, x:x + width]
                mean, spread = cv2.meanStdDev(region, mask=alpha)
                if spread.item() >= 2 and 3 < mean.item() < 252:
                    candidates.append(ReferenceMatch(
                        BoundingBox(x, y, x + width, y + height), min(float(score), 1.0),
                    ))
                dx, dy = width // 2, height // 2
                scores[max(0, y - dy):y + dy + 1, max(0, x - dx):x + dx + 1] = -1
        return sorted(candidates, key=lambda item: -item.confidence)

    def local(
        self, image: Gray, prior: BoundingBox, threshold: float, *, wide: bool = False,
    ) -> ReferenceMatch | None:
        prior_width, prior_height = prior.x2 - prior.x1, prior.y2 - prior.y1
        margin_x = max(3, prior_width // (2 if wide else 3))
        margin_y = max(3, prior_height // (2 if wide else 3))
        x, y = max(0, prior.x1 - margin_x), max(0, prior.y1 - margin_y)
        crop = image[y:prior.y2 + margin_y, x:prior.x2 + margin_x]
        base_h, base_w = self._gray.shape
        low, high = self._scales[0], self._scales[-1]
        scales: tuple[float, ...] = (0.8, 0.85, 0.9, 0.95, 1, 1.05, 1.1, 1.15, 1.2)
        if not wide:
            scales = scales[1:-1]
        widths = {
            round(prior_width * scale) for scale in scales
            if round(base_w * low) <= round(prior_width * scale) <= round(base_w * high)
        }
        sizes = {(width, round(width * base_h / base_w)) for width in widths}
        if round(base_w * low) <= prior_width <= round(base_w * high):
            sizes.add((prior_width, prior_height))
        hits = self._candidates(crop, sizes, threshold)
        if not hits:
            return self._at_edge(image, prior, max(0.9, threshold))
        best = hits[0]
        if self._ambiguous(best, hits[1:]):
            return None
        box = best.bbox
        return ReferenceMatch(BoundingBox(x + box.x1, y + box.y1, x + box.x2, y + box.y2), best.confidence)

    def verify_fixed(self, crop: Gray, box: BoundingBox, threshold: float) -> ReferenceMatch | None:
        """Keep a stationary box when the current crop strongly matches the reference."""
        height, width = crop.shape
        exact = self._candidates(crop, {(width, height)}, max(0.985, threshold))
        return ReferenceMatch(box, exact[0].confidence) if exact else None

    def _at_edge(self, image: Gray, prior: BoundingBox, threshold: float) -> ReferenceMatch | None:
        """Verify a clipped exit or entrance near the last known position and scale."""
        height, width = image.shape
        w, h = prior.x2 - prior.x1, prior.y2 - prior.y1
        template, alpha = self._template(w, h)
        matches: list[ReferenceMatch] = []
        for vertical in (False, True):
            # Transpose so an exit through any edge becomes horizontal here.
            pixels, mark = (image.T, template.T) if vertical else (image, template)
            mask = alpha.T if vertical and alpha is not None else alpha
            marked_pixels = cv2.countNonZero(mask) if mask is not None else 0
            start, end, top, bottom = (
                (prior.y1, prior.y2, prior.x1, prior.x2) if vertical
                else (prior.x1, prior.x2, prior.y1, prior.y2)
            )
            rows, columns = pixels.shape
            length, span = end - start, bottom - top
            if span > rows or length > columns:
                continue
            first = max(0, top - max(3, span // 3))
            last = min(rows, bottom + max(3, span // 3))
            if last - first < span:
                continue
            for left in (True, False):
                edge_distance = start if left else columns - end
                if edge_distance > length // 3:
                    continue
                for hidden in range(1, min(length // 3, length - 6) + 1):
                    visible = length - hidden
                    strip = slice(hidden, None) if left else slice(None, visible)
                    region = pixels[first:last, :visible] if left else pixels[first:last, -visible:]
                    strip_mask = mask[:, strip] if mask is not None else None
                    if strip_mask is not None and cv2.countNonZero(strip_mask) < 0.67 * marked_pixels:
                        continue
                    scores = cv2.matchTemplate(region, mark[:, strip], cv2.TM_CCOEFF_NORMED, mask=strip_mask)
                    scores[~np.isfinite(scores) | (scores > 1.001)] = -1
                    _, score, _, (_, y) = cv2.minMaxLoc(scores)
                    _, deviation = cv2.meanStdDev(region[y:y + span], mask=strip_mask)
                    if score < threshold or deviation.item() < 2:
                        continue
                    x = -hidden if left else columns - visible
                    y += first
                    full = (BoundingBox(y, x, y + span, x + length) if vertical
                            else BoundingBox(x, y, x + length, y + span))
                    box = full.clipped(width, height)
                    assert box is not None
                    matches.append(ReferenceMatch(box, min(float(score), 1.0), full))
        matches.sort(key=lambda item: -item.confidence)
        if not matches or self._ambiguous(matches[0], matches[1:]):
            return None
        return matches[0]

    def _ambiguous(self, best: ReferenceMatch, others: list[ReferenceMatch]) -> bool:
        return any(
            best.confidence - candidate.confidence <= self._margin
            and iou(best.bbox, candidate.bbox) < 0.25
            for candidate in others
        )

    @cached_property
    def _reference_features(self) -> tuple[cv2.SIFT, NDArray[np.float32], NDArray[np.float32] | None]:
        sift = cv2.SIFT.create(nfeatures=2500)
        mask = None if self._alpha is None else (self._alpha >= 32).astype(np.uint8)
        points, descriptors = sift.detectAndCompute(self._gray, mask)
        locations = np.array([point.pt for point in points], dtype=np.float32)
        return sift, locations, cast(NDArray[np.float32] | None, descriptors)

    def feature_search(self, image: Gray, prior: BoundingBox | None = None) -> ReferenceMatch | None:
        """Verify a template miss with a spatially supported SIFT similarity transform."""
        if not self._use_features:
            return None
        sift, reference_points, reference_descriptors = self._reference_features
        if reference_descriptors is None or len(reference_points) < 8:
            return None
        x = y = 0
        crop = image
        if prior is not None:
            dx, dy = max(16, (prior.x2 - prior.x1) // 2), max(16, (prior.y2 - prior.y1) // 2)
            x, y = max(0, prior.x1 - dx), max(0, prior.y1 - dy)
            crop = image[y:prior.y2 + dy, x:prior.x2 + dx]
        points, descriptors = sift.detectAndCompute(crop, None)
        if descriptors is None or len(points) < 2:
            return None
        pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(reference_descriptors, descriptors, k=2)
        good = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance]
        if len(good) < 8:
            return None
        original = reference_points[[match.queryIdx for match in good]]
        observed = np.array([points[match.trainIdx].pt for match in good], dtype=np.float32)
        matrix, support = cv2.estimateAffinePartial2D(original, observed, method=cv2.RANSAC,
                                                       ransacReprojThreshold=2.5)
        if matrix is None or support is None:
            return None
        inliers = support.ravel().astype(bool)
        count = int(inliers.sum())
        h, w = self._gray.shape
        scale = float(np.hypot(*matrix[:, 0]))
        if (
            count < 8 or count / len(good) < 0.7
            or not self._scales[0] * 0.97 <= scale <= self._scales[-1] * 1.03
            or matrix[0, 0] < scale * 0.978  # About 12 degrees of rotation.
        ):
            return None
        unique = len({match.trainIdx for match, keep in zip(good, inliers, strict=True) if keep})
        extent = np.ptp(original[inliers], axis=0) / (w, h)
        spread = unique >= 8 and extent.min() >= 0.25
        # A blended watermark can retain many distinctive points only along a wordmark.
        strip = unique >= 14 and count / len(good) >= 0.8 and extent.min() >= 0.1 and extent.max() >= 0.35
        if not (spread or strip):
            return None
        corners = cv2.transform(np.array([[(0, 0), (w, 0), (0, h), (w, h)]], dtype=np.float32), matrix)[0]
        left, top = corners.min(axis=0) + (x, y)
        right, bottom = corners.max(axis=0) + (x, y)
        full = BoundingBox(floor(left), floor(top), ceil(right), ceil(bottom))
        visible = full.clipped(image.shape[1], image.shape[0])
        if visible is None or iou(full, visible) < 0.67:
            return None
        return ReferenceMatch(visible, count / len(good), full, feature_based=True)

    def global_search(self, image: Gray, threshold: float) -> ReferenceMatch | None:
        height, width = image.shape
        # Keep the smallest configured template useful in the coarse search.
        ratio = min(1.0, max(720 / max(height, width), 10 / (min(self._gray.shape) * self._scales[0])))
        coarse = image if ratio == 1 else cast(Gray, cv2.resize(
            image, (round(width * ratio), round(height * ratio)), interpolation=cv2.INTER_AREA,
        ))
        rx, ry = coarse.shape[1] / width, coarse.shape[0] / height
        hits = []
        refined: list[BoundingBox] = []
        for candidate in self._candidates(coarse, self._sizes(ratio), max(0.35, threshold - 0.25)):
            box = candidate.bbox
            prior = BoundingBox(
                round(box.x1 / rx), round(box.y1 / ry), round(box.x2 / rx), round(box.y2 / ry),
            )
            if any(iou(prior, seen) >= 0.7 for seen in refined):
                continue
            refined.append(prior)
            hit = self.local(image, prior, threshold - self._margin, wide=True)
            if hit is not None:
                hits.append(hit)
        hits.sort(key=lambda item: -item.confidence)
        if not hits or hits[0].confidence < threshold:
            return self.feature_search(image)
        if self._ambiguous(hits[0], hits[1:]):
            return None
        return hits[0]
