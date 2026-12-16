"""Apply solid, blurred, or pixelized masks to packed RGB24 frames."""

from collections.abc import Sequence
from dataclasses import replace
from enum import StrEnum
from fractions import Fraction
from math import ceil, isfinite

import numpy as np

from video_logo_masker.core.models import BoundingBox, VideoFrame


class MaskType(StrEnum):
    SOLID = "solid"
    BLUR = "blur"
    PIXELIZE = "pixelize"


_COLORS = {
    "white": (255, 255, 255), "black": (0, 0, 0), "red": (255, 0, 0),
    "green": (0, 128, 0), "blue": (0, 0, 255), "yellow": (255, 255, 0),
    "cyan": (0, 255, 255), "magenta": (255, 0, 255),
}


def parse_color(value: str | tuple[int, int, int]) -> tuple[int, int, int]:
    """Accept a named color, #RRGGBB, or an RGB integer triple."""
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in _COLORS:
            return _COLORS[normalized]
        if len(normalized) == 7 and normalized.startswith("#"):
            try:
                channels = bytes.fromhex(normalized[1:])
                return channels[0], channels[1], channels[2]
            except ValueError:
                pass
    elif isinstance(value, tuple) and len(value) == 3 and all(
        type(channel) is int and 0 <= channel <= 255 for channel in value
    ):
        return value
    raise ValueError("Color must be a named color, #RRGGBB, or an RGB tuple of bytes")


class RectangleMasker:
    """Mask the union of padded, clipped boxes without changing frame timing."""

    def __init__(
        self, padding_pixels: int = 5, padding_percent: int | float = 0,
        *, color: str | tuple[int, int, int] = "white", mask_type: str | MaskType = MaskType.SOLID,
    ) -> None:
        if type(padding_pixels) is not int or padding_pixels < 0:
            raise ValueError("Pixel padding must be a nonnegative integer")
        if type(padding_percent) not in (int, float) or padding_percent < 0 or (
            isinstance(padding_percent, float) and not isfinite(padding_percent)
        ):
            raise ValueError("Percentage padding must be a finite nonnegative number")
        self._pixels = padding_pixels
        self._ratio = Fraction(str(padding_percent)) / 100
        self.color = parse_color(color)
        self.mask_type = MaskType(mask_type)

    def _padded(self, box: BoundingBox, frame: VideoFrame) -> BoundingBox | None:
        clipped = box.clipped(frame.width, frame.height)
        if clipped is None:
            return None
        dx = self._pixels + ceil((clipped.x2 - clipped.x1) * self._ratio)
        dy = self._pixels + ceil((clipped.y2 - clipped.y1) * self._ratio)
        return BoundingBox(
            max(0, clipped.x1 - dx), max(0, clipped.y1 - dy),
            min(frame.width, clipped.x2 + dx), min(frame.height, clipped.y2 + dy),
        )

    def apply(self, frame: VideoFrame, bbox: BoundingBox) -> VideoFrame:
        return self.apply_many(frame, (bbox,))

    def apply_many(self, frame: VideoFrame, bboxes: Sequence[BoundingBox]) -> VideoFrame:
        boxes = [box for bbox in bboxes if (box := self._padded(bbox, frame)) is not None]
        if not boxes:
            return frame
        pixels = np.frombuffer(frame.pixels, dtype=np.uint8).reshape(frame.height, frame.width, 3).copy()
        if self.mask_type == MaskType.SOLID:
            for box in boxes:
                pixels[box.y1:box.y2, box.x1:box.x2] = self.color
        else:
            import cv2

            original = pixels.copy()
            for box in boxes:
                region = original[box.y1:box.y2, box.x1:box.x2]
                if self.mask_type == MaskType.BLUR:
                    masked = cv2.GaussianBlur(region, (21, 21), 0)
                else:
                    width, height = max(1, region.shape[1] // 12), max(1, region.shape[0] // 12)
                    small = cv2.resize(region, (width, height), interpolation=cv2.INTER_AREA)
                    masked = cv2.resize(small, (region.shape[1], region.shape[0]), interpolation=cv2.INTER_NEAREST)
                pixels[box.y1:box.y2, box.x1:box.x2] = masked
        return replace(frame, pixels=pixels.tobytes())


class WhiteRectangleMasker(RectangleMasker):
    """Compatibility name for the original solid white masker."""
