"""Geometry for track localization and association."""

from math import ceil, floor

from video_logo_masker.core.models import BoundingBox


def iou(left: BoundingBox, right: BoundingBox) -> float:
    """Return intersection over union in source pixel coordinates."""
    overlap = max(0, min(left.x2, right.x2) - max(left.x1, right.x1)) * max(
        0, min(left.y2, right.y2) - max(left.y1, right.y1)
    )
    union = (left.x2 - left.x1) * (left.y2 - left.y1) + (
        (right.x2 - right.x1) * (right.y2 - right.y1)
    ) - overlap
    return overlap / union


def box_at(
    cx: float, cy: float, width: float, height: float, image_width: int, image_height: int
) -> BoundingBox | None:
    """Round a center and size outward and clip to the image."""
    width, height = max(1.0, width), max(1.0, height)
    return BoundingBox(
        floor(cx - width / 2), floor(cy - height / 2),
        ceil(cx + width / 2), ceil(cy + height / 2),
    ).clipped(image_width, image_height)
