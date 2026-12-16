"""Opt-in single-frame SAM2.1 recovery through the pinned Ultralytics runtime."""

from __future__ import annotations

import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import TYPE_CHECKING

from video_logo_masker.core.exceptions import ModelError
from video_logo_masker.core.models import BoundingBox, VideoFrame, VideoMetadata
from video_logo_masker.tracking.geometry import iou

if TYPE_CHECKING:
    from ultralytics import SAM


class Sam2Segmenter:
    """Refine a recent track prompt while retaining at most one predictor frame."""

    def __init__(self, checkpoint: Path, device: str) -> None:
        self.checkpoint = checkpoint
        self.device = device
        self._model: SAM | None = None
        self._size: tuple[int, int] | None = None
        self._frame_index = -1

    def load(self) -> None:
        if self._model is not None:
            return
        if self.checkpoint.name != "sam2.1_t.pt" or not self.checkpoint.is_file():
            raise ModelError("SAM2 requires a trusted local SAM2.1 Tiny checkpoint named sam2.1_t.pt")
        try:
            with redirect_stdout(sys.stderr):
                from ultralytics import SAM

                self._model = SAM(str(self.checkpoint))
        except Exception as exc:
            raise ModelError(f"Cannot load SAM2 checkpoint {self.checkpoint}: {exc}") from exc

    def initialize_video(self, source: VideoMetadata) -> None:
        self.reset()
        self._size = source.width, source.height

    def refine_bbox(self, frame: VideoFrame, bbox: BoundingBox) -> BoundingBox | None:
        import numpy as np

        if self._size != (frame.width, frame.height) or frame.index < self._frame_index:
            raise ModelError("SAM2 recovery requires an initialized video and ordered source frames")
        self._frame_index = frame.index
        self.load()
        assert self._model is not None
        rgb = np.frombuffer(frame.pixels, dtype=np.uint8).reshape(frame.height, frame.width, 3)
        try:
            with redirect_stdout(sys.stderr):
                result, = self._model.predict(
                    source=np.ascontiguousarray(rgb[:, :, ::-1]),
                    bboxes=[[bbox.x1, bbox.y1, bbox.x2 - 1, bbox.y2 - 1]],
                    conf=0.65, device=self.device, verbose=False,
                )
            if result.masks is None or len(result.masks.data) == 0:
                return None
            mask = result.masks.data[0].detach().cpu().numpy()
        except Exception as exc:
            raise ModelError(f"SAM2 recovery failed at frame {frame.index}: {exc}") from exc
        if mask.shape != (frame.height, frame.width):
            raise ModelError("SAM2 did not return a source-frame mask")
        y, x = np.nonzero(mask)
        if not len(x):
            return None
        refined = BoundingBox(int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1)
        return refined if iou(bbox, refined) >= 0.5 else None

    def reset(self) -> None:
        if self._model is not None and self._model.predictor is not None:
            self._model.predictor.reset_image()
        self._size = None
        self._frame_index = -1

    def close(self) -> None:
        self.reset()
        self._model = None
