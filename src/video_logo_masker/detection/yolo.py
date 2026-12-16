"""Lazy Ultralytics adapter for a trusted local, single-class logo checkpoint."""

from __future__ import annotations

import hashlib
import math
import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import TYPE_CHECKING

from video_logo_masker.config.settings import DetectionSettings
from video_logo_masker.core.exceptions import ModelError
from video_logo_masker.core.models import BoundingBox, LogoDetection, ValidationReport, VideoFrame

if TYPE_CHECKING:
    import torch
    from ultralytics import YOLO


def checkpoint_sha256(path: Path | None) -> str:
    """Require a local PyTorch checkpoint and fingerprint its contents."""
    if path is None or path.suffix.lower() != ".pt" or not path.is_file():
        raise ModelError(f"Expected a trusted local .pt checkpoint, got {path}")
    try:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError as exc:
        raise ModelError(f"Cannot read checkpoint {path}: {exc}") from exc


class YoloLogoDetector:
    """Predict generic logos from RGB24 source frames using Ultralytics."""

    def __init__(self, settings: DetectionSettings, expected_sha256: str | None = None) -> None:
        self.settings = settings
        self.expected_sha256 = expected_sha256
        self.sha256: str | None = None
        self.device: str | None = None
        self._torch: torch | None = None
        self._model: YOLO | None = None

    def load(self) -> None:
        if self._model is not None:
            return
        sha256 = checkpoint_sha256(self.settings.checkpoint)
        if self.expected_sha256 is not None and sha256 != self.expected_sha256:
            raise ModelError(f"YOLO checkpoint changed since submission: {self.settings.checkpoint}")
        try:
            with redirect_stdout(sys.stderr):
                import torch
                from ultralytics import YOLO
        except (ImportError, OSError, RuntimeError) as exc:
            raise ModelError(f"Cannot import the YOLO runtime. Install the training extra: {exc}") from exc

        device = self.settings.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            if not torch.cuda.is_available():
                raise ModelError("CUDA is unavailable. Verify the NVIDIA driver and CUDA build of PyTorch.")
            device = "cuda:0"
        if self.settings.half and device == "cpu":
            raise ModelError("FP16 detection requires CUDA")

        try:
            with redirect_stdout(sys.stderr):
                if device == "cuda:0":
                    torch.cuda.init()
                model = YOLO(str(self.settings.checkpoint), task="detect")
                if model.task != "detect" or model.names != {0: "logo"}:
                    raise ModelError("YOLO checkpoint must detect a single class named logo at index 0")
        except ModelError:
            raise
        except Exception as exc:
            raise ModelError(f"Cannot load YOLO checkpoint {self.settings.checkpoint} on {device}: {exc}") from exc
        self._torch, self._model = torch, model
        self.device, self.sha256 = device, sha256

    def reset_memory_peak(self) -> None:
        if self.device == "cuda:0" and self._torch is not None:
            self._torch.cuda.reset_peak_memory_stats(self.device)

    def peak_memory_bytes(self) -> int | None:
        if self.device == "cuda:0" and self._torch is not None:
            return self._torch.cuda.max_memory_allocated(self.device)
        return None

    def health_check(self) -> ValidationReport:
        return ValidationReport() if self._model is not None else ValidationReport(("YOLO is not loaded",))

    def detect(self, frame: VideoFrame) -> tuple[LogoDetection, ...]:
        if self._model is None or self._torch is None:
            raise ModelError("Load the YOLO detector before running inference")
        import numpy as np

        rgb = np.frombuffer(frame.pixels, dtype=np.uint8).reshape(frame.height, frame.width, 3)
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        try:
            with redirect_stdout(sys.stderr):
                result, = self._model.predict(
                    source=bgr, device=self.device, imgsz=self.settings.image_size,
                    conf=self.settings.confidence, quantize=16 if self.settings.half else None,
                    verbose=False,
                )
            if result.orig_shape != (frame.height, frame.width) or result.boxes is None:
                raise ModelError("YOLO did not return detection boxes in source-frame coordinates")
            rows = result.boxes.data.detach().cpu().tolist()
        except self._torch.cuda.OutOfMemoryError as exc:
            raise ModelError("YOLO ran out of CUDA memory. Lower detection.image_size or enable FP16.") from exc
        except ModelError:
            raise
        except Exception as exc:
            raise ModelError(f"YOLO inference failed on frame {frame.index}: {exc}") from exc

        detections = []
        for x1, y1, x2, y2, confidence, class_id in rows:
            if not all(math.isfinite(n) for n in (x1, y1, x2, y2, confidence, class_id)):
                continue
            if class_id != 0 or not self.settings.confidence <= confidence <= 1 or x1 >= x2 or y1 >= y2:
                continue
            box = BoundingBox(math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2))
            if (clipped := box.clipped(frame.width, frame.height)) is not None:
                detections.append(LogoDetection(frame.index, clipped, confidence))
        return tuple(detections)

    def close(self) -> None:
        self._model = self._torch = None
        self.device = self.sha256 = None
