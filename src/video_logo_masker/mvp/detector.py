"""Detector adapters: YOLO11 single-class logo_watermark (Ultralytics) and a scripted mock for tests."""
from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from .temporal import Detection

LOG = logging.getLogger(__name__)
ACCEPTED_CLASS_NAMES = {"logo_watermark", "logo"}  # 'logo' = legacy checkpoints from earlier milestones


class DetectorError(RuntimeError):
    pass


class YoloLogoDetector:
    """Batched YOLO11 inference on BGR frames. Imports torch/ultralytics lazily."""

    def __init__(self, weights: str | Path, device: str = "auto", imgsz: int = 960, conf: float = 0.2,
                 iou: float = 0.5, half: bool = True, max_det: int = 20, batch_size: int = 16):
        weights = Path(weights)
        if not weights.is_file():
            raise DetectorError(f"Checkpoint not found: {weights}. Train one (scripts/train_mvp.py) or set detector.weights.")
        try:
            import torch
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - environment issue
            raise DetectorError("ultralytics/torch missing: use .venv-training or install the 'training' extra") from exc
        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.half = bool(half and device.startswith("cuda"))
        self.imgsz, self.conf, self.iou, self.max_det, self.batch_size = imgsz, conf, iou, max_det, batch_size
        self.sha256 = hashlib.sha256(weights.read_bytes()).hexdigest()
        self.weights = weights
        self.model = YOLO(str(weights))
        names = dict(self.model.names)
        if len(names) != 1 or next(iter(names.values())) not in ACCEPTED_CLASS_NAMES:
            raise DetectorError(f"Expected a single-class logo_watermark checkpoint, got classes {names}")
        LOG.info("YOLO detector %s (sha256 %s…) on %s half=%s imgsz=%d", weights.name, self.sha256[:12], device,
                 self.half, imgsz)

    def detect(self, frames: Sequence[np.ndarray], frame_indices: Sequence[int]) -> list[list[Detection]]:
        out: list[list[Detection]] = []
        for i in range(0, len(frames), self.batch_size):
            chunk = list(frames[i:i + self.batch_size])
            try:
                res = self.model.predict(chunk, imgsz=self.imgsz, conf=self.conf, iou=self.iou, half=self.half,
                                         device=self.device, max_det=self.max_det, verbose=False)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and len(chunk) > 1:
                    import torch
                    torch.cuda.empty_cache()
                    self.batch_size = max(1, self.batch_size // 2)
                    LOG.warning("CUDA OOM: retrying with batch_size=%d", self.batch_size)
                    return out + self.detect(frames[i:], frame_indices[i:])
                raise DetectorError(f"Inference failed: {exc}") from exc
            for r in res:
                if r.boxes is None or len(r.boxes) == 0:
                    out.append([])
                    continue
                xyxy = r.boxes.xyxy.cpu().numpy()
                conf = r.boxes.conf.cpu().numpy()
                out.append([(float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(c)) for b, c in zip(xyxy, conf)])
        return out

    def describe(self) -> dict:
        return {"type": "yolo", "weights": str(self.weights), "sha256": self.sha256, "device": self.device,
                "half": self.half, "imgsz": self.imgsz, "conf": self.conf, "iou": self.iou}


class ScriptedDetector:
    """Test double: returns detections from a function of the frame index (no model, no GPU)."""

    def __init__(self, fn: Callable[[int], list[Detection]]):
        self.fn = fn

    def detect(self, frames, frame_indices):
        return [list(self.fn(i)) for i in frame_indices]

    def describe(self) -> dict:
        return {"type": "scripted"}
