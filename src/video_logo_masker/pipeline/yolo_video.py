"""Compose production inference with the shared video and tracking pipeline."""

import sys
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from time import perf_counter

from video_logo_masker.config.settings import MaskingSettings, SegmentationSettings, Settings, TrackingSettings
from video_logo_masker.core.exceptions import ModelError
from video_logo_masker.core.interfaces import JobContext, check_cancelled
from video_logo_masker.core.models import ProcessingMetrics
from video_logo_masker.detection.yolo import YoloLogoDetector


@dataclass(frozen=True, slots=True)
class YoloVideoProcessor:
    detector: YoloLogoDetector
    masking: MaskingSettings
    tracking: bool
    tracking_settings: TrackingSettings
    validation_tolerance_ms: int
    debug_dir: Path | None = None
    debug_every: int = 10
    segmentation: SegmentationSettings = SegmentationSettings(False, None)

    @classmethod
    def from_settings(
        cls, settings: Settings, *, tracking: bool, debug_dir: Path | None = None,
        debug_every: int = 10,
    ) -> "YoloVideoProcessor":
        return cls(
            YoloLogoDetector(settings.detection), settings.masking, tracking,
            settings.tracking, settings.video.validation_tolerance_ms, debug_dir, debug_every,
            settings.segmentation,
        )

    def process(
        self, input_path: Path, output_path: Path, job_context: JobContext | None = None,
    ) -> ProcessingMetrics:
        """Reuse the loaded detector across jobs. Each video gets fresh tracking state."""
        from video_logo_masker.masking.rectangle import WhiteRectangleMasker
        from video_logo_masker.pipeline.single_video import process_video

        started = perf_counter()
        check_cancelled(job_context)
        tracker = None
        if self.tracking:
            from video_logo_masker.tracking.tracker import OpticalFlowTracker

            tracker = OpticalFlowTracker(self.tracking_settings)
        self.detector.load()
        self.detector.reset_memory_peak()
        segmenter = None
        if self.segmentation.enabled:
            from video_logo_masker.segmentation.sam2 import Sam2Segmenter

            assert self.segmentation.checkpoint is not None and self.detector.device is not None
            segmenter = Sam2Segmenter(self.segmentation.checkpoint, self.detector.device)
        try:
            metrics = process_video(
                input_path, output_path, detector=self.detector,
                masker=WhiteRectangleMasker(self.masking.padding_pixels, self.masking.padding_percent),
                tolerance=Fraction(self.validation_tolerance_ms, 1000),
                debug_dir=self.debug_dir, debug_every=self.debug_every, tracker=tracker,
                tracking_settings=self.tracking_settings, job_context=job_context,
                segmenter=segmenter, segmentation_max_gap=self.segmentation.max_gap_frames,
            )
        except ModelError:
            self.detector.close()
            raise
        finally:
            if segmenter is not None:
                segmenter.close()
        peak_ram = None
        if sys.platform.startswith("linux"):
            import resource

            peak_ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        return replace(
            metrics, elapsed_seconds=perf_counter() - started,
            peak_ram_bytes=peak_ram,
            peak_vram_bytes=self.detector.peak_memory_bytes(),
        )
