"""Compose the mock detector, masker, and optional CPU tracker for one video."""

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from video_logo_masker.config.settings import MaskingSettings, Settings, TrackingSettings
from video_logo_masker.core.interfaces import JobContext, check_cancelled
from video_logo_masker.core.models import ProcessingMetrics


@dataclass(frozen=True, slots=True)
class MockVideoProcessor:
    """Process one video using an explicit annotation manifest."""

    annotations: Path
    masking: MaskingSettings
    tracking: bool
    tracking_settings: TrackingSettings
    validation_tolerance_ms: int
    debug_dir: Path | None = None
    debug_every: int = 10

    @classmethod
    def from_settings(
        cls, settings: Settings, annotations: Path, *, tracking: bool,
        debug_dir: Path | None = None, debug_every: int = 10,
    ) -> "MockVideoProcessor":
        """Select processing options to apply identically on one attempt or a retry."""
        return cls(
            annotations.absolute(), settings.masking, tracking, settings.tracking,
            settings.video.validation_tolerance_ms, debug_dir, debug_every,
        )

    def process(
        self, input_path: Path, output_path: Path, job_context: JobContext | None = None
    ) -> ProcessingMetrics:
        """Load the CPU fixture detector and run the existing streaming pipeline."""
        from video_logo_masker.detection.mock import MockLogoDetector
        from video_logo_masker.masking.rectangle import WhiteRectangleMasker
        from video_logo_masker.pipeline.single_video import process_video

        check_cancelled(job_context)
        tracker = None
        if self.tracking:
            from video_logo_masker.tracking.tracker import OpticalFlowTracker

            tracker = OpticalFlowTracker(self.tracking_settings)
        detector = MockLogoDetector(self.annotations)
        detector.load()
        try:
            return process_video(
                input_path, output_path, detector=detector,
                masker=WhiteRectangleMasker(self.masking.padding_pixels, self.masking.padding_percent),
                expected_frames=detector.frame_count,
                tolerance=Fraction(self.validation_tolerance_ms, 1000),
                debug_dir=self.debug_dir, debug_every=self.debug_every, tracker=tracker,
                tracking_settings=self.tracking_settings,
                verify_frame=detector.validate_frame if tracker is not None else None,
                job_context=job_context,
            )
        finally:
            detector.close()
