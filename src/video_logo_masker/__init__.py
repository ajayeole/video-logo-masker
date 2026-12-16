"""Video Logo Masker application package."""

from fractions import Fraction
from pathlib import Path


def RemoveLogo(
    file_path: str | Path,
    color: str | tuple[int, int, int] = "white",
    mask_type: str = "solid",
    *,
    output_path: str | Path | None = None,
    return_report: bool = False,
) -> Path | tuple[Path, dict[str, object]]:
    """Discover and mask one persistent logo, returning the validated new video path.

    A new sibling with the input extension is used unless output_path is supplied.
    Blur and pixelize use source pixels; color controls solid masks only.
    """
    from video_logo_masker.config.loader import load_settings
    from video_logo_masker.masking.rectangle import RectangleMasker
    from video_logo_masker.pipeline.target_video import ReferenceSearch, process_reference

    source = Path(file_path).expanduser()
    destination = Path(output_path).expanduser() if output_path is not None else source.with_name(
        f"{source.stem}_masked{source.suffix.lower()}"
    )
    settings = load_settings()
    masker = RectangleMasker(
        settings.masking.padding_pixels, settings.masking.padding_percent,
        color=color, mask_type=mask_type.lower(),
    )
    report = process_reference(
        source, destination, reference=None, search=ReferenceSearch(), masker=masker,
        tolerance=Fraction(settings.video.validation_tolerance_ms, 1000),
        scene_threshold=settings.tracking.scene_threshold,
    )
    return (destination, report) if return_report else destination
