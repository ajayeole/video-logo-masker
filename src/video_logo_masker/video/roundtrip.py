"""Run a timestamp-preserving single-video round-trip with optional frame transforms."""

from collections.abc import Callable, Iterator
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from video_logo_masker.core.enums import JobStatus
from video_logo_masker.core.exceptions import VideoError
from video_logo_masker.core.interfaces import JobContext, VideoReader, VideoWriter, check_cancelled
from video_logo_masker.core.models import ProcessingProgress, VideoFrame, VideoMetadata

from .decoder import PyAVVideoReader
from .encoder import PyAVVideoWriter
from .formats import media_format
from .output import publish_new, require_new_video
from .validation import validate_output


def round_trip(
    input_path: Path,
    output_path: Path,
    *,
    tolerance: Fraction = Fraction(1, 200),
    reader: VideoReader | None = None,
    writer: VideoWriter | None = None,
    transform_frames: Callable[[Iterator[VideoFrame]], Iterator[VideoFrame]] | None = None,
    job_context: JobContext | None = None,
    prepare: Callable[[VideoMetadata], None] | None = None,
) -> VideoMetadata:
    """Encode and validate one supported container with a bounded frame path."""
    if tolerance < 0:
        raise ValueError("Timing tolerance must be nonnegative")
    output_path = output_path.absolute()
    require_new_video(output_path)
    media_format(input_path)
    if input_path.suffix.lower() != output_path.suffix.lower():
        raise VideoError("Output extension must match the input container")
    reader = PyAVVideoReader() if reader is None else reader
    writer = PyAVVideoWriter() if writer is None else writer
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".logo-roundtrip-", dir=output_path.parent) as work:
            candidate = Path(work) / f"candidate{output_path.suffix.lower()}"
            check_cancelled(job_context)
            reader.open(input_path)
            try:
                source = reader.get_metadata()
                if prepare is not None:
                    prepare(source)
                if job_context is not None:
                    job_context.report_progress(ProcessingProgress(0, source.frame_count))
                    job_context.set_stage(JobStatus.PROCESSING)
                writer.open(candidate, source)
                try:
                    frames = iter(reader.read_next, None)
                    if transform_frames is not None:
                        frames = transform_frames(frames)
                    for frame in frames:
                        check_cancelled(job_context)
                        writer.write_frame(frame)
                        if job_context is not None:
                            job_context.report_progress(ProcessingProgress(frame.index + 1, source.frame_count))
                    if job_context is not None:
                        job_context.set_stage(JobStatus.ENCODING)
                    writer.close()
                finally:
                    writer.abort()
            finally:
                reader.close()
            if job_context is not None:
                job_context.set_stage(JobStatus.VALIDATING_OUTPUT)
            report = validate_output(source, candidate, tolerance=tolerance)
            if not report.valid:
                raise VideoError(f"Output validation failed: {report.errors[0]}")
            check_cancelled(job_context)
            publish_new(candidate, output_path)
    except OSError as exc:
        raise VideoError(f"Cannot create round-trip output {output_path}: {exc}") from exc
    return source
