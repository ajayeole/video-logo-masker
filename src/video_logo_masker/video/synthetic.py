"""Generate deterministic MP4 fixtures and frame-level logo annotations."""

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from video_logo_masker.core.exceptions import VideoError
from video_logo_masker.core.models import BoundingBox, VideoFrame, VideoMetadata, VideoTimestamp

from .encoder import PyAVVideoWriter
from .output import publish_new, require_new_mp4
from .tools import run_tool

_FRAME_COUNT = 16
_TIME_BASE = Fraction(1, 1000)
_BACKGROUND = bytes((20, 25, 32))


@dataclass(frozen=True, slots=True)
class SyntheticLogo:
    """One generated rectangle and its stable identity."""

    name: str
    bbox: BoundingBox


@dataclass(frozen=True, slots=True)
class SyntheticAnnotation:
    """Ground truth for one generated frame."""

    frame_index: int
    timestamp: VideoTimestamp
    logos: tuple[SyntheticLogo, ...]


def _annotate(width: int, height: int, vfr: bool) -> tuple[SyntheticAnnotation, ...]:
    pts = 0
    size = max(4, min(width, height) // 6)
    result = []
    for index in range(_FRAME_COUNT):
        duration = (40, 60, 20, 80)[index % 4] if vfr else 40
        x = index * (width - size) // (_FRAME_COUNT - 1)
        y = height // 2
        logos = [
            SyntheticLogo("stationary", BoundingBox(2, 2, 2 + size, 2 + size)),
            SyntheticLogo("moving", BoundingBox(x, y, x + size, y + size)),
        ]
        if 3 <= index < 7 or index >= 10:
            edge = BoundingBox(width - size, height - size, width + size, height + size)
            clipped = edge.clipped(width, height)
            assert clipped is not None
            logos.append(SyntheticLogo("intermittent", clipped))
        result.append(SyntheticAnnotation(index, VideoTimestamp(pts, _TIME_BASE, duration), tuple(logos)))
        pts += duration
    return tuple(result)


def _render(annotation: SyntheticAnnotation, width: int, height: int) -> VideoFrame:
    colors = {"stationary": (220, 52, 40), "moving": (58, 200, 88), "intermittent": (40, 101, 239)}
    pixels = bytearray(_BACKGROUND * (width * height))
    for logo in annotation.logos:
        box = logo.bbox
        fill = bytes(colors[logo.name]) * (box.x2 - box.x1)
        for row in range(box.y1, box.y2):
            start = (row * width + box.x1) * 3
            pixels[start: start + len(fill)] = fill
    return VideoFrame(annotation.frame_index, width, height, annotation.timestamp, bytes(pixels))


def _add_tone(video: Path, output: Path, total_ms: int, delay_ms: int) -> None:
    duration = (total_ms - delay_ms) / 1000
    run_tool(
        "ffmpeg",
        [
            "-nostdin", "-hide_banner", "-v", "error", "-xerror", "-n", "-copyts",
            "-protocol_whitelist", "file", "-f", "mov", "-i", str(video),
            "-itsoffset", f"{delay_ms / 1000:.3f}", "-f", "lavfi", "-i",
            f"sine=frequency=880:sample_rate=48000:duration={duration:.3f}",
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
            "-avoid_negative_ts", "disabled", "-use_editlist", "1",
            "-video_track_timescale", "1000", "-movflags", "+faststart", "-f", "mp4", str(output),
        ],
        "Cannot add the synthetic AAC tone",
    )


def generate_synthetic(
    output_path: Path,
    *,
    width: int = 128,
    height: int = 96,
    vfr: bool = False,
    audio: bool = False,
    audio_delay_ms: int = 0,
) -> tuple[SyntheticAnnotation, ...]:
    """Write a short MP4 with labeled moving, stationary, boundary, and intermittent logos."""
    if width < 32 or height < 24:
        raise VideoError("Synthetic fixtures need dimensions of at least 32×24")
    annotations = _annotate(width, height, vfr)
    total_ms = sum(item.timestamp.duration or 0 for item in annotations)
    if not 0 <= audio_delay_ms < total_ms or (audio_delay_ms and not audio):
        raise VideoError("Audio delay needs an audio track and must fit within the synthetic clip")
    output_path = output_path.absolute()
    require_new_mp4(output_path)
    source = VideoMetadata(
        output_path, width, height, 0, _TIME_BASE, average_frame_rate=Fraction(25)
    )
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".logo-synthetic-", dir=output_path.parent) as work:
            candidate = Path(work) / "silent.mp4"
            writer = PyAVVideoWriter()
            writer.open(candidate, source)
            try:
                for annotation in annotations:
                    writer.write_frame(_render(annotation, width, height))
                writer.close()
            finally:
                writer.abort()
            if audio:
                with_audio = Path(work) / "with-tone.mp4"
                _add_tone(candidate, with_audio, total_ms, audio_delay_ms)
                candidate = with_audio
            publish_new(candidate, output_path)
    except OSError as exc:
        raise VideoError(f"Cannot create synthetic fixture {output_path}: {exc}") from exc
    return annotations
