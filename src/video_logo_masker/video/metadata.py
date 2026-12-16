"""Read stream metadata from a local MP4 container."""

import json
import stat
from fractions import Fraction
from pathlib import Path
from typing import Any

from video_logo_masker.core.exceptions import VideoError
from video_logo_masker.core.models import AudioStream, VideoMetadata

from .tools import run_tool
from .formats import media_format


def _optional_int(value: int | str | None) -> int | None:
    return None if value in (None, "N/A") else int(value)


def _rate(value: str | None) -> Fraction | None:
    return None if value in (None, "N/A", "0/0") else Fraction(value)


def _time(stream: dict[str, Any], key: str, time_base: Fraction | None) -> Fraction | None:
    ticks = _optional_int(stream.get(key))
    return None if time_base is None or ticks is None else ticks * time_base


def _audio_stream(stream: dict[str, Any]) -> AudioStream:
    time_base = _rate(stream.get("time_base"))
    language = stream.get("tags", {}).get("language")
    if not isinstance(language, str) or len(language) != 3 or not language.isascii() or not language.isalpha():
        language = None
    return AudioStream(
        index=int(stream["index"]),
        codec=stream.get("codec_name", "unknown"),
        start_time=_time(stream, "start_pts", time_base),
        duration=_time(stream, "duration_ts", time_base),
        language=language,
    )


def _display_matrix(stream: dict[str, Any]) -> tuple[int, ...] | None:
    for side_data in stream.get("side_data_list", ()):
        if side_data.get("side_data_type") == "Display Matrix":
            values = tuple(
                int(value)
                for line in side_data["displaymatrix"].splitlines()
                for value in line.partition(":")[2].split()
            )
            if len(values) != 9:
                raise ValueError("Video display matrix does not contain nine values")
            return values
    return None


def probe_video(path: Path) -> VideoMetadata:
    """Probe the actual streams in a supported local media container."""
    path = path.absolute()
    media_format(path)
    try:
        info = path.stat()
    except OSError as exc:
        raise VideoError(f"Cannot open input {path}: {exc}") from exc
    if not stat.S_ISREG(info.st_mode) or info.st_size == 0:
        raise VideoError(f"Expected a nonempty regular video file at {path}")

    raw = run_tool(
        "ffprobe",
        ["-v", "error", "-protocol_whitelist", "file",
         "-show_streams", "-show_format", "-of", "json", "-i", str(path)],
        f"Cannot probe video {path}",
        timeout=30,
    )
    try:
        document = json.loads(raw)
        streams = document["streams"]
        format_info = document.get("format", {})
        family = format_info.get("format_name", "")
        suffix = path.suffix.lower()
        expected = "mov" if suffix in {".mp4", ".mov"} else "matroska"
        if expected not in family:
            raise VideoError(f"Input container does not match {suffix} extension: {family}")
        unsupported = [stream.get("codec_type") for stream in streams
                       if stream.get("codec_type") not in {"video", "audio"}
                       and not stream.get("disposition", {}).get("attached_pic")]
        if unsupported:
            raise VideoError(f"Unsupported input streams in {path}: {unsupported}")
        videos = [stream for stream in streams if stream.get("codec_type") == "video"
                  and not stream.get("disposition", {}).get("attached_pic")]
        if not videos:
            raise VideoError(f"No video stream found in {path}")
        if len(videos) != 1:
            raise VideoError(f"Expected exactly one video stream in {path}; found {len(videos)}")
        video = videos[0]
        time_base = _rate(video.get("time_base"))
        width, height = int(video["width"]), int(video["height"])
        if time_base is None or time_base <= 0 or width <= 0 or height <= 0:
            raise VideoError(f"Invalid video dimensions or stream time base in {path}")
        return VideoMetadata(
            path=path,
            width=width,
            height=height,
            video_stream_index=int(video["index"]),
            time_base=time_base,
            duration=(_time(video, "duration_ts", time_base)
                      or _rate(format_info.get("duration"))),
            start_time=_time(video, "start_pts", time_base),
            average_frame_rate=_rate(video.get("avg_frame_rate")),
            frame_count=_optional_int(video.get("nb_frames")) or None,
            audio_streams=tuple(
                _audio_stream(stream) for stream in streams if stream.get("codec_type") == "audio"
            ),
            codec=video.get("codec_name"),
            sample_aspect_ratio=(
                _rate(video.get("sample_aspect_ratio", "N/A").replace(":", "/")) or Fraction(1)
            ),
            display_matrix=_display_matrix(video),
        )
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        raise VideoError(f"Cannot interpret stream metadata in {path}: {exc}") from exc
