"""Supported media containers and compatible output codecs."""

from pathlib import Path

from video_logo_masker.core.exceptions import VideoError

CONTAINERS = {
    ".mp4": ("mp4", "libx264", "h264"),
    ".mov": ("mov", "libx264", "h264"),
    ".mkv": ("matroska", "libx264", "h264"),
    ".webm": ("webm", "libvpx-vp9", "vp9"),
}

_COPY_AUDIO = {
    ".mp4": {"aac", "mp3", "ac3", "eac3", "alac"},
    ".mov": {"aac", "mp3", "ac3", "alac", "pcm_s16le", "pcm_s24le"},
    ".mkv": {"aac", "mp3", "ac3", "eac3", "alac", "flac", "opus", "vorbis", "pcm_s16le"},
    ".webm": {"opus", "vorbis"},
}


def media_format(path: Path) -> tuple[str, str, str]:
    """Return FFmpeg container, encoder and expected video codec."""
    try:
        return CONTAINERS[path.suffix.lower()]
    except KeyError as exc:
        raise VideoError(f"Unsupported video extension {path.suffix}: expected MP4, MOV, MKV or WebM") from exc


def audio_policy(source_codecs: tuple[str, ...], destination: Path) -> tuple[tuple[bool, str | None], ...]:
    """Choose packet copy or a native codec independently for each audio stream."""
    suffix = destination.suffix.lower()
    media_format(destination)
    return tuple(
        (True, None) if codec in _COPY_AUDIO[suffix] else
        (False, "libopus" if suffix == ".webm" else "aac")
        for codec in source_codecs
    )
