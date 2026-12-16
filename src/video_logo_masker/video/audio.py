"""Copy audio streams into the MP4 and verify decoded samples."""

from collections.abc import Iterator
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path

import av

from video_logo_masker.core.exceptions import VideoError
from video_logo_masker.core.models import AudioStream, VideoMetadata

from .tools import run_tool
from .formats import audio_policy, media_format

_FFMPEG = ["-nostdin", "-hide_banner", "-v", "fatal", "-xerror"]
_INPUT = ["-protocol_whitelist", "file", "-i"]


def remux_audio(video: Path, source: VideoMetadata, output: Path) -> None:
    """Copy compatible audio or convert only the tracks the container cannot carry."""
    container, _, _ = media_format(output)
    policies = audio_policy(tuple(item.codec for item in source.audio_streams), output)
    mapping = ["-map", "0:v:0"]
    language_tags: list[str] = []
    for index, audio in enumerate(source.audio_streams):
        mapping.extend(("-map", f"1:{audio.index}"))
        if audio.language:
            language_tags.extend((f"-metadata:s:a:{index}", f"language={audio.language}"))
    run_tool(
        "ffmpeg",
        [
            *_FFMPEG, "-n", "-copyts", *_INPUT, str(video), *_INPUT, str(source.path),
            *mapping, "-map_metadata", "-1", "-map_metadata:s", "-1", "-map_chapters", "-1",
            *language_tags,
            "-c:v", "copy",
            *(option for index, (copy_audio, codec) in enumerate(policies)
              for option in (f"-c:a:{index}", "copy" if copy_audio else codec or "aac")),
            "-avoid_negative_ts", "disabled",
            *(["-use_editlist", "1", "-video_track_timescale",
               str(source.time_base.denominator)] if container in {"mp4", "mov"} else []),
            *(["-movflags", "+faststart"] if container in {"mp4", "mov"} else []),
            "-f", container, str(output),
        ],
        f"Cannot place audio streams from {source.path} into {output.suffix}",
    )


def decoded_audio_hashes(path: Path) -> tuple[str, ...]:
    """Decode the audio tracks and return their SHA-256 digests in stream order."""
    lines = run_tool(
        "ffmpeg",
        [
            *_FFMPEG, "-err_detect", "explode", *_INPUT, str(path), "-map", "0:a",
            "-c:a", "pcm_s32le", "-f", "streamhash", "-hash", "sha256", "-",
        ],
        f"Cannot decode audio in {path}",
    )
    return tuple(line.rsplit("=", 1)[-1] for line in lines.splitlines() if line)


@contextmanager
def audio_timeline(
    path: Path, stream: AudioStream
) -> Iterator[Iterator[tuple[Fraction, Fraction]]]:
    """Yield packet presentation time and duration for one track in bounded memory."""
    try:
        with av.open(str(path), options={"protocol_whitelist": "file"}) as container:
            track = next((item for item in container.streams.audio if item.index == stream.index), None)
            if track is None:
                raise VideoError(f"Missing audio track {stream.index} in {path}")

            def packets() -> Iterator[tuple[Fraction, Fraction]]:
                for packet in container.demux(track):
                    if not packet.size:
                        continue
                    if (
                        packet.is_corrupt or packet.pts is None
                        or not packet.time_base or packet.duration is None
                    ):
                        raise VideoError(
                            f"Corrupt or untimed audio packet in track {stream.index} of {path}"
                        )
                    yield packet.pts * packet.time_base, packet.duration * packet.time_base

            yield packets()
    except (av.FFmpegError, OSError, ValueError) as exc:
        raise VideoError(f"Cannot read audio timing in {path}: {exc}") from exc
