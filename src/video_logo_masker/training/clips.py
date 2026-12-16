"""Prepare short, source-grouped MP4 clips and unlabeled frames for review."""

import hashlib
import json
import os
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from video_logo_masker.core.exceptions import ConfigurationError, VideoError
from video_logo_masker.video.decoder import PyAVVideoReader
from video_logo_masker.video.metadata import probe_video
from video_logo_masker.video.formats import CONTAINERS


def _source_id(digest: str) -> str:
    return f"source-{digest[:16]}"


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _seconds(value: Fraction) -> str:
    return format(float(value), ".9f")


def _clip(
    ffmpeg: str, source: Path, destination: Path, stream_index: int,
    origin: Fraction, first: Fraction, last: Fraction,
) -> None:
    seek = max(Fraction(), first - origin - 1)
    # Select original presentation timestamps after a coarse keyframe seek.
    # The one-microsecond margin avoids losing a boundary frame to decimal rounding.
    margin = Fraction(1, 1_000_000)
    select = f"select='between(t,{_seconds(first - margin)},{_seconds(last + margin)})',setpts=PTS-STARTPTS"
    result = subprocess.run([
        ffmpeg, "-nostdin", "-v", "error", "-xerror", "-y", "-ss", _seconds(seek),
        "-t", _seconds(last - first + 2), "-copyts", "-i", str(source),
        "-map", f"0:{stream_index}", "-an", "-vf", select,
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-fps_mode", "passthrough", "-enc_time_base", "demux",
        "-movflags", "+faststart", str(destination),
    ], stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False)
    if result.returncode:
        raise VideoError(f"Cannot create training clip from {source}: {result.stderr.strip()}")


def _decoded_pts(path: Path) -> list[Fraction]:
    reader = PyAVVideoReader()
    reader.open(path)
    times = []
    try:
        while (frame := reader.read_next()) is not None:
            times.append(frame.timestamp.seconds)
    finally:
        reader.close()
    return times


def prepare_training_clips(
    sources: list[Path], output: Path, *, chunk_seconds: int = 45,
    frame_every_seconds: int = 2,
) -> dict[str, object]:
    """Write a new training bundle; every chunk retains its original source ID.

    Sampled PNGs are intentionally unlabeled. A reviewer must annotate them before training.
    """
    if not sources or type(chunk_seconds) is not int or not 40 <= chunk_seconds <= 50 or (
        type(frame_every_seconds) is not int or frame_every_seconds < 1
    ):
        raise ConfigurationError("Provide sources, a 40–50 second chunk target, and a positive frame interval")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise VideoError("Training clip preparation requires ffmpeg on PATH")
    if output.exists() or output.is_symlink():
        raise ConfigurationError(f"Training clip output already exists: {output}")
    resolved = [path.resolve(strict=True) for path in sources]
    if len(set(resolved)) != len(resolved):
        raise ConfigurationError("Training clip sources must be unique")
    if any(path.suffix.lower() not in CONTAINERS or not path.is_file() for path in resolved):
        raise ConfigurationError("Training clips require local MP4, MOV, MKV or WebM inputs")
    output = output.absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "format_version": 1, "chunk_seconds": chunk_seconds,
        "minimum_video_seconds_to_chunk": 120,
        "frame_every_seconds": frame_every_seconds, "sources": [], "clips": [],
        "annotation_status": "unlabeled",
    }
    source_records: list[dict[str, object]] = manifest["sources"]  # type: ignore[assignment]
    clip_records: list[dict[str, object]] = manifest["clips"]  # type: ignore[assignment]
    image_sources: dict[str, dict[str, str]] = {}
    seen_digests: set[str] = set()
    with TemporaryDirectory(prefix=".training-clips-", dir=output.parent) as temporary:
        stage = Path(temporary)
        for source in resolved:
            metadata = probe_video(source)
            if metadata.duration is None or metadata.duration <= 0:
                raise VideoError(f"Cannot determine video duration for {source}")
            digest = _sha256(source)
            if digest in seen_digests:
                raise ConfigurationError(f"Duplicate source video content in training inputs: {source}")
            seen_digests.add(digest)
            source_id = _source_id(digest)
            duration = metadata.duration
            origin = metadata.start_time or Fraction()
            chunked = duration > 120
            count = max(2, round(duration / chunk_seconds)) if chunked else 1
            # Near-even partitioning avoids a tiny trailing clip. Some durations
            # cannot be partitioned exactly into 40–50 second pieces.
            windows = [
                (duration * Fraction(index, count), duration * Fraction(index + 1, count))
                for index in range(count)
            ]
            grouped: list[list[Fraction]] = [[] for _ in windows]
            next_sample = [start for start, _ in windows]
            reader = PyAVVideoReader()
            reader.open(source)
            frame_index = 0
            try:
                while (frame := reader.read_next()) is not None:
                    elapsed = frame.timestamp.seconds - origin
                    index = min(len(windows) - 1, max(0, int(elapsed * count // duration)))
                    if not windows[index][0] <= elapsed < windows[index][1]:
                        raise VideoError(f"Frame {frame.index} falls outside the source timeline in {source}")
                    grouped[index].append(frame.timestamp.seconds)
                    if elapsed >= next_sample[index]:
                        import cv2
                        import numpy as np

                        image = Path("images") / source_id / f"frame_{frame_index:06d}.png"
                        (stage / image).parent.mkdir(parents=True, exist_ok=True)
                        pixels = np.frombuffer(frame.pixels, np.uint8).reshape(frame.height, frame.width, 3)
                        if not cv2.imwrite(str(stage / image), cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)):
                            raise VideoError(f"Cannot write training frame {image}")
                        image_sources[image.as_posix()] = {
                            "source_video": source_id,
                            "source_pts_seconds": str(frame.timestamp.seconds),
                        }
                        next_sample[index] = elapsed + frame_every_seconds
                    frame_index += 1
            finally:
                reader.close()
            source_records.append({
                "source_video": source_id, "path": str(source), "sha256": digest,
                "duration_seconds": str(duration), "frame_count": frame_index,
                "chunked": chunked,
            })
            for index, ((start, end), expected) in enumerate(zip(windows, grouped, strict=True)):
                if not expected:
                    raise VideoError(f"No frames in training interval {start}–{end} of {source}")
                relative = Path("clips") / source_id / (
                    f"chunk_{index:04d}.mp4" if chunked else f"full{source.suffix.lower()}"
                )
                destination = stage / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                if chunked:
                    _clip(ffmpeg, source, destination, metadata.video_stream_index,
                          origin, expected[0], expected[-1])
                else:
                    shutil.copyfile(source, destination)
                observed = _decoded_pts(destination)
                if len(observed) != len(expected) or any(
                    abs((item - observed[0]) - (original - expected[0])) > Fraction(1, 200)
                    for item, original in zip(observed, expected, strict=True)
                ):
                    raise VideoError(f"Training clip timing differs from source: {relative}")
                clip_records.append({
                    "path": relative.as_posix(), "source_video": source_id,
                    "source_start_seconds": str(start), "source_end_seconds": str(end),
                    "first_source_pts_seconds": str(expected[0]),
                    "last_source_pts_seconds": str(expected[-1]),
                    "frame_count": len(expected),
                    "audio": "omitted_for_visual_training" if chunked else "retained_original",
                })
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        (stage / "sources.json").write_text(json.dumps(image_sources, indent=2) + "\n", encoding="utf-8")
        try:
            os.rename(stage, output)
        except OSError as exc:
            raise VideoError(f"Cannot publish training clips at {output}: {exc}") from exc
    return {
        "output": str(output), "sources": len(source_records), "clips": len(clip_records),
        "unlabeled_images": len(image_sources), "manifest": str(output / "manifest.json"),
    }
