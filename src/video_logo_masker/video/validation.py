"""Validate timing, decodability, and audio before publishing MP4 output."""

from fractions import Fraction
from itertools import zip_longest
from pathlib import Path

from video_logo_masker.core.exceptions import VideoError
from video_logo_masker.core.models import ValidationReport, VideoMetadata, VideoTimestamp

from .audio import audio_timeline, decoded_audio_hashes
from .decoder import decoded_frames
from .metadata import probe_video
from .formats import audio_policy


def _frame_end(timestamp: VideoTimestamp, metadata: VideoMetadata) -> Fraction:
    if timestamp.duration:
        return timestamp.seconds + timestamp.duration * timestamp.time_base
    if metadata.start_time is not None and metadata.duration is not None:
        return metadata.start_time + metadata.duration
    raise VideoError(f"Cannot verify final frame duration in {metadata.path}")


def _validate_timeline(
    source: VideoMetadata, output: VideoMetadata, tolerance: Fraction
) -> tuple[Fraction, Fraction]:
    first_source = first_output = None
    with decoded_frames(source) as source_frames, decoded_frames(output) as output_frames:
        for index, (src_item, out_item) in enumerate(zip_longest(source_frames, output_frames)):
            if src_item is None or out_item is None:
                raise VideoError(f"Output video frame count diverges at frame {index}")
            src_timestamp, _ = src_item
            out_timestamp, _ = out_item
            if first_source is None:
                first_source, first_output = src_timestamp.seconds, out_timestamp.seconds
            assert first_output is not None
            shift = abs((src_timestamp.seconds - first_source) - (out_timestamp.seconds - first_output))
            if shift > tolerance:
                raise VideoError(f"Output PTS differs by {float(shift):.6f}s at frame {index}")
    assert first_source is not None and first_output is not None
    if abs(first_source - first_output) > tolerance:
        raise VideoError("Output video start time differs from source")
    src_duration = _frame_end(src_timestamp, source) - first_source
    out_duration = _frame_end(out_timestamp, output) - first_output
    if abs(src_duration - out_duration) > tolerance:
        raise VideoError("Output video duration differs from source")
    return first_source, first_output


def _validate_audio(
    source: VideoMetadata,
    output: VideoMetadata,
    first_source: Fraction,
    first_output: Fraction,
    tolerance: Fraction,
) -> None:
    if len(source.audio_streams) != len(output.audio_streams):
        raise VideoError("Output audio stream count differs from source")
    if not source.audio_streams:
        return
    policies = audio_policy(tuple(item.codec for item in source.audio_streams), output.path)
    for index, (src, out) in enumerate(zip(source.audio_streams, output.audio_streams, strict=True)):
        copy_audio, encoded_codec = policies[index]
        if copy_audio and src.codec != out.codec:
            raise VideoError(f"Output audio track {index} codec differs from source")
        if not copy_audio and out.codec != ("opus" if encoded_codec == "libopus" else "aac"):
            raise VideoError(f"Output audio track {index} has an unexpected converted codec")
        with audio_timeline(source.path, src) as src_packets, audio_timeline(output.path, out) as out_packets:
            first_src = first_out = last_src = last_out = None
            for src_packet, out_packet in zip_longest(src_packets, out_packets):
                if copy_audio and (src_packet is None or out_packet is None):
                    raise VideoError(f"Output audio track {index} packet count differs from source")
                if src_packet is not None:
                    first_src = src_packet[0] if first_src is None else first_src
                    last_src = src_packet[0] + src_packet[1]
                if out_packet is not None:
                    first_out = out_packet[0] if first_out is None else first_out
                    last_out = out_packet[0] + out_packet[1]
                if copy_audio:
                    assert src_packet is not None and out_packet is not None
                    shift = abs((src_packet[0] - first_source) - (out_packet[0] - first_output))
                    if shift > tolerance or abs(src_packet[1] - out_packet[1]) > tolerance:
                        raise VideoError(f"Output audio track {index} packet timing differs from source")
            if None in (first_src, first_out, last_src, last_out):
                raise VideoError(f"Cannot verify audio track {index} alignment")
            sync_tolerance = tolerance if copy_audio else max(tolerance, Fraction(1, 40))
            if abs((first_src - first_source) - (first_out - first_output)) > sync_tolerance:
                raise VideoError(f"Output audio track {index} start offset differs from source")
            if abs((last_src - first_source) - (last_out - first_output)) > sync_tolerance:
                raise VideoError(f"Output audio track {index} end offset differs from source")

    src_audio = decoded_audio_hashes(source.path)
    out_audio = decoded_audio_hashes(output.path)
    if len(src_audio) != len(source.audio_streams) or len(out_audio) != len(source.audio_streams):
        raise VideoError("Decoded output audio track count differs from source")
    if any(src_audio[index] != out_audio[index] for index, (copy_audio, _) in enumerate(policies)
           if copy_audio):
        raise VideoError("Decoded output audio samples differ from source")


def validate_output(
    source: VideoMetadata, candidate: Path, *, tolerance: Fraction = Fraction(1, 200)
) -> ValidationReport:
    """Decode source and candidate timelines and compare all video and audio timing."""
    if tolerance < 0:
        raise ValueError("Timing tolerance must be nonnegative")
    try:
        output = probe_video(candidate)
        if (source.width, source.height) != (output.width, output.height):
            raise VideoError("Output video dimensions differ from source")
        if source.sample_aspect_ratio != output.sample_aspect_ratio:
            raise VideoError("Output sample aspect ratio differs from source")
        if source.display_matrix != output.display_matrix:
            raise VideoError("Output display matrix differs from source")
        first_source, first_output = _validate_timeline(source, output, tolerance)
        _validate_audio(source, output, first_source, first_output, tolerance)
    except VideoError as exc:
        return ValidationReport(errors=(str(exc),))
    return ValidationReport()
