"""Encode compatible containers on the source presentation timeline."""

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import av
from av.container import OutputContainer
from av.video.stream import VideoStream

from video_logo_masker.core.exceptions import VideoError
from video_logo_masker.core.models import VideoFrame, VideoMetadata

from .audio import remux_audio
from .formats import media_format
from .output import publish_new, require_new_video


@dataclass(slots=True)
class _Session:
    source: VideoMetadata
    destination: Path
    work_dir: TemporaryDirectory
    video_path: Path
    container: OutputContainer
    stream: VideoStream
    time_base: Fraction
    pending: VideoFrame | None = None


def _ticks(seconds: Fraction, time_base: Fraction) -> int:
    ticks = seconds / time_base
    if ticks.denominator != 1:
        raise VideoError(f"Timestamp {seconds}s cannot be represented in output time base {time_base}")
    return ticks.numerator


def _rgb_frame(frame: VideoFrame) -> av.VideoFrame:
    native = av.VideoFrame(frame.width, frame.height, "rgb24")
    plane = native.planes[0]
    row_size = frame.width * 3
    if plane.line_size == row_size and plane.buffer_size == len(frame.pixels):
        plane.update(frame.pixels)
    else:
        padded = bytearray(plane.buffer_size)
        pixels = memoryview(frame.pixels)
        for row in range(frame.height):
            src = row * row_size
            dst = row * plane.line_size
            padded[dst: dst + row_size] = pixels[src: src + row_size]
        plane.update(padded)
    return native


def _encode(session: _Session, frame: VideoFrame, duration: Fraction) -> None:
    native = _rgb_frame(frame).reformat(format=session.stream.pix_fmt)
    native.time_base = session.time_base
    native.pts = _ticks(frame.timestamp.seconds, session.time_base)
    native.duration = _ticks(duration, session.time_base)
    packets = session.stream.encode(native)
    if len(packets) != 1 or packets[0].pts != native.pts:
        raise VideoError("The video encoder did not emit the submitted frame in presentation order")
    packet = packets[0]
    packet.duration = _ticks(duration, packet.time_base or session.time_base)
    session.container.mux(packet)


def _last_duration(frame: VideoFrame, source: VideoMetadata) -> Fraction:
    timestamp = frame.timestamp
    if timestamp.duration:
        return timestamp.duration * timestamp.time_base
    if source.start_time is not None and source.duration is not None:
        remaining = source.start_time + source.duration - timestamp.seconds
        if remaining > 0:
            return remaining
    raise VideoError(f"Cannot determine the duration of the last frame in {source.path}")


class PyAVVideoWriter:
    """Encode frames incrementally, using the next PTS to set each display interval."""

    def __init__(self) -> None:
        self._session: _Session | None = None

    def open(self, temporary_path: Path, source: VideoMetadata) -> None:
        """Create a private video-only encode in the destination filesystem."""
        if self._session is not None:
            raise VideoError("Video writer is already open")
        path = temporary_path.absolute()
        require_new_video(path)
        format_name, video_encoder, _ = media_format(path)
        if source.time_base <= 0 or source.width <= 0 or source.height <= 0:
            raise VideoError("Video writer requires positive dimensions and time base")
        time_base = Fraction(1, source.time_base.denominator)
        work_dir = None
        container = None
        try:
            work_dir = TemporaryDirectory(prefix=".logo-encode-", dir=path.parent)
            video_path = Path(work_dir.name) / f"encoded{path.suffix.lower()}"
            options = {"avoid_negative_ts": "disabled"}
            if format_name in {"mp4", "mov"}:
                options.update({"video_track_timescale": str(time_base.denominator),
                                "use_editlist": "1", "movflags": "+faststart"})
            container = av.open(
                str(video_path), mode="w", format=format_name, options=options,
            )
            # The rate is an encoder hint. Packet duration and PTS drive the MP4 timeline.
            stream = container.add_stream(video_encoder, rate=source.average_frame_rate or 25)
            stream.width, stream.height = source.width, source.height
            stream.pix_fmt = ("yuv444p" if source.width % 2 or source.height % 2 else "yuv420p") if (
                format_name != "webm"
            ) else "yuv420p"
            stream.time_base = stream.codec_context.time_base = time_base
            stream.codec_context.sample_aspect_ratio = source.sample_aspect_ratio
            if source.display_matrix is not None:
                stream.set_display_matrix(source.display_matrix)
            stream.codec_context.max_b_frames = 0
            stream.options = ({"deadline": "realtime", "cpu-used": "5", "crf": "30", "b": "0",
                               "lag-in-frames": "0", "auto-alt-ref": "0"}
                              if format_name == "webm" else
                              {"preset": "veryfast", "tune": "zerolatency", "crf": "18"})
            container.start_encoding()
        except (av.FFmpegError, OSError, ValueError) as exc:
            try:
                if container is not None:
                    container.close()
            finally:
                if work_dir is not None:
                    work_dir.cleanup()
            raise VideoError(f"Cannot start video encoding for {path}: {exc}") from exc
        self._session = _Session(source, path, work_dir, video_path, container, stream, time_base)

    def write_frame(self, frame: VideoFrame) -> None:
        """Queue one RGB frame and encode the previous frame once its interval is known."""
        if (session := self._session) is None:
            raise VideoError("Video writer is closed")
        if (frame.width, frame.height) != (session.source.width, session.source.height):
            raise VideoError(f"Unexpected dimensions at output frame {frame.index}")
        if frame.timestamp.seconds < 0:
            raise VideoError(f"Cannot encode negative video PTS at frame {frame.index}")
        if (pending := session.pending) is not None:
            duration = frame.timestamp.seconds - pending.timestamp.seconds
            if duration <= 0:
                raise VideoError(f"Non-increasing output timestamp at frame {frame.index}")
            try:
                _encode(session, pending, duration)
            except (av.FFmpegError, OSError, ValueError) as exc:
                raise VideoError(f"Cannot encode frame {pending.index}: {exc}") from exc
        session.pending = frame

    def close(self) -> None:
        """Finish encoding, retain compatible audio, and stage the completed video."""
        if (session := self._session) is None:
            return
        self._session = None
        try:
            try:
                if session.pending is None:
                    raise VideoError("Cannot finalize a video with no frames")
                _encode(session, session.pending, _last_duration(session.pending, session.source))
                if session.stream.encode(None):
                    raise VideoError("The H.264 encoder returned unexpected delayed frames")
            finally:
                session.container.close()
            candidate = session.video_path
            if session.source.audio_streams:
                candidate = Path(session.work_dir.name) / f"with-audio{session.destination.suffix.lower()}"
                remux_audio(session.video_path, session.source, candidate)
            publish_new(candidate, session.destination)
        except (av.FFmpegError, OSError, ValueError) as exc:
            raise VideoError(f"Cannot finalize video {session.destination}: {exc}") from exc
        finally:
            session.work_dir.cleanup()

    def abort(self) -> None:
        """Discard the pending frame and any partial encode."""
        if (session := self._session) is not None:
            self._session = None
            try:
                session.container.close()
            finally:
                session.work_dir.cleanup()
