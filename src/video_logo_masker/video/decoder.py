"""Stream decoded video frames with their original presentation timestamps."""

from collections.abc import Generator, Iterator
from contextlib import AbstractContextManager, contextmanager
from fractions import Fraction
from pathlib import Path

import av
from av.container import InputContainer
from av.video.stream import VideoStream

from video_logo_masker.core.exceptions import VideoError
from video_logo_masker.core.models import VideoFrame, VideoMetadata, VideoTimestamp

from .metadata import probe_video


def _decode(
    container: InputContainer, stream: VideoStream, source: VideoMetadata, *, complete: bool = True,
) -> Generator[tuple[VideoTimestamp, av.VideoFrame], None, None]:
    count = 0
    previous = None
    try:
        for packet in container.demux(stream):
            if packet.is_corrupt:
                raise VideoError(f"Corrupt video packet after frame {count - 1} in {source.path}")
            for frame in packet.decode():
                if frame.is_corrupt or not isinstance(frame, av.VideoFrame):
                    raise VideoError(f"Corrupt video frame {count} in {source.path}")
                if (frame.width, frame.height) != (source.width, source.height):
                    raise VideoError(f"Video dimensions changed at frame {count} in {source.path}")
                if frame.pts is None or not frame.time_base:
                    raise VideoError(f"Missing presentation timestamp at frame {count} in {source.path}")
                timestamp = VideoTimestamp(frame.pts, frame.time_base, frame.duration or None)
                if previous is not None and timestamp.seconds <= previous:
                    raise VideoError(f"Non-increasing presentation timestamp at frame {count} in {source.path}")
                previous = timestamp.seconds
                count += 1
                yield timestamp, frame
    except (av.FFmpegError, OSError, ValueError) as exc:
        raise VideoError(f"Cannot decode frame {count} in {source.path}: {exc}") from exc
    if complete and not count:
        raise VideoError(f"No video frames decoded in {source.path}")
    if complete and source.frame_count is not None and count != source.frame_count:
        raise VideoError(f"Decoded {count} of {source.frame_count} expected video frames in {source.path}")


@contextmanager
def _video_stream(source: VideoMetadata) -> Iterator[tuple[InputContainer, VideoStream]]:
    try:
        container = av.open(str(source.path), options={"protocol_whitelist": "file"})
    except (av.FFmpegError, OSError, ValueError) as exc:
        raise VideoError(f"Cannot open video decoder for {source.path}: {exc}") from exc
    with container:
        stream = next(
            (video for video in container.streams.video if video.index == source.video_stream_index),
            None,
        )
        if stream is None or stream.codec_context is None:
            raise VideoError(f"Unsupported video codec {source.codec or 'unknown'} in {source.path}")
        stream.codec_context.options = {"err_detect": "explode"}
        yield container, stream


@contextmanager
def decoded_frames(source: VideoMetadata) -> Iterator[Iterator[tuple[VideoTimestamp, av.VideoFrame]]]:
    """Open the selected stream and yield a bounded iterator of timestamped native frames."""
    with _video_stream(source) as (container, stream):
        yield _decode(container, stream, source)


def sample_frames(source: VideoMetadata, times: Iterator[Fraction]) -> Generator[VideoFrame, None, None]:
    """Seek backward to a keyframe and return the first frame at or after each target PTS."""
    previous: Fraction | None = None
    with _video_stream(source) as (container, stream):
        for index, target in enumerate(times):
            if previous is not None and target <= previous:
                continue
            try:
                container.seek(target // source.time_base, stream=stream, backward=True)
                frames = _decode(container, stream, source, complete=False)
                try:
                    for timestamp, native in frames:
                        if timestamp.seconds >= target:
                            previous = timestamp.seconds
                            yield VideoFrame(index, native.width, native.height, timestamp, _rgb_bytes(native))
                            break
                finally:
                    frames.close()
            except (av.FFmpegError, OSError, ValueError) as exc:
                raise VideoError(f"Cannot sample {source.path} at {target}s: {exc}") from exc


def _rgb_bytes(frame: av.VideoFrame) -> bytes:
    rgb = frame.reformat(format="rgb24")
    plane = rgb.planes[0]
    row_size = rgb.width * 3
    buffer = memoryview(plane)
    if row_size == plane.line_size:
        return bytes(buffer[: row_size * rgb.height])
    return b"".join(
        buffer[offset: offset + row_size]
        for offset in range(0, plane.line_size * rgb.height, plane.line_size)
    )


class PyAVVideoReader:
    """A streaming MP4 reader that exposes packed RGB24 frames."""

    def __init__(self) -> None:
        self._source: VideoMetadata | None = None
        self._session: AbstractContextManager[Iterator[tuple[VideoTimestamp, av.VideoFrame]]] | None = None
        self._frames: Iterator[tuple[VideoTimestamp, av.VideoFrame]] | None = None
        self._index = 0

    def open(self, input_path: Path) -> None:
        """Probe the source and open the selected video decoder."""
        if self._session is not None:
            raise VideoError("Video reader is already open")
        source = probe_video(input_path)
        session = decoded_frames(source)
        self._frames = session.__enter__()
        self._session, self._source, self._index = session, source, 0

    def get_metadata(self) -> VideoMetadata:
        """Return the metadata of the open source."""
        if self._source is None:
            raise VideoError("Video reader is closed")
        return self._source

    def read_next(self) -> VideoFrame | None:
        """Return one decoded RGB frame, or None at clean EOF."""
        if self._frames is None:
            raise VideoError("Video reader is closed")
        item = next(self._frames, None)
        if item is None:
            return None
        timestamp, native = item
        try:
            frame = VideoFrame(self._index, native.width, native.height, timestamp, _rgb_bytes(native))
        except (av.FFmpegError, OSError, ValueError) as exc:
            raise VideoError(f"Cannot convert frame {self._index} to RGB24: {exc}") from exc
        self._index += 1
        return frame

    def close(self) -> None:
        """Release the decoder and its associated file."""
        if self._session is not None:
            session = self._session
            self._session = self._source = self._frames = None
            session.__exit__(None, None, None)
