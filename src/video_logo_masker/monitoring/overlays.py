"""Write sampled detection overlays without modifying processed video pixels."""

from collections.abc import Sequence
from pathlib import Path

import av
import numpy as np

from video_logo_masker.core.exceptions import VideoError
from video_logo_masker.core.models import LogoDetection, Track, VideoFrame


def write_overlay(
    directory: Path, frame: VideoFrame, detections: Sequence[LogoDetection],
    tracks: Sequence[Track] = (),
) -> None:
    """Save a PNG with cyan track boxes and yellow detector boxes."""
    pixels = np.frombuffer(frame.pixels, dtype=np.uint8).reshape(frame.height, frame.width, 3).copy()
    for items, color in ((tracks, (0, 255, 255)), (detections, (255, 255, 0))):
        for item in items:
            box = item.bbox
            pixels[box.y1, box.x1:box.x2] = color
            pixels[box.y2 - 1, box.x1:box.x2] = color
            pixels[box.y1:box.y2, box.x1] = color
            pixels[box.y1:box.y2, box.x2 - 1] = color

    path = directory / f"frame-{frame.index:08d}.png"
    try:
        codec = av.CodecContext.create("png", "w")
        codec.width, codec.height, codec.pix_fmt = frame.width, frame.height, "rgb24"
        native = av.VideoFrame.from_ndarray(pixels, format="rgb24")
        packets = codec.encode(native) + codec.encode(None)
        with path.open("xb") as file:
            for packet in packets:
                file.write(bytes(packet))
    except (OSError, av.FFmpegError) as exc:
        raise VideoError(f"Cannot write debug overlay {path}: {exc}") from exc
