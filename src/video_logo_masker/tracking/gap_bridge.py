"""Keep a stationary mask through a bounded, confirmed detection gap."""

from collections.abc import Generator, Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from tempfile import SpooledTemporaryFile

from video_logo_masker.core.models import BoundingBox, VideoFrame, VideoTimestamp
from video_logo_masker.tracking.geometry import iou

_MAX_SPOOL_BYTES = 8 * 1024 * 1024
_MAX_PENDING_FRAMES = 240


@dataclass(frozen=True, slots=True)
class MaskObservation:
    frame: VideoFrame
    box: BoundingBox | None
    breaks_bridge: bool = False
    held: bool = False


def bridge_short_gaps(
    observations: Iterator[MaskObservation],
    max_gap: Fraction,
    work_dir: Path,
) -> Iterator[tuple[VideoFrame, BoundingBox | None, bool]]:
    """Fill only gaps bracketed by detections at substantially the same position."""
    if not max_gap:
        for observation in observations:
            yield observation.frame, observation.box, False
        return

    with SpooledTemporaryFile(max_size=_MAX_SPOOL_BYTES, dir=str(work_dir)) as spool:
        pending: list[tuple[int, VideoTimestamp, BoundingBox | None]] = []
        left: BoundingBox | None = None

        def drain(width: int, height: int, box: BoundingBox | None) -> Generator[
            tuple[VideoFrame, BoundingBox | None, bool], None, None
        ]:
            if not pending:
                return
            spool.seek(0)
            for index, timestamp, held_box in pending:
                pixels = spool.read(width * height * 3)
                yield VideoFrame(index, width, height, timestamp, pixels), held_box or box, (
                    held_box is None and box is not None
                )
            pending.clear()
            spool.seek(0)
            spool.truncate()

        last_frame: VideoFrame | None = None
        for observation in observations:
            frame, box = observation.frame, observation.box
            last_frame = frame
            if observation.breaks_bridge:
                yield from drain(frame.width, frame.height, None)
                yield frame, box, False
                left = None
                continue
            unmatched = box is None or observation.held
            if pending and (
                frame.timestamp.seconds - pending[0][1].seconds > max_gap
                or (unmatched and len(pending) >= _MAX_PENDING_FRAMES)
            ):
                yield from drain(frame.width, frame.height, None)
                left = None

            if unmatched and left is not None:
                spool.write(frame.pixels)
                pending.append((frame.index, frame.timestamp, box))
                continue

            if pending:
                fill = None
                if left is not None and box is not None and iou(left, box) >= 0.8:
                    fill = BoundingBox(
                        min(left.x1, box.x1), min(left.y1, box.y1),
                        max(left.x2, box.x2), max(left.y2, box.y2),
                    )
                yield from drain(frame.width, frame.height, fill)

            yield frame, box, False
            left = None if observation.held else box

        if last_frame is not None:
            yield from drain(last_frame.width, last_frame.height, None)
