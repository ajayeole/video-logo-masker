"""Exercise source-grouped training clips and their media timing."""

import json
import shutil
from fractions import Fraction

import pytest

from video_logo_masker.core.exceptions import ConfigurationError, VideoError
from video_logo_masker.core.models import VideoFrame, VideoMetadata, VideoTimestamp
from video_logo_masker.training.clips import prepare_training_clips

pytest.importorskip("av")
pytest.importorskip("numpy")
pytest.importorskip("cv2")

from video_logo_masker.video.encoder import PyAVVideoWriter

pytestmark = [
    pytest.mark.cpu_integration,
    pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
                       reason="Training clips require FFmpeg and ffprobe"),
]


def _vfr_source(path, *, long=False):
    writer = PyAVVideoWriter()
    writer.open(path, VideoMetadata(path, 64, 48, 0, Fraction(1, 1000),
                                    average_frame_rate=Fraction(25)))
    pts = 42
    try:
        for index in range(128 if long else 48):
            duration = ((700, 1300) if long else (40, 65, 80, 50))[index % (2 if long else 4)]
            writer.write_frame(VideoFrame(
                index, 64, 48, VideoTimestamp(pts, Fraction(1, 1000), duration),
                bytes((index % 255, 30, 90)) * (64 * 48),
            ))
            pts += duration
        writer.close()
    finally:
        writer.abort()


def test_short_vfr_source_stays_whole_and_keeps_source_group(tmp_path):
    source, output = tmp_path / "long.mp4", tmp_path / "prepared"
    _vfr_source(source)
    original = source.read_bytes()
    result = prepare_training_clips([source], output, chunk_seconds=45, frame_every_seconds=1)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    images = json.loads((output / "sources.json").read_text(encoding="utf-8"))
    assert result["clips"] == 1
    assert result["unlabeled_images"] == 3
    assert manifest["sources"][0]["chunked"] is False
    assert manifest["clips"][0]["audio"] == "retained_original"
    assert len({clip["source_video"] for clip in manifest["clips"]}) == 1
    assert {image["source_video"] for image in images.values()} == {
        manifest["sources"][0]["source_video"]
    }
    assert sum(clip["frame_count"] for clip in manifest["clips"]) == 48
    assert all((output / clip["path"]).is_file() for clip in manifest["clips"])
    assert source.read_bytes() == original
    with pytest.raises(ConfigurationError, match="already exists"):
        prepare_training_clips([source], output)


def test_long_vfr_source_splits_into_near_even_clips(tmp_path):
    source, output = tmp_path / "long.mp4", tmp_path / "prepared"
    _vfr_source(source, long=True)
    result = prepare_training_clips([source], output, frame_every_seconds=5)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert result["clips"] == 3
    assert manifest["sources"][0]["chunked"] is True
    assert len({clip["source_video"] for clip in manifest["clips"]}) == 1
    assert all(40 <= float(Fraction(clip["source_end_seconds"]) - Fraction(clip["source_start_seconds"])) <= 50
               for clip in manifest["clips"])
    assert sum(clip["frame_count"] for clip in manifest["clips"]) == 128
    assert all(clip["audio"] == "omitted_for_visual_training" for clip in manifest["clips"])


def test_corrupt_source_leaves_no_training_bundle(tmp_path):
    source, output = tmp_path / "broken.mp4", tmp_path / "prepared"
    source.write_bytes(b"not a video")
    with pytest.raises(VideoError):
        prepare_training_clips([source], output)
    assert not output.exists()
