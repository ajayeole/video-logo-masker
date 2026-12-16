"""Real CPU media checks for each enabled container."""

import shutil
import subprocess
from fractions import Fraction

import pytest

from video_logo_masker.core.exceptions import VideoError
from video_logo_masker.video.metadata import probe_video
from video_logo_masker.video.roundtrip import round_trip
from video_logo_masker.video.synthetic import generate_synthetic


def _ffmpeg(*args):
    executable = shutil.which("ffmpeg")
    if executable is None:
        pytest.skip("ffmpeg is unavailable")
    subprocess.run([executable, "-nostdin", "-v", "fatal", "-xerror", "-y", *args],
                   check=True, capture_output=True)


@pytest.mark.parametrize("extension", ("mp4", "mov", "mkv", "webm"))
@pytest.mark.parametrize("audio", (False, True))
def test_vfr_container_roundtrip_with_and_without_audio(tmp_path, extension, audio):
    source = tmp_path / f"source.{extension}"
    output = tmp_path / f"output.{extension}"
    if extension == "webm":
        command = ["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=25:duration=1"]
        if audio:
            command += ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1"]
        command += ["-vf", "select='not(eq(mod(n,3),2))'",
                    "-fps_mode:v", "passthrough", "-enc_time_base:v", "1/1000",
                    "-c:v", "libvpx-vp9", "-deadline", "realtime", "-cpu-used", "5",
                    "-b:v", "0", "-crf", "30", "-lag-in-frames", "0", "-auto-alt-ref", "0"]
        if audio:
            command += ["-c:a", "libopus"]
        _ffmpeg(*command, str(source))
    else:
        original = tmp_path / "original.mp4"
        generate_synthetic(original, width=128, height=96, vfr=True, audio=audio)
        if extension == "mp4":
            source = original
        else:
            _ffmpeg("-i", str(original), "-map", "0:v:0", "-map", "0:a?",
                    "-c", "copy", str(source))
    metadata = round_trip(source, output, tolerance=Fraction(1, 200))
    result = probe_video(output)
    assert (result.width, result.height) == (metadata.width, metadata.height)
    assert len(result.audio_streams) == len(metadata.audio_streams) == int(audio)
    assert output.is_file()


@pytest.mark.parametrize("extension", ("mp4", "mov", "mkv", "webm"))
def test_corrupt_input_cannot_publish(extension, tmp_path):
    source = tmp_path / f"broken.{extension}"
    output = tmp_path / f"output.{extension}"
    source.write_bytes(b"not a media container")
    with pytest.raises(VideoError):
        round_trip(source, output)
    assert not output.exists()


def test_incompatible_audio_is_converted_only_for_output_container(tmp_path):
    original = tmp_path / "original.mp4"
    source, output = tmp_path / "source.mkv", tmp_path / "output.mkv"
    generate_synthetic(original, width=128, height=96, vfr=True, audio=True)
    _ffmpeg("-i", str(original), "-map", "0:v:0", "-map", "0:a:0",
            "-c:v", "copy", "-c:a", "pcm_s24le", str(source))
    assert probe_video(source).audio_streams[0].codec == "pcm_s24le"
    round_trip(source, output)
    assert probe_video(output).audio_streams[0].codec == "aac"


def test_mixed_audio_streams_copy_compatible_track_only(tmp_path):
    original = tmp_path / "original.mp4"
    source, output = tmp_path / "source.mkv", tmp_path / "output.mkv"
    generate_synthetic(original, width=128, height=96, vfr=True, audio=True)
    _ffmpeg("-i", str(original), "-map", "0:v:0", "-map", "0:a:0", "-map", "0:a:0",
            "-c:v", "copy", "-c:a:0", "copy", "-c:a:1", "pcm_s24le", str(source))
    assert tuple(item.codec for item in probe_video(source).audio_streams) == ("aac", "pcm_s24le")
    round_trip(source, output)
    assert tuple(item.codec for item in probe_video(output).audio_streams) == ("aac", "aac")


def test_actual_container_is_probed_instead_of_trusting_suffix(tmp_path):
    original = tmp_path / "original.mp4"
    misleading = tmp_path / "misleading.webm"
    generate_synthetic(original, width=128, height=96)
    misleading.write_bytes(original.read_bytes())
    with pytest.raises(VideoError, match="does not match"):
        probe_video(misleading)
