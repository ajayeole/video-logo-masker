import json
import os
import shutil
import subprocess
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path

import pytest

from video_logo_masker.cli.commands import main
from video_logo_masker.core.exceptions import VideoError
from video_logo_masker.core.models import VideoFrame

av = pytest.importorskip("av", reason="Install the media extra for CPU video integration")

from video_logo_masker.video.audio import decoded_audio_hashes
from video_logo_masker.video.decoder import PyAVVideoReader
from video_logo_masker.video.metadata import probe_video
from video_logo_masker.video.roundtrip import round_trip
from video_logo_masker.video.synthetic import generate_synthetic
from video_logo_masker.video.validation import validate_output

pytestmark = [
    pytest.mark.cpu_integration,
    pytest.mark.skipif(
        not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")),
        reason="CPU video integration requires FFmpeg and ffprobe",
    ),
]


def _read(path: Path) -> list[VideoFrame]:
    reader = PyAVVideoReader()
    reader.open(path)
    try:
        result = []
        while (frame := reader.read_next()) is not None:
            result.append(frame)
        assert reader.read_next() is None
        return result
    finally:
        reader.close()


def _ffmpeg(*args: str) -> None:
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-xerror", *args],
        check=True, capture_output=True, text=True,
    )


@pytest.mark.parametrize(
    ("vfr", "audio", "delay", "size"),
    [
        (False, False, 0, (96, 64)),
        (False, True, 0, (128, 96)),
        (True, True, 125, (81, 65)),
        (True, False, 0, (96, 64)),
    ],
)
def test_synthetic_rgb_round_trip(tmp_path, vfr, audio, delay, size):
    src, out = tmp_path / "source.mp4", tmp_path / "result.mp4"
    width, height = size
    labels = generate_synthetic(
        src, width=width, height=height, vfr=vfr, audio=audio, audio_delay_ms=delay
    )
    metadata = round_trip(src, out, tolerance=Fraction(0))
    assert (metadata.width, metadata.height, metadata.codec) == (width, height, "h264")
    assert metadata.frame_count == len(labels) == 16
    assert bool(metadata.audio_streams) is audio
    assert metadata.duration == Fraction(sum(label.timestamp.duration for label in labels), 1000)
    if delay:
        assert metadata.audio_streams[0].start_time > 0
    if audio:
        assert decoded_audio_hashes(out) == decoded_audio_hashes(src)

    frames = _read(out)
    assert [frame.index for frame in frames] == list(range(16))
    assert [frame.timestamp.seconds for frame in frames] == [label.timestamp.seconds for label in labels]
    logo = labels[0].logos[0].bbox
    pixel = ((logo.y1 + 2) * width + logo.x1 + 2) * 3
    red, green, blue = frames[0].pixels[pixel:pixel + 3]
    assert red > max(green, blue) + 100
    assert labels[0].logos[1].bbox.x1 < labels[-1].logos[1].bbox.x1
    assert "intermittent" in {logo.name for logo in labels[4].logos}
    assert "intermittent" not in {logo.name for logo in labels[8].logos}
    assert labels[-1].logos[-1].bbox.x2 == width
    assert labels[-1].logos[-1].bbox.y2 == height
    assert not list(tmp_path.glob(".logo-*"))


def test_reordered_source_preserves_positive_start_geometry_and_multiple_audio_tracks(tmp_path):
    source, rotated, output = (tmp_path / name for name in ("original.mp4", "rotated.mp4", "out.mp4"))
    _ffmpeg(
        "-f", "lavfi", "-i", "testsrc2=size=96x64:rate=30000/1001:duration=0.64",
        "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=48000:duration=0.64",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.64",
        "-map", "0:v:0", "-map", "1:a:0", "-map", "2:a:0", "-vf", "setsar=4/3",
        "-c:v", "libx264", "-bf", "2", "-c:a", "aac", "-output_ts_offset", "0.191", str(source),
    )
    with av.open(str(source)) as initial, av.open(
        str(rotated), "w", options={"avoid_negative_ts": "disabled"}
    ) as target:
        streams = [target.add_stream_from_template(stream) for stream in initial.streams]
        streams[0].set_display_rotation(90)
        for packet in initial.demux():
            if packet.dts is not None:
                packet.stream = streams[packet.stream.index]
                target.mux(packet)

    metadata = round_trip(rotated, output)
    result = probe_video(output)
    assert metadata.start_time > 0
    assert metadata.sample_aspect_ratio == result.sample_aspect_ratio == Fraction(4, 3)
    assert metadata.display_matrix is not None
    assert result.display_matrix == metadata.display_matrix
    assert len(result.audio_streams) == 2
    assert decoded_audio_hashes(rotated) == decoded_audio_hashes(output)


def test_validation_rejects_wrong_pts_and_missing_audio(tmp_path):
    timed, constant, silent = (tmp_path / name for name in ("vfr.mp4", "cfr.mp4", "silent.mp4"))
    generate_synthetic(timed, vfr=True, audio=True)
    generate_synthetic(constant, audio=True)
    generate_synthetic(silent, vfr=True)

    source = probe_video(timed)
    assert "Output PTS differs" in validate_output(source, constant).errors[0]
    assert "audio stream count differs" in validate_output(source, silent).errors[0]


def test_validation_rejects_interior_audio_drift(tmp_path):
    source, shifted = tmp_path / "source.mp4", tmp_path / "shifted.mp4"
    generate_synthetic(source, audio=True)
    count = 0
    with av.open(str(source)) as initial, av.open(
        str(shifted), "w", options={"avoid_negative_ts": "disabled"}
    ) as target:
        streams = [target.add_stream_from_template(stream) for stream in initial.streams]
        for packet in initial.demux():
            if packet.dts is None:
                continue
            if packet.stream.type == "audio":
                count += 1
                if count == 8:
                    packet.pts += 480
                    packet.dts += 480
            packet.stream = streams[packet.stream.index]
            target.mux(packet)

    report = validate_output(probe_video(source), shifted)
    assert "packet timing differs" in report.errors[0]


def test_truncated_input_never_publishes(tmp_path):
    source, truncated, out = (tmp_path / name for name in ("source.mp4", "broken.mp4", "out.mp4"))
    generate_synthetic(source, audio=True)
    contents = source.read_bytes()
    truncated.write_bytes(contents[: len(contents) * 3 // 4])

    with pytest.raises(VideoError, match="probe|Corrupt|decode|audio streams"):
        round_trip(truncated, out)
    assert not out.exists()
    assert not list(tmp_path.glob(".logo-*"))


def test_audio_without_video_is_rejected(tmp_path):
    source = tmp_path / "audio.mp4"
    _ffmpeg("-f", "lavfi", "-i", "sine=duration=0.3", "-c:a", "aac", str(source))
    with pytest.raises(VideoError, match="No video stream"):
        probe_video(source)


def test_round_trip_never_replaces_source_aliases(tmp_path):
    source = tmp_path / "source.mp4"
    generate_synthetic(source)
    original = source.read_bytes()
    hard_link = tmp_path / "same-inode.mp4"
    symlink = tmp_path / "symlink.mp4"
    broken_link = tmp_path / "broken-link.mp4"
    os.link(source, hard_link)
    symlink.symlink_to(source)
    broken_link.symlink_to(tmp_path / "missing.mp4")

    for existing in (source, hard_link, symlink, broken_link):
        with pytest.raises(VideoError, match="Output already exists"):
            round_trip(source, existing)
    assert source.read_bytes() == original
    assert broken_link.is_symlink()


def test_media_cli_exposes_generation_probe_and_round_trip(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("VIDEO_LOGO_MASKER_CONFIG", raising=False)
    monkeypatch.setenv("VIDEO_LOGO_MASKER_PROFILE", "development")
    source, out = tmp_path / "source.mp4", tmp_path / "out.mp4"
    assert main(["generate-synthetic", "--vfr", "--output", str(source)]) == 0
    labels = json.loads(capsys.readouterr().out)
    assert len(labels["frames"]) == 16
    assert main(["video-info", "--input", str(source)]) == 0
    assert json.loads(capsys.readouterr().out)["duration"] == "4/5"
    assert main(["video-round-trip", "--input", str(source), "--output", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["validated"] is True


def test_mock_process_covers_every_annotated_frame_and_preserves_vfr_audio(
    tmp_path, monkeypatch, capsys
):
    np = pytest.importorskip("numpy")
    monkeypatch.delenv("VIDEO_LOGO_MASKER_CONFIG", raising=False)
    source, out = tmp_path / "source.mp4", tmp_path / "masked.mp4"
    labels, debug = tmp_path / "labels.json", tmp_path / "debug"
    config = tmp_path / "config.yaml"
    config.write_text("masking: {padding_pixels: 0}\nvideo: {validation_tolerance_ms: 0}\n")

    assert main([
        "--profile", "development", "generate-synthetic", "--output", str(source),
        "--vfr", "--audio", "--audio-delay-ms", "125",
    ]) == 0
    generated = json.loads(capsys.readouterr().out)
    labels.write_text(json.dumps(generated), encoding="utf-8")
    assert main([
        "--profile", "development", "--config", str(config), "process", "--input", str(source),
        "--output", str(out), "--detections", str(labels), "--debug-dir", str(debug),
        "--debug-every", "5",
    ]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report == {
        "output": str(out), "detector": "mock", "frames_processed": 16,
        "detections": 42, "validated": True,
    }

    masked_frames = _read(out)
    original_frames = _read(source)
    for masked, original, annotation in zip(masked_frames, original_frames, generated["frames"], strict=True):
        assert masked.timestamp.seconds == original.timestamp.seconds
        rgb = np.frombuffer(masked.pixels, dtype=np.uint8).reshape(masked.height, masked.width, 3)
        white = (rgb >= 235).all(axis=2)
        expected = np.zeros_like(white)
        for item in annotation["logos"]:
            box = item["bbox"]
            rows, cols = slice(box["y1"], box["y2"]), slice(box["x1"], box["x2"])
            assert white[rows, cols].mean() >= 0.98
            expected[rows, cols] = True
        assert not (white & ~expected).any()

    assert decoded_audio_hashes(out) == decoded_audio_hashes(source)
    assert [path.name for path in sorted(debug.glob("*.png"))] == [
        f"frame-{index:08d}.png" for index in (0, 5, 10, 15)
    ]
    with av.open(str(debug / "frame-00000000.png")) as image:
        overlay = next(image.decode(video=0)).to_ndarray(format="rgb24")
    assert tuple(overlay[2, 2]) == (255, 255, 0)
    assert tuple(overlay[5, 5]) != (255, 255, 255)


@pytest.mark.parametrize(
    ("mismatch", "message"),
    [
        ("short", "Missing mock detections"),
        ("long", "Expected annotations for 16 frames, found 17"),
        ("timestamp", "Mock detection timestamp does not match"),
    ],
)
def test_mismatched_mock_input_never_publishes(tmp_path, monkeypatch, capsys, mismatch, message):
    pytest.importorskip("numpy")
    monkeypatch.delenv("VIDEO_LOGO_MASKER_CONFIG", raising=False)
    src, out = tmp_path / "source.mp4", tmp_path / "masked.mp4"
    frames = [asdict(item) for item in generate_synthetic(src)]
    if mismatch == "short":
        frames.pop()
    elif mismatch == "long":
        frames.append({
            "frame_index": 16, "timestamp": {"pts": 640, "time_base": "1/1000"}, "logos": [],
        })
    else:
        frames[4]["timestamp"]["pts"] += 1
    manifest = tmp_path / "annotations.json"
    manifest.write_text(json.dumps({"frames": frames}, default=str), encoding="utf-8")

    assert main([
        "--profile", "development", "process", "--input", str(src), "--output", str(out),
        "--detections", str(manifest),
    ]) == 1
    assert message in capsys.readouterr().err
    assert not out.exists()
    assert not list(tmp_path.glob(".logo-*"))


def test_tracking_covers_moving_logo_between_detector_calls(tmp_path, monkeypatch, capsys):
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    monkeypatch.delenv("VIDEO_LOGO_MASKER_CONFIG", raising=False)
    source, output = tmp_path / "source.mp4", tmp_path / "tracked.mp4"
    manifest, debug = tmp_path / "annotations.json", tmp_path / "debug"
    labels = generate_synthetic(source, vfr=True, audio=True, audio_delay_ms=125)
    manifest.write_text(json.dumps({"frames": [asdict(item) for item in labels]}, default=str))
    assert main([
        "--profile", "development", "process", "--input", str(source),
        "--output", str(output), "--detections", str(manifest), "--tracking",
        "--debug-dir", str(debug), "--debug-every", "1",
    ]) == 0
    report = json.loads(capsys.readouterr().out)
    assert 1 < report["tracking"]["detector_calls"] < len(labels)
    assert report["tracking"]["emergency_redetections"] >= 1
    assert report["validated"] is True
    for frame, label in zip(_read(output), labels, strict=True):
        assert frame.timestamp.seconds == label.timestamp.seconds
        rgb = np.frombuffer(frame.pixels, dtype=np.uint8).reshape(frame.height, frame.width, 3)
        for logo in label.logos:
            if logo.name == "intermittent":
                continue
            box = logo.bbox
            assert (rgb[box.y1:box.y2, box.x1:box.x2] >= 235).all(axis=2).mean() >= 0.98
    assert decoded_audio_hashes(output) == decoded_audio_hashes(source)

    tracked_only = 0
    for path in sorted(debug.glob("*.png")):
        with av.open(str(path)) as image:
            overlay = next(image.decode(video=0)).to_ndarray(format="rgb24")
        cyan = (overlay == (0, 255, 255)).all(axis=2).any()
        yellow = (overlay == (255, 255, 0)).all(axis=2).any()
        tracked_only += int(cyan and not yellow)
    assert tracked_only == len(labels) - report["tracking"]["detector_calls"]


def test_batch_cli_isolates_corruption_and_retries_repaired_input(tmp_path, monkeypatch, capsys):
    pytest.importorskip("numpy")
    monkeypatch.delenv("VIDEO_LOGO_MASKER_CONFIG", raising=False)
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    target = tmp_path / "outputs"
    video, broken = inputs / "b-valid.mp4", inputs / "a-broken.mp4"
    annotations = generate_synthetic(video, vfr=True, audio=True, audio_delay_ms=125)
    broken.write_bytes(b"bad MP4")
    for path in (video, broken):
        path.with_suffix(".json").write_text(json.dumps(
            {"frames": [asdict(item) for item in annotations]}, default=str,
        ))
    db = ["--profile", "development", "--db", str(tmp_path / "jobs.sqlite3")]
    scan = ["batch", "--input-dir", str(inputs), "--output-dir", str(target)]

    assert main([*db, *scan]) == 1
    stdout, stderr = capsys.readouterr()
    report = json.loads(stdout)
    bad, good = report["jobs"]
    assert bad["status"] == "FAILED" and bad["error"]["stage"] == "VALIDATING"
    assert good["status"] == "COMPLETED"
    assert good["progress"] == {"frames_processed": 16, "total_frames": 16, "percent": 100.0}
    assert all(phase in stderr for phase in ("PROCESSING", "ENCODING", "VALIDATING_OUTPUT"))
    assert decoded_audio_hashes(Path(good["output_path"])) == decoded_audio_hashes(video)
    assert not Path(bad["output_path"]).exists()

    assert main([*db, *scan, "--enqueue-only"]) == 0
    duplicate = json.loads(capsys.readouterr().out)
    assert duplicate["enqueued"] == []
    assert len(duplicate["skipped"]) == 2
    repaired = tmp_path / "repaired.mp4"
    shutil.copyfile(video, repaired)
    repaired.replace(broken)
    assert main([*db, "retry", "--job-id", bad["id"]]) == 0
    assert json.loads(capsys.readouterr().out)["job"]["status"] == "PENDING"
    assert main([*db, "batch-run"]) == 0
    assert json.loads(capsys.readouterr().out)["jobs"][0]["status"] == "COMPLETED"
    assert main([*db, "status", "--job-id", bad["id"]]) == 0
    history = json.loads(capsys.readouterr().out)
    assert [item["status"] for item in history["attempts"]] == ["FAILED", "COMPLETED"]
    assert Path(bad["output_path"]).is_file()
    assert not list(target.glob(".logo-job-*"))


def test_mask_evaluation_measures_gaps_with_vfr_durations(tmp_path, monkeypatch, capsys):
    pytest.importorskip("numpy")
    monkeypatch.delenv("VIDEO_LOGO_MASKER_CONFIG", raising=False)
    source, masked = tmp_path / "source.mp4", tmp_path / "masked.mp4"
    labels = [asdict(item) for item in generate_synthetic(source, vfr=True)]
    original = tmp_path / "ground-truth.json"
    original.write_text(json.dumps({"frames": labels}, default=str))
    for i in (2, 3):
        labels[i]["logos"] = [item for item in labels[i]["logos"] if item["name"] != "moving"]
    predictions = tmp_path / "predictions.json"
    predictions.write_text(json.dumps({"frames": labels}, default=str))
    assert main([
        "--profile", "development", "process", "--input", str(source),
        "--output", str(masked), "--detections", str(predictions),
    ]) == 0
    capsys.readouterr()
    destination = tmp_path / "coverage.json"
    assert main([
        "evaluate-masks", "--source", str(source), "--video", str(masked),
        "--annotations", str(original), "--report", str(destination), "--timing-tolerance-ms", "0",
    ]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["frames_evaluated"] == 16
    assert report["logo_observations"] == 42
    assert report["observations_below_target"] == 2
    assert report["timelines"]["moving"]["longest_gap_frames"] == 2
    assert report["timelines"]["moving"]["longest_gap_seconds"] == pytest.approx(0.1)
    assert report["excess_mask_fraction"] > 0
    complete = json.loads(destination.read_text())
    assert len(complete["frames"]) == 16
    assert complete["frames"][2]["duration_seconds"] == "1/50"


def test_optional_recovery_uses_only_recent_detector_prompts(tmp_path, monkeypatch):
    from video_logo_masker.config.settings import TrackingSettings
    from video_logo_masker.core.models import LogoDetection
    from video_logo_masker.masking.rectangle import WhiteRectangleMasker
    from video_logo_masker.pipeline.single_video import process_video
    from video_logo_masker.tracking.tracker import OpticalFlowTracker

    source, output = tmp_path / "recovery-source.mp4", tmp_path / "recovery-output.mp4"
    annotations = generate_synthetic(source, vfr=True, audio=True)
    box = annotations[0].logos[0].bbox
    monkeypatch.setattr("video_logo_masker.tracking.tracker.estimate_motion", lambda *args: None)

    class Detector:
        def detect(self, frame):
            return [LogoDetection(frame.index, box, 1.0)] if frame.index in (0, 4) else []

    class Segmenter:
        def __init__(self):
            self.calls = []
            self.video = None

        def initialize_video(self, metadata):
            self.video = metadata.path

        def refine_bbox(self, frame, bbox):
            assert self.video == source and bbox == box
            self.calls.append(frame.index)
            return bbox

        def reset(self):
            self.video = None

    options = TrackingSettings(fixed_interval=1, scene_threshold=1.0)
    segmenter = Segmenter()
    metrics = process_video(
        source, output, detector=Detector(), masker=WhiteRectangleMasker(0),
        tracker=OpticalFlowTracker(options), tracking_settings=options, segmenter=segmenter,
        segmentation_max_gap=2, tolerance=Fraction(0),
    )
    assert segmenter.calls == [1, 2, 5, 6]
    assert segmenter.video is None
    assert metrics.segmentation_recoveries == metrics.segmentation_attempts == 4
    assert decoded_audio_hashes(output) == decoded_audio_hashes(source)
