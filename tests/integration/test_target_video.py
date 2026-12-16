"""Verify real reference matching and decoded single-target masks on annotated timelines."""

import json
import shutil
import subprocess
from dataclasses import asdict
from fractions import Fraction

import pytest

from video_logo_masker.cli.commands import main
from video_logo_masker.core.models import (
    BoundingBox,
    VideoFrame,
    VideoMetadata,
    VideoTimestamp,
)

pytest.importorskip("av", reason="Install the media extra for video integration")
np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2", reason="Install OpenCV for reference matching")

from video_logo_masker.detection.reference import ReferenceMatch
from video_logo_masker.tracking.lifecycle import LogoLifecycle, LogoState
from video_logo_masker.training.mask_quality import evaluate_masks
from video_logo_masker.video.audio import decoded_audio_hashes
from video_logo_masker.video.decoder import PyAVVideoReader
from video_logo_masker.video.encoder import PyAVVideoWriter
from video_logo_masker.video.metadata import probe_video

pytestmark = [
    pytest.mark.cpu_integration,
    pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
                       reason="Video integration requires FFmpeg and ffprobe"),
]

TIME_BASE = Fraction(1, 1000)


def _rgb_frames(path):
    reader = PyAVVideoReader()
    reader.open(path)
    try:
        while (frame := reader.read_next()) is not None:
            yield frame.timestamp.seconds, np.frombuffer(frame.pixels, np.uint8).reshape(
                frame.height, frame.width, 3,
            )
    finally:
        reader.close()


def _reference(path, transparent):
    values = np.random.default_rng(7).integers(30, 225, (6, 8), dtype=np.uint8)
    logo = cv2.resize(values, (32, 24), interpolation=cv2.INTER_NEAREST)
    opacity = np.full(logo.shape, 255, dtype=np.uint8)
    if transparent:
        opacity[6:18, 8:24] = 0
        opacity[:, 16:] //= 2
    rgba = np.dstack((logo, logo, logo, opacity))
    assert cv2.imwrite(str(path), rgba)
    return logo, opacity


def _source(path, size, timeline, logo, opacity, *, vfr=False, changed_background=False, two_targets=False,
            absent_texture=None):
    width, height = size
    writer = PyAVVideoWriter()
    writer.open(path, VideoMetadata(path, width, height, 0, TIME_BASE, average_frame_rate=Fraction(25)))
    pts = 0
    try:
        for index, item in enumerate(timeline):
            base = 50 + (index * 4) % 28
            if changed_background:
                base = (18, 75, 145, 228)[index % 4]
            pixels = np.full((height, width), base, dtype=np.uint8)
            offset = 13 * (index % 7) - 40 if changed_background else 0
            # A differently patterned decoy is unrelated to the reference.
            pixels[height // 2 - 8:height // 2 + 8,
                   width // 2 - 12 + offset:width // 2 + 12 + offset:2] = 170
            if item is None and absent_texture is not None:
                x, y, w, h = absent_texture
                pixels[y:y + h, x:x + w] = 255 - cv2.resize(logo, (w, h), interpolation=cv2.INTER_LINEAR)
            if item is not None:
                x, y, w, h, fade = item
                mark = cv2.resize(logo, (w, h), interpolation=cv2.INTER_LINEAR)
                alpha = cv2.resize(opacity, (w, h), interpolation=cv2.INTER_LINEAR) / 255 * fade
                composed = np.rint((1 - alpha) * base + alpha * mark)
                box = BoundingBox(x, y, x + w, y + h).clipped(width, height)
                assert box is not None
                pixels[box.y1:box.y2, box.x1:box.x2] = composed[
                    box.y1 - y:box.y2 - y, box.x1 - x:box.x2 - x,
                ]
                if two_targets:
                    pixels[height - y - h:height - y, width - x - w:width - x] = composed
            duration = (40, 60, 30, 50)[index % 4] if vfr else 40
            rgb = np.repeat(pixels[:, :, None], 3, axis=2)
            writer.write_frame(VideoFrame(index, width, height, VideoTimestamp(pts, TIME_BASE, duration),
                                          rgb.tobytes()))
            pts += duration
        writer.close()
    finally:
        writer.abort()


def _masks(output, timeline):
    for (_, pixels), item in zip(_rgb_frames(output), timeline, strict=True):
        white = (pixels >= 235).all(axis=2)
        if item is None:
            assert not white.any()
        else:
            x, y, w, h, _ = item
            assert white[max(0, y):y + h, max(0, x):x + w].mean() >= 0.98
            expected = np.zeros_like(white)
            expected[max(0, y - 7):y + h + 7, max(0, x - 7):x + w + 7] = True
            assert not np.any(white & ~expected)


@pytest.mark.parametrize("mask_type", ("solid", "blur", "pixelize"))
def test_manual_mask_modes_preserve_media_timing(tmp_path, capsys, mask_type):
    source, output = tmp_path / "source.mp4", tmp_path / f"{mask_type}.mp4"
    logo, opacity = _reference(tmp_path / "target.png", transparent=False)
    _source(source, (160, 112), [(12, 10, 32, 24, 1.0)] * 4, logo, opacity, vfr=True)
    assert main([
        "process-target", "--input", str(source), "--output", str(output),
        "--box", "12", "10", "44", "34", "--color", "#fa320a", "--mask-type", mask_type,
    ]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["validated"]
    assert report["selection"]["box"] == {"x1": 12, "y1": 10, "x2": 44, "y2": 34}
    assert report["selection"]["description"] == "User-supplied rectangle"
    assert [pts for pts, _ in _rgb_frames(output)] == [pts for pts, _ in _rgb_frames(source)]
    original = list(_rgb_frames(source))[0][1]
    result = list(_rgb_frames(output))[0][1]
    assert np.max(np.abs(result[50:60, 50:60].astype(int) - original[50:60, 50:60].astype(int))) < 12
    if mask_type == "solid":
        assert np.mean(np.abs(result[16:28, 18:38].astype(int) - (250, 50, 10))) < 12
    else:
        assert np.mean(np.abs(result[12:30, 14:42].astype(int) - original[12:30, 14:42].astype(int))) > 2


@pytest.mark.parametrize(("width", "height", "corner"), [
    (160, 112, (0, 0)), (192, 120, (1, 0)), (180, 130, (0, 1)), (220, 160, (1, 1)),
])
def test_static_target_in_each_corner(tmp_path, capsys, width, height, corner):
    src, ref, out = (tmp_path / name for name in ("source.mp4", "target.png", "masked.mp4"))
    w, h = (32, 24) if corner[0] == 0 else (40, 30)
    timeline = [(corner[0] * (width - w), corner[1] * (height - h), w, h, 1.0)] * 5
    _source(src, (width, height), timeline, *_reference(ref, transparent=False))
    assert main(["process-target", "--input", str(src), "--output", str(out), "--reference", str(ref),
                 "--scale-range", "1", "1.25", "--scale-steps", "2"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["masked_frames"] == 5
    assert report["state_frames"] == {"entering": 2, "settled": 3}
    _masks(out, timeline)


def test_reference_lifecycle_tracks_scale_fades_and_reappearance_with_vfr(tmp_path, capsys):
    source, with_audio, ref, output = (
        tmp_path / name for name in ("silent.mp4", "source.mp4", "target.png", "masked.mp4")
    )
    hold = (31, 19, 32, 24, 0.75)
    timeline = [
        None, (15, 13, 24, 18, 0.6), (22, 16, 28, 21, 0.75), hold, hold, hold,
        (35, 19, 28, 21, 0.6), (39, 19, 24, 18, 0.5), None, None, None,
        (126, 68, 32, 24, 0.5), (126, 68, 32, 24, 0.75), (126, 68, 32, 24, 0.6), None, None,
    ]
    _source(source, (192, 120), timeline, *_reference(ref, transparent=True), vfr=True)
    subprocess.run([
        "ffmpeg", "-v", "error", "-xerror", "-i", str(source), "-itsoffset", "0.10",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=0.6", "-c:v", "copy", "-c:a", "aac",
        "-map", "0:v", "-map", "1:a", "-movflags", "use_metadata_tags",
        "-metadata", "location=+12.34+056.78/", "-metadata", "comment=private metadata",
        "-metadata:s:a:0", "language=eng", str(with_audio),
    ], check=True)
    assert main([
        "process-target", "--input", str(with_audio), "--output", str(output), "--reference", str(ref),
        "--global-every", "1", "--confidence", "0.75", "--samples", "4",
    ]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["target_found"] and report["validated"]
    assert report["global_searches"] and report["local_searches"]
    assert report["samples_checked"] >= 4
    assert set(report["state_frames"]) == {state.value for state in LogoState}
    assert report["frames_processed"] == len(timeline)
    assert report["masked_frames"] == sum(item is not None for item in timeline)
    _masks(output, timeline)
    assert [pts for pts, _ in _rgb_frames(output)] == [pts for pts, _ in _rgb_frames(with_audio)]
    assert decoded_audio_hashes(output) == decoded_audio_hashes(with_audio)
    audio = probe_video(output).audio_streams[0]
    assert audio.start_time > 0 and audio.language == "eng"
    manifest = tmp_path / "timeline.json"
    frames = []
    for index, ((pts, _), item) in enumerate(zip(_rgb_frames(with_audio), timeline, strict=True)):
        logos = []
        if item is not None:
            x, y, w, h, _ = item
            logos.append({"name": "target", "bbox": asdict(BoundingBox(x, y, x + w, y + h))})
        frames.append({"frame_index": index, "timestamp": {"pts": pts.numerator,
                       "time_base": str(Fraction(1, pts.denominator))}, "logos": logos})
    manifest.write_text(json.dumps({"frames": frames}))
    quality = evaluate_masks(with_audio, output, manifest, tolerance=Fraction(0))
    assert quality["logo_observations"] == 10
    assert quality["observations_below_target"] == 0
    assert quality["timelines"]["target"]["longest_gap_seconds"] == 0
    assert quality["timelines"]["target"]["mean_overlap_centroid_jitter_px"] < 0.2
    assert all(row["added_white_pixels"] == 0 for row in quality["frames"] if not row["logos"])
    for path in (with_audio, output):
        info = subprocess.check_output(["ffprobe", "-v", "error", "-show_format", "-of", "json", str(path)])
        tags = json.loads(info)["format"]["tags"]
        assert ("location" in tags) is (path == with_audio)
        assert ("comment" in tags) is (path == with_audio)


def test_missing_reference_and_manual_visibility(tmp_path, capsys):
    src, ref, out, manual = (tmp_path / name for name in ("in.mp4", "target.png", "out.mp4", "manual.mp4"))
    _source(src, (120, 96), [None] * 4, *_reference(ref, transparent=False), vfr=True)
    args = ["process-target", "--input", str(src), "--output"]
    assert main([*args, str(out), "--reference", str(ref), "--samples", "2", "--global-every", "1"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert not report["target_found"] and report["masked_frames"] == 0
    assert report["samples_checked"] == 2  # Deduplicated across phases in this short VFR clip.
    _masks(out, [None] * 4)
    assert main([*args, str(manual), "--box", "-2", "0", "14", "20", "--visible", ".04", ".10"]) == 0
    assert json.loads(capsys.readouterr().out)["masked_frames"] == 1
    _masks(manual, [None, (0, 0, 14, 20, 1), None, None])


def test_target_mask_follows_a_clipped_exit(tmp_path, capsys):
    src, ref, out = (tmp_path / name for name in ("source.mp4", "target.png", "masked.mp4"))
    timeline = [(x, 20, 32, 24, 1.0) for x in (6, 6, 6, 2, -4, -7, -10)] + [None, None]
    _source(src, (160, 120), timeline, *_reference(ref, transparent=False))
    assert main(["process-target", "--input", str(src), "--output", str(out), "--reference", str(ref),
                 "--scale-range", "1", "1", "--samples", "3"]) == 0
    assert json.loads(capsys.readouterr().out)["masked_frames"] == 7
    _masks(out, timeline)


def test_stable_mask_bridges_low_contrast_but_keeps_long_and_unbounded_gaps(tmp_path, capsys):
    source, reference, output = (tmp_path / name for name in ("source.mp4", "target.png", "masked.mp4"))
    logo = (36, 18, 40, 28, 1.0)
    faint = (36, 18, 40, 28, 0.015)
    moved = (90, 19, 40, 28, 1.0)
    timeline = ([None] * 2 + [logo] * 5 + [faint] * 3 + [logo] * 4 + [None] * 9
                + [logo] * 4 + [None] * 2 + [moved] * 4 + [None] * 3)
    _source(source, (240, 160), timeline, *_reference(reference, transparent=False), vfr=True)
    assert main([
        "process-target", "--input", str(source), "--output", str(output), "--reference", str(reference),
        "--scale-range", "1.25", "1.25", "--global-every", "1", "--bridge-gap-ms", "150",
    ]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["bridged_frames"] + report["visibility_held_frames"] == 3
    assert report["masked_frames"] == sum(item is not None for item in timeline)
    _masks(output, timeline)
    assert [pts for pts, _ in _rgb_frames(source)] == [pts for pts, _ in _rgb_frames(output)]


def test_automatic_target_from_video_masks_one_recurring_graphic(tmp_path, capsys):
    source, reference, output = (tmp_path / name for name in ("source.mp4", "fixture.png", "masked.mp4"))
    logo = (36, 18, 40, 28, 1.0)
    timeline = [None] * 4 + [logo] * 12 + [None] * 4 + [logo] * 12
    _source(source, (240, 160), timeline, *_reference(reference, transparent=False),
            changed_background=True, vfr=True)
    reference.unlink()  # The input MP4 is the only artifact available to the automatic path.
    assert main(["process-target", "--input", str(source), "--output", str(output)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["mode"] == "automatic" and report["validated"]
    assert report["discovery"]["supporting_frames"] >= 4
    assert report["selection"]["box"] == report["discovery"]["seed_box"]
    assert report["selection"]["supporting_frames"] == report["discovery"]["supporting_frames"]
    assert "Recurring edges" in report["selection"]["reason"]
    assert report["masked_frames"] == 24
    _masks(output, timeline)
    assert [pts for pts, _ in _rgb_frames(source)] == [pts for pts, _ in _rgb_frames(output)]


def test_faint_matching_edges_hold_the_mask_without_time_bridge(tmp_path, capsys):
    source, reference, output = (tmp_path / name for name in ("source.mp4", "target.png", "masked.mp4"))
    logo = (36, 18, 40, 28, 1.0)
    faint = (36, 18, 40, 28, 0.02)
    timeline = [logo] * 6 + [faint] * 3 + [None] * 4 + [logo] * 4
    _source(source, (240, 160), timeline, *_reference(reference, transparent=False), vfr=True)
    assert main([
        "process-target", "--input", str(source), "--output", str(output), "--reference", str(reference),
        "--scale-range", "1.25", "1.25", "--global-every", "1",
    ]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["visibility_held_frames"] == 3 and report["bridged_frames"] == 0
    _masks(output, timeline)


def test_wide_wordmark_replaces_weak_discovery_and_ends_with_the_overlay(tmp_path, capsys, monkeypatch):
    from video_logo_masker.detection import discovery

    source, output = (tmp_path / name for name in ("source.mp4", "masked.mp4"))
    glyphs = np.zeros((40, 400), np.uint8)
    cv2.putText(glyphs, "CHANNEL SPORTS", (2, 27), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 255, 2, cv2.LINE_AA)
    x, y, width, height = cv2.boundingRect(glyphs)
    alpha = glyphs[y:y + height, x:x + width]
    assert width / height > 5
    overlay = (650, 18, width, height, 1.0)
    timeline = [overlay] * 20 + [None] * 4
    _source(source, (1000, 560), timeline, np.full_like(alpha, 255), alpha, changed_background=True)
    weak_box = BoundingBox(430, 270, 460, 300)
    monkeypatch.setattr(discovery, "discover_target", lambda *args: discovery.DiscoveredTarget(
        weak_box, Fraction(), np.ones((30, 30), np.uint8), 24, 8,
    ))
    assert main(["process-target", "--input", str(source), "--output", str(output)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["discovery"]["strategy"] == "high-resolution-wordmark"
    assert report["masked_frames"] == 20
    for (_, pixels), item in zip(_rgb_frames(output), timeline, strict=True):
        white = (pixels >= 235).all(axis=2)
        assert not white[270:300, 430:460].any()
        logo_region = white[18:18 + height, 650:650 + width]
        if item is None:
            assert not logo_region.any()
        else:
            assert logo_region[alpha > 64].all()


def test_confirmed_disappearance_blocks_the_optional_bridge(tmp_path, capsys):
    source, reference, output = (tmp_path / name for name in ("source.mp4", "target.png", "masked.mp4"))
    logo = (36, 18, 40, 28, 1.0)
    timeline = [logo] * 6 + [None] * 4 + [logo] * 4
    _source(source, (240, 160), timeline, *_reference(reference, transparent=False), absent_texture=logo[:4])
    assert main([
        "process-target", "--input", str(source), "--output", str(output), "--reference", str(reference),
        "--scale-range", "1.25", "1.25", "--global-every", "1", "--bridge-gap-ms", "500",
    ]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["visibility_frames"]["confirmed_absent"] == 1
    assert report["bridged_frames"] == 0
    for ((_, before), (_, after), item) in zip(_rgb_frames(source), _rgb_frames(output), timeline, strict=True):
        white = (after[18:46, 36:76] >= 235).all(axis=2)
        if item is None:
            assert not np.any(white & ~(before[18:46, 36:76] >= 235).all(axis=2))
        else:
            assert white.mean() >= 0.98


@pytest.mark.parametrize("two_targets", [False, True])
def test_automatic_discovery_retries_a_small_logo_in_the_middle_of_an_edge(tmp_path, capsys, two_targets):
    source, fixture, output = (tmp_path / name for name in ("source.mp4", "fixture.png", "masked.mp4"))
    timeline = [(783, 32, 26, 20, 0.75)] * 16
    _source(source, (1600, 900), timeline, *_reference(fixture, transparent=False),
            changed_background=True, two_targets=two_targets)
    fixture.unlink()
    result = main(["process-target", "--input", str(source), "--output", str(output)])
    if two_targets:
        assert result == 1
        assert "Several persistent graphics found along the frame border" in capsys.readouterr().err
        assert not output.exists()
        return
    assert result == 0
    report = json.loads(capsys.readouterr().out)
    assert report["discovery"]["strategy"] == "high-resolution-border"
    assert report["masked_frames"] == len(timeline)
    _masks(output, timeline)


def test_corner_hint_discovers_a_faint_logo_and_excludes_the_opposite_corner(tmp_path, capsys):
    source, fixture, output, wrong = (
        tmp_path / name for name in ("source.mp4", "fixture.png", "masked.mp4", "wrong.mp4")
    )
    logo = (328, 224, 40, 28, 0.45)
    timeline = [logo] * 24
    _source(source, (400, 280), timeline, *_reference(fixture, transparent=False), changed_background=True)
    fixture.unlink()
    args = ["process-target", "--input", str(source), "--output"]
    options = ["--discovery-samples", "20"]
    assert main([*args, str(output), *options, "--search-region", "bottom-right"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["discovery"]["search_region"] == "bottom-right"
    assert report["masked_frames"] == len(timeline)
    _masks(output, timeline)
    assert main([*args, str(wrong), *options, "--search-region", "top-left"]) == 1
    assert "No persistent graphic found in the top-left corner" in capsys.readouterr().err
    assert not wrong.exists()


@pytest.mark.parametrize("two_targets", [False, True])
def test_automatic_target_abstains_on_missing_or_ambiguous_evidence(tmp_path, capsys, two_targets):
    source, reference, output = (tmp_path / name for name in ("source.mp4", "fixture.png", "masked.mp4"))
    timeline = [(36, 18, 40, 28, 1.0) if two_targets else None] * 24
    _source(source, (240, 160), timeline, *_reference(reference, transparent=False),
            changed_background=True, two_targets=two_targets)
    assert main(["process-target", "--input", str(source), "--output", str(output)]) == 1
    expected = "Several persistent screen graphics" if two_targets else "No persistent screen graphic"
    assert expected in capsys.readouterr().err
    assert not output.exists()
    assert not list(tmp_path.glob(".logo-*"))


def test_corrupt_source_and_invalid_manual_coordinates_do_not_publish(tmp_path):
    src, ref, out = (tmp_path / name for name in ("in.mp4", "target.png", "out.mp4"))
    src.write_bytes(b"invalid MP4")
    _reference(ref, transparent=False)
    args = ["process-target", "--input", str(src), "--output", str(out)]
    assert main([*args, "--reference", str(ref)]) == 1
    assert main([*args, "--box", "10", "10", "5", "20"]) == 1
    assert not out.exists()
    assert not list(tmp_path.glob(".logo-*"))


def test_single_miss_then_confirmation_does_not_reacquire_identity():
    lifecycle = LogoLifecycle()
    match = ReferenceMatch(BoundingBox(2, 4, 22, 16), 0.91)
    assert lifecycle.update(match) == LogoState.ENTERING
    lifecycle.update(match)
    assert lifecycle.update(match) == LogoState.SETTLED
    assert lifecycle.update(None) == LogoState.EXITING
    assert lifecycle.last == match
    assert lifecycle.update(match) == LogoState.EXITING
    assert lifecycle.update(None) == LogoState.EXITING
    assert lifecycle.update(None) == LogoState.ABSENT
    assert lifecycle.update(match) == LogoState.REAPPEARING
