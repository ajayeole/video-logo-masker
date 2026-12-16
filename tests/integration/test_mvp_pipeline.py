"""CPU integration test: synthetic videos in several containers -> scripted detector -> masked output w/ audio."""
import json
import shutil
import subprocess

import numpy as np
import pytest

pytestmark = pytest.mark.cpu_integration

if shutil.which("ffmpeg") is None:
    pytest.skip("ffmpeg not available", allow_module_level=True)
pytest.importorskip("cv2")

from video_logo_masker.mvp import media, pipeline  # noqa: E402
from video_logo_masker.mvp.detector import ScriptedDetector  # noqa: E402

BOX = (250, 20, 310, 50)  # logo box drawn by ffmpeg below


def make_video(path, seconds=3, fps=25, audio=True):
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size=320x240:rate={fps}:duration={seconds}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}"]
    vf = f"drawbox=x={BOX[0]}:y={BOX[1]}:w={BOX[2]-BOX[0]}:h={BOX[3]-BOX[1]}:color=red@0.8:t=fill"
    cmd += ["-vf", vf]
    ext = path.suffix
    if ext == ".webm":
        cmd += ["-c:v", "libvpx-vp9", "-deadline", "realtime", "-cpu-used", "8"] + (["-c:a", "libopus"] if audio else [])
    elif ext == ".avi":
        cmd += ["-c:v", "mpeg4"] + (["-c:a", "libmp3lame"] if audio else [])
    else:
        cmd += ["-c:v", "libx264", "-preset", "ultrafast"] + (["-c:a", "aac"] if audio else [])
    subprocess.run(cmd + [str(path)], check=True)


def cfg_for(tmp_path, **kw):
    cfg = pipeline.PipelineConfig.load(None, {"output_dir": str(tmp_path / "out"), "encode.preset": "ultrafast",
                                              "encode.vp9_cpu_used": 8, "sample_every_n_frames": 2, **kw})
    return cfg


@pytest.mark.parametrize("ext", [".mp4", ".mkv", ".mov", ".webm", ".avi"])
def test_masks_logo_and_preserves_audio(tmp_path, ext):
    src = tmp_path / f"clip{ext}"
    make_video(src)
    det = ScriptedDetector(lambda i: [(*map(float, BOX), 0.9)])
    r = pipeline.process_video(src, cfg_for(tmp_path), det)
    assert r["status"] == "masked", json.dumps(r.get("validation"), indent=1)
    out = media.probe(pipeline.Path(r["output"]))
    srcinfo = media.probe(src)
    assert pipeline.Path(r["output"]).suffix == ext               # container preserved
    assert (out.width, out.height, out.frames) == (320, 240, srcinfo.frames)
    assert len(out.audio) == 1
    assert r["validation"]["ok"] and max(r["validation"]["mask_pixel_mean_abs_error"]) <= 12
    assert r["target"]["masked_fraction"] == 1.0
    assert src.exists()                                              # source untouched


def test_no_logo_copies_stream_unchanged(tmp_path):
    src = tmp_path / "plain.mp4"
    make_video(src)
    r = pipeline.process_video(src, cfg_for(tmp_path), ScriptedDetector(lambda i: []))
    assert r["status"] == "no_logo_verified"
    assert media.probe(pipeline.Path(r["output"])).frames == media.probe(src).frames


def test_silent_video_and_output_container_override(tmp_path):
    src = tmp_path / "silent.mp4"
    make_video(src, audio=False)
    r = pipeline.process_video(src, cfg_for(tmp_path, output_container="mkv"),
                               ScriptedDetector(lambda i: [(*map(float, BOX), 0.9)]))
    assert r["status"] == "masked" and r["output"].endswith(".mkv")
    assert any("container" in c for c in r["encode"]["conversions"])


def test_batch_isolates_failures_and_skips_done(tmp_path):
    good = tmp_path / "in" / "a.mp4"
    good.parent.mkdir()
    make_video(good)
    bad = tmp_path / "in" / "broken.mp4"
    bad.write_bytes(b"not a video")
    cfg = cfg_for(tmp_path)
    det = ScriptedDetector(lambda i: [(*map(float, BOX), 0.9)])
    inputs = pipeline.collect_inputs([str(tmp_path / "in")])
    s = pipeline.process_batch(inputs, cfg, det, tmp_path / "summary.json")
    assert s["counts"] == {"masked": 1, "error": 1}
    s2 = pipeline.process_batch(inputs, cfg, det, tmp_path / "summary2.json")
    assert s2["counts"].get("skipped_exists") == 1


def test_refuses_to_overwrite_source(tmp_path):
    src = tmp_path / "x.mp4"
    make_video(src)
    with pytest.raises(media.MediaError):
        pipeline.process_video(src, cfg_for(tmp_path, overwrite=True), ScriptedDetector(lambda i: []), output=src)


def test_progress_events_and_cancel(tmp_path):
    src = tmp_path / "p.mp4"
    make_video(src)
    det = ScriptedDetector(lambda i: [(*map(float, BOX), 0.9)])
    events = []
    r = pipeline.process_video(src, cfg_for(tmp_path), det, progress=events.append)
    stages = [e["stage"] for e in events]
    assert r["status"] == "masked"
    assert stages[0] == "probe" and "analyze" in stages and "render" in stages and stages[-1] == "done"
    seen = {"n": 0}

    def cancel():
        seen["n"] += 1
        return seen["n"] > 30  # cancel during analysis

    with pytest.raises(pipeline.Cancelled):
        pipeline.process_video(src, cfg_for(tmp_path, output_dir=str(tmp_path / "out2")), det, cancel=cancel)
    assert not list((tmp_path / "out2").glob("*"))  # no partial output left behind


def test_service_mask_videos_single_and_batch(tmp_path, monkeypatch):
    from video_logo_masker.mvp import services
    monkeypatch.setenv("VLM_GPU_LOCK", str(tmp_path / "gpu.lock"))
    src = tmp_path / "in" / "s.mp4"
    src.parent.mkdir()
    make_video(src)
    det = ScriptedDetector(lambda i: [(*map(float, BOX), 0.9)])
    ov = {"encode.preset": "ultrafast", "detector.device": "cpu"}
    events = []
    s = services.mask_videos([src], overrides=ov, output=tmp_path / "one" / "o.mp4", detector=det,
                             progress=events.append)
    assert s["results"][0]["status"] == "masked" and (tmp_path / "one" / "o.mp4").exists()
    assert events[-1]["stage"] == "done"
    s = services.mask_videos([src.parent], overrides=ov, output_dir=tmp_path / "many", detector=det,
                             summary_path=tmp_path / "many" / "summary.json")
    assert s["counts"] == {"masked": 1} and (tmp_path / "many" / "summary.json").exists()
    s = services.mask_videos([src.parent], overrides=ov, output_dir=tmp_path / "c", detector=det, cancel=lambda: True)
    assert s["counts"] == {"cancelled": 1}


def make_logo_video(path, seconds=4, fps=25, logo_until=None):
    enable = f":enable='lt(t,{logo_until})'" if logo_until else ""
    vf = f"drawbox=x={BOX[0]}:y={BOX[1]}:w={BOX[2]-BOX[0]}:h={BOX[3]-BOX[1]}:color=white@0.9:t=fill{enable}," \
         f"drawbox=x={BOX[0]+8}:y={BOX[1]+8}:w=20:h=12:color=black@0.9:t=fill{enable}"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"testsrc2=size=320x240:rate={fps}:duration={seconds}", "-vf", vf, "-c:v", "libx264",
                    "-preset", "ultrafast", str(path)], check=True)


def test_presence_verification_covers_detector_misses(tmp_path):
    src = tmp_path / "faint.mp4"
    make_logo_video(src)
    det = ScriptedDetector(lambda i: [(*map(float, BOX), 0.8)] if i < 20 else [])  # detector sees only 0.8 s
    r = pipeline.process_video(src, cfg_for(tmp_path), det)
    assert r["status"] == "masked" and r["target"]["masked_fraction"] > 0.95
    r2 = pipeline.process_video(src, cfg_for(tmp_path, output_dir=str(tmp_path / "nov"), **{"temporal.verify_presence": False, "temporal.template_tracking": False}), det)
    assert r2["target"]["masked_fraction"] < 0.4


def test_presence_verification_stops_when_logo_leaves(tmp_path):
    src = tmp_path / "leaves.mp4"
    make_logo_video(src, logo_until=2)
    det = ScriptedDetector(lambda i: [(*map(float, BOX), 0.8)] if i < 20 else [])
    r = pipeline.process_video(src, cfg_for(tmp_path), det)
    assert r["status"] == "masked"
    end = r["segments"][-1][1]
    assert 45 <= end <= 50 + int(0.25 * 25) + 2, r["segments"]  # logo gone at frame 50


@pytest.mark.parametrize("mask,render_mode", [({"mask.color": "#ff8800", "mask.opacity": 0.6}, "native"),
                                              ({"mask.color": "#ff8800", "mask.opacity": 0.6}, "pipe"),
                                              ({"mask.type": "blur", "mask.blur_strength": 8}, "native"),
                                              ({"mask.type": "pixelate", "mask.pixel_size": 8}, "native"),
                                              ({"mask.type": "blur", "mask.padding_px": 6}, "pipe"),
                                              ({"mask.type": "pixelate", "mask.pixel_size": 6}, "pipe")])
def test_mask_styles_end_to_end(tmp_path, mask, render_mode):
    src = tmp_path / "clip.mkv"
    make_video(src)
    det = ScriptedDetector(lambda i: [(*map(float, BOX), 0.9)])
    r = pipeline.process_video(src, cfg_for(tmp_path, render_mode=render_mode, **mask), det)
    assert r["status"] == "masked", json.dumps(r.get("validation"), indent=1)
    rep = json.loads(pipeline.Path(r["report"]).read_text())
    m = rep["config"]["mask"]
    assert m["type"] == mask.get("mask.type", "solid") and m["padding_px"] == mask.get("mask.padding_px", 0)
    assert rep["encode"]["render_mode"] == render_mode
    assert rep["encode"]["mask_filter"] == ("python" if render_mode == "pipe" else "complex")
    diag = json.loads(pipeline.Path(rep["diagnostics_file"]).read_text())
    assert diag["mask"] == m
    checks = rep["validation"]["mask_checks"]
    assert checks and all(c["ok"] for c in checks)
    out = media.probe(pipeline.Path(r["output"]))
    assert len(out.audio) == 1 and rep["encode"]["audio"] == ["aac->copy"]
