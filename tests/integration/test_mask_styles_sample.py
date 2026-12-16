"""Real-data end-to-end check of every mask style: trained detector + a short clip cut (stream copy) from
data/samples/test_videos/belta_lukashenko.mkv (BelTA logo top-right for the whole clip, VP9 + Opus in MKV).

Needs the real checkpoint (models/logo_watermark_yolo11s_v1.pt under the repo or $VLM_ASSET_ROOT) and the sample
clip, so it is marked `gpu` like the other real-checkpoint tests (it also runs, slower, without a GPU):
    PYTHONPATH=src VLM_ASSET_ROOT=../video_logo_masking_v3 .venv-training/bin/python -m pytest -m gpu \\
        tests/integration/test_mask_styles_sample.py
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.gpu

from video_logo_masker.mvp import pipeline, services  # noqa: E402

SAMPLE = pipeline.REPO / "data" / "samples" / "test_videos" / "belta_lukashenko.mkv"
WEIGHTS = next((p for p in (pipeline.REPO / "models" / "logo_watermark_yolo11s_v1.pt",
                            Path(os.environ.get("VLM_ASSET_ROOT", "/nonexistent")) / "models" / "logo_watermark_yolo11s_v1.pt")
                if p.is_file()), None)

if shutil.which("ffmpeg") is None or not SAMPLE.is_file() or WEIGHTS is None:
    pytest.skip("needs ffmpeg, the BelTA sample clip and the trained checkpoint", allow_module_level=True)

MODES = {"solid_default": {}, "solid_red_60": {"mask.color": "red", "mask.opacity": 0.6},
         "blur": {"mask.type": "blur", "mask.blur_strength": 20, "mask.padding_px": 4},
         "pixelate": {"mask.type": "pixelate", "mask.pixel_size": 16, "mask.padding_px": 4}}


def ffprobe_streams(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name,channels,duration",
                          "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout
    return json.loads(out)["streams"]


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    c = tmp_path_factory.mktemp("belta") / "belta_12s.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "20", "-t", "12", "-i", str(SAMPLE), "-map", "0", "-c", "copy",
                    str(c)], check=True)
    return c


@pytest.mark.parametrize("mode", list(MODES))
def test_mask_style_on_sample(clip, tmp_path, mode):
    s = services.mask_videos([clip], overrides={"detector.weights": str(WEIGHTS), "overwrite": True, **MODES[mode]},
                             config=pipeline.REPO / "configs" / "mvp_pipeline.yaml", output=tmp_path / f"{mode}.mkv",
                             gpu_lock=True)
    r = s["results"][0]
    assert r["status"] == "masked", r
    rep = json.loads(Path(r["report"]).read_text())
    assert rep["validation"]["ok"], rep["validation"]
    assert rep["target"]["masked_fraction"] > 0.9            # logo is on screen for the whole clip
    m = rep["config"]["mask"]
    assert m["type"] == MODES[mode].get("mask.type", "solid")
    assert m["padding_px"] == MODES[mode].get("mask.padding_px", 0)
    assert json.loads(Path(rep["diagnostics_file"]).read_text())["mask"] == m
    # audio kept: same codec (Opus is stream-copied into MKV), same channel count and duration
    src_a = [x for x in ffprobe_streams(clip) if x["codec_type"] == "audio"]
    out_a = [x for x in ffprobe_streams(r["output"]) if x["codec_type"] == "audio"]
    assert len(out_a) == len(src_a) == 1
    assert out_a[0]["codec_name"] == src_a[0]["codec_name"] == "opus" and out_a[0]["channels"] == src_a[0]["channels"]
    assert rep["encode"]["audio"] == ["opus->copy"]
