"""Mask styles: colour parsing, settings validation, FFmpeg filter construction per mode, numpy renderer, checks."""
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from video_logo_masker.mvp import cli, masking, media, pipeline
from video_logo_masker.mvp.masking import MaskSettings

RUNS = [(0, 9, (101, 51, 161, 91)), (10, 24, (103, 52, 163, 92))]
SIZE = (320, 240)


def legacy_filter(runs, rgb=(255, 255, 255)):
    """The drawbox chain the pipeline produced before mask styles existed (must stay byte-identical)."""
    hexcol = "0x%02X%02X%02X" % rgb
    return ",\n".join(f"drawbox=x={b[0]}:y={b[1]}:w={b[2] - b[0]}:h={b[3] - b[1]}:color={hexcol}:t=fill"
                      f":enable='between(n,{s},{e})'" for s, e, b in runs)


@pytest.mark.parametrize("v,rgb", [("#ff0000", (255, 0, 0)), ("#F00", (255, 0, 0)), ("0x00ff80", (0, 255, 128)),
                                   ("00ff80", (0, 255, 128)), ("White", (255, 255, 255)), ("black", (0, 0, 0)),
                                   ([1, 2, 3], (1, 2, 3)), ((10, 20, 30), (10, 20, 30))])
def test_parse_color(v, rgb):
    assert masking.parse_color(v) == rgb


@pytest.mark.parametrize("v", ["#12", "chartreuse-ish", "#gg0000", [1, 2], [0, 0, 256], 5])
def test_parse_color_rejects(v):
    with pytest.raises(ValueError):
        masking.parse_color(v)


@pytest.mark.parametrize("kw", [{"type": "smear"}, {"opacity": 0}, {"opacity": 1.5}, {"blur_strength": 0},
                                {"pixel_size": 1}, {"padding_px": -1}, {"color": "nope"}])
def test_settings_validation(kw):
    with pytest.raises(ValueError):
        MaskSettings(**kw).validate()
    with pytest.raises(ValueError):
        MaskSettings.from_dict({"bogus": 1})


def test_default_solid_filter_is_unchanged():
    m = MaskSettings()
    text, complex_graph = masking.native_filter(RUNS, m, SIZE)
    assert not complex_graph and text == legacy_filter(RUNS)
    assert masking.native_filter([], m, SIZE) == ("null", False)


def test_solid_color_and_opacity_filter():
    text, cx = masking.native_filter(RUNS, MaskSettings(color="#00ff00"), SIZE)
    assert not cx and text == legacy_filter(RUNS, (0, 255, 0))
    text, cx = masking.native_filter(RUNS, MaskSettings(color="red", opacity=0.5), SIZE)
    # translucent: opaque red layer on the union crop, blended by an alpha mask of 0.5 * 255
    assert cx and "crop=64:42:100:50:exact=1,drawbox=x=0:y=0:w=iw:h=ih:color=0xFF0000:t=fill" in text
    assert "lutyuv=y='if(gt(val,127),128,0)'" in text and "@" not in text


@pytest.mark.parametrize("mode,effect", [("blur", "gblur=sigma=12:steps=2"),
                                         ("pixelate", "pixelize=width=10:height=10:mode=avg")])
def test_region_effect_graph(mode, effect):
    m = MaskSettings(type=mode, blur_strength=12, pixel_size=10)
    text, cx = masking.native_filter(RUNS, m, SIZE)
    assert cx
    # union of the two boxes, even-aligned: x 100..164, y 50..92
    assert "crop=64:42:100:50:exact=1," + effect in text
    # per-run alpha boxes are relative to the crop and frame-indexed
    assert "drawbox=x=1:y=1:w=60:h=40:color=white:t=fill:enable='between(n,0,9)'" in text
    assert "drawbox=x=3:y=2:w=60:h=40:color=white:t=fill:enable='between(n,10,24)'" in text
    assert "alphamerge" in text and "[base][fxa]overlay=100:50:format=yuv420[vout]" in text
    assert text.startswith("[0:v]split=2[base][fx0]")


def test_odd_frame_size_keeps_chroma():
    text, _ = masking.native_filter(RUNS, MaskSettings(type="blur"), (321, 241))
    assert "overlay=100:50:format=auto[vout]" in text


def test_union_region_clips_to_frame():
    assert masking.union_region([(0, 1, (301, 229, 320, 240))], SIZE) == (300, 228, 320, 240)


def test_pad_boxes():
    boxes = [None, (10, 10, 50, 40), (0, 0, 320, 240)]
    assert masking.pad_boxes(boxes, 0, SIZE) == boxes
    assert masking.pad_boxes(boxes, 5, SIZE) == [None, (5, 5, 55, 45), (0, 0, 320, 240)]


def test_numpy_pixelate_matches_block_average():
    rng = np.random.default_rng(0)
    reg = rng.integers(0, 255, (23, 37, 3), dtype=np.uint8)
    out = masking.region_effect(reg, MaskSettings(type="pixelate", pixel_size=8))
    assert out.shape == reg.shape
    assert np.allclose(out[0, 0], reg[:8, :8].reshape(-1, 3).mean(0), atol=1)
    assert np.allclose(out[20, 36], reg[16:23, 32:37].reshape(-1, 3).mean(0), atol=1)   # partial edge block
    assert (out[:8, :8] == out[0, 0]).all()


def test_apply_frame_modes():
    rng = np.random.default_rng(1)
    fr = rng.integers(0, 255, (60, 80, 3), dtype=np.uint8)
    box = (20, 10, 60, 50)
    s = masking.apply_frame(fr, box, MaskSettings(color="#0000ff"))
    assert (s[10:50, 20:60] == [255, 0, 0]).all() and (s[:10] == fr[:10]).all()     # BGR
    h = masking.apply_frame(fr, box, MaskSettings(color="white", opacity=0.5))
    assert np.allclose(h[10:50, 20:60].astype(int), (fr[10:50, 20:60].astype(int) + 255) / 2, atol=1)
    b = masking.apply_frame(fr, box, MaskSettings(type="blur", blur_strength=6))
    assert masking._detail(b[10:50, 20:60]) < 0.2 * masking._detail(fr[10:50, 20:60])
    assert (b[:10] == fr[:10]).all()
    p = masking.apply_frame(fr, box, MaskSettings(type="pixelate", pixel_size=10))
    assert len(np.unique(p[10:50, 20:60].reshape(-1, 3), axis=0)) <= 16


def test_check_region():
    rng = np.random.default_rng(2)
    src = rng.integers(0, 255, (30, 30, 3), dtype=np.uint8)
    white = np.full_like(src, 255)
    assert masking.check_region(white, None, MaskSettings())["ok"]
    assert not masking.check_region(src, None, MaskSettings())["ok"]
    half = ((src.astype(int) + 255) / 2).astype(np.uint8)
    assert masking.check_region(half, src, MaskSettings(opacity=0.5))["ok"]
    m = MaskSettings(type="blur")
    assert not masking.check_region(src, src, m)["ok"]                       # unchanged -> not obscured
    assert masking.check_region(masking.region_effect(src, m), src, m)["ok"]
    flat = np.full_like(src, 90)
    assert masking.check_region(flat, flat, m)["ok"]                         # nothing to obscure


def test_describe_records_only_applicable_settings():
    assert MaskSettings().describe() == {"type": "solid", "padding_px": 0, "color_hex": "#ffffff",
                                         "color_rgb": [255, 255, 255], "opacity": 1.0}
    assert MaskSettings(type="blur", blur_strength=9, padding_px=3).describe() == {
        "type": "blur", "padding_px": 3, "blur_strength": 9.0}
    assert MaskSettings(type="pixelate").describe()["pixel_size"] == 16


def test_pipeline_config_mask_defaults_and_overrides():
    repo_cfg = pipeline.REPO / "configs" / "mvp_pipeline.yaml"
    for path in (None, repo_cfg):
        cfg = pipeline.PipelineConfig.load(path)
        assert cfg.mask.type == "solid" and cfg.mask.rgb == (255, 255, 255) and cfg.mask.opacity == 1.0
        assert cfg.mask.padding_px == 0 and cfg.mask_color == (255, 255, 255)
    cfg = pipeline.PipelineConfig.load(repo_cfg, {"mask.type": "pixelate", "mask.pixel_size": 8, "mask.padding_px": 4})
    assert (cfg.mask.type, cfg.mask.pixel_size, cfg.mask.padding_px) == ("pixelate", 8, 4)
    cfg = pipeline.PipelineConfig.load(repo_cfg, {"mask_color": [255, 0, 0]})             # legacy key still works
    assert cfg.mask.rgb == (255, 0, 0) and cfg.mask_color == (255, 0, 0)
    with pytest.raises(ValueError):
        pipeline.PipelineConfig.load(None, {"mask.type": "smear"})


def test_native_render_legacy_color_argument(tmp_path):
    info = media.VideoInfo(Path("/x/in.mp4"), "mp4", 320, 240, Fraction(25), 25, 1.0, "h264", "yuv420p", None)
    nr = media.NativeRender(info, RUNS, tmp_path / "o.mp4", media.EncodeSettings(), (255, 255, 255))
    assert nr.filter_script.read_text() == legacy_filter(RUNS) and "-filter_script:v" in nr.cmd
    nr = media.NativeRender(info, RUNS, tmp_path / "o.mp4", media.EncodeSettings(), MaskSettings(type="blur"))
    assert "-filter_complex_script" in nr.cmd and nr.cmd[nr.cmd.index("-map") + 1] == "[vout]"
    assert nr.mask_filter == "complex"


@pytest.mark.parametrize("cmd", [["process", "in.mp4"], ["batch", "dir"]])
def test_cli_mask_flags(cmd, monkeypatch):
    seen = {}

    def fake_mask_videos(inputs, **kw):
        seen.update(kw["overrides"])
        return {"results": [{"status": "masked"}], "counts": {"masked": 1}, "elapsed_s": 0}

    monkeypatch.setattr("video_logo_masker.mvp.services.mask_videos", fake_mask_videos)
    monkeypatch.setattr(media, "require_tools", lambda: None)
    extra = ["-o", "/tmp/never_written.mp4"] if cmd[0] == "process" else ["--summary", "/tmp/never_written.json"]
    rc = cli.main(["--no-gpu-lock", cmd[0], "--mask-type", "solid", "--mask-color", "red", "--mask-opacity", "0.5",
                   "--blur-strength", "7", "--pixel-size", "9", "--mask-padding", "3", *extra, *cmd[1:]])
    assert rc in (0, 1)
    assert seen == {"mask.type": "solid", "mask.color": "red", "mask.opacity": 0.5, "mask.blur_strength": 7.0,
                    "mask.pixel_size": 9, "mask.padding_px": 3}
    with pytest.raises(SystemExit):
        cli.main([cmd[0], "--mask-opacity", "2", *cmd[1:]])
