"""Unit tests for the MVP dataset builder helpers (scripts/dataset/build_mvp_dataset.py)."""
import importlib.util
import random
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")
PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "dataset" / "build_mvp_dataset.py"


@pytest.fixture(scope="module")
def bmd():
    spec = importlib.util.spec_from_file_location("build_mvp_dataset", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_alpha_derived_from_uniform_background(bmd):
    arr = np.full((100, 200, 3), 255, np.uint8)
    arr[30:70, 50:150] = (200, 20, 20)
    rgba = bmd.to_rgba_with_alpha(Image.fromarray(arr))
    assert rgba is not None and rgba.shape[2] == 4
    assert rgba.shape[:2] == (40, 100)  # trimmed to the logo
    assert rgba[..., 3].min() > 200      # logo pixels opaque, white background removed by trim


def test_empty_image_rejected(bmd):
    assert bmd.to_rgba_with_alpha(Image.fromarray(np.full((64, 64, 3), 255, np.uint8))) is None


def test_brand_key_normalizes_filenames(bmd):
    assert bmd.brand_key("Adidas-logo-400x400") == "adidas"
    assert bmd.brand_key("YouTube icon vector") == "youtube"


def test_crop_avoids_exclusion_zone(bmd):
    rng = random.Random(0)
    zone = [0.8, 0.0, 1.0, 0.2]
    for _ in range(50):
        c = bmd.pick_crop((1080, 1920, 3), [zone], rng, 0.35)
        if c is None:
            continue
        x, y, w, h = c
        assert x + w <= 0.8 * 1920 or y >= 0.2 * 1080


def test_paste_logo_returns_box_inside_image(bmd):
    rng = random.Random(1)
    canvas = np.zeros((720, 1280, 3), np.float32)
    logo = np.zeros((50, 100, 4), np.float32)
    logo[..., :3] = 255
    logo[..., 3] = 255
    sc = {"logo_width_frac": [0.05, 0.1], "opacity": [0.5, 1.0], "corner_prob": 1.0, "partial_out_prob": 0.0,
          "min_visible_box_px": 8}
    box = None
    for _ in range(10):
        box = bmd.paste_logo(canvas, logo, rng, sc, "white")
        if box:
            break
    assert box is not None
    x1, y1, x2, y2, op = box
    assert 0 <= x1 < x2 <= 1280 and 0 <= y1 < y2 <= 720 and 0 < op <= 1
    assert canvas[y1:y2, x1:x2].mean() > 0  # logo actually painted


def test_hard_negative_draws_without_labels(bmd):
    img = Image.new("RGB", (640, 360))
    kind = bmd.draw_hard_negative(img, random.Random(3), bmd._fonts())
    assert kind in {"subtitle", "lower_third", "scoreboard", "tag", "ticker", "shapes", "big_text"}
