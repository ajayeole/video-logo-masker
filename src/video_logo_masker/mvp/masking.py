"""Mask styles for the target logo box: solid colour (with opacity), Gaussian blur or pixelation.

The same settings drive three renderers that must agree:
  * the native FFmpeg render (media.NativeRender): filter graph from `native_filter()`;
  * the Python pipe render (pipeline.render, used when the box timeline has too many runs): `apply_frame()`;
  * the GUI's one-frame preview (studio API): `apply_frame()` on a grabbed frame.

`solid` with opacity 1 produces exactly the drawbox chain the pipeline always used (default: solid white).
Blur / pixelate crop the union of all mask boxes once, apply the effect to that small region, and composite it back
through a per-frame alpha mask drawn with frame-indexed drawbox runs, so the cost does not grow with the frame size.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

TYPES = ("solid", "blur", "pixelate")

NAMED_COLORS = {
    "white": (255, 255, 255), "black": (0, 0, 0), "red": (255, 0, 0), "green": (0, 128, 0), "lime": (0, 255, 0),
    "blue": (0, 0, 255), "yellow": (255, 255, 0), "cyan": (0, 255, 255), "magenta": (255, 0, 255),
    "gray": (128, 128, 128), "grey": (128, 128, 128), "silver": (192, 192, 192), "orange": (255, 165, 0),
    "purple": (128, 0, 128), "navy": (0, 0, 128), "teal": (0, 128, 128), "maroon": (128, 0, 0),
    "olive": (128, 128, 0), "pink": (255, 192, 203), "brown": (165, 42, 42),
}


def parse_color(v) -> tuple[int, int, int]:
    """'#rrggbb', '#rgb', '0xrrggbb', 'rrggbb', a colour name, or 3 ints 0..255 -> (r, g, b)."""
    if isinstance(v, str):
        s = v.strip().lower()
        if s in NAMED_COLORS:
            return NAMED_COLORS[s]
        h = s[2:] if s.startswith("0x") else s.lstrip("#")
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        if len(h) != 6 or any(c not in "0123456789abcdef" for c in h):
            raise ValueError(f"mask color must be #rrggbb, #rgb or one of {sorted(NAMED_COLORS)}; got {v!r}")
        return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]
    try:
        c = tuple(int(x) for x in v)
    except TypeError as exc:
        raise ValueError(f"mask color must be a hex string, a name or 3 values 0..255; got {v!r}") from exc
    if len(c) != 3 or not all(0 <= x <= 255 for x in c):
        raise ValueError(f"mask color must be 3 values 0..255; got {v!r}")
    return c  # type: ignore[return-value]


def to_hex(rgb) -> str:
    return "#%02x%02x%02x" % tuple(parse_color(rgb))


@dataclass
class MaskSettings:
    type: str = "solid"          # solid | blur | pixelate
    color: object = "white"      # solid: hex / name / [r, g, b]
    opacity: float = 1.0         # solid: 0 < opacity <= 1 (1 = opaque fill)
    blur_strength: float = 20.0  # blur: Gaussian sigma in source pixels
    pixel_size: int = 16         # pixelate: block size in source pixels
    padding_px: int = 0          # extra pixels added on every side of the tracked box (after temporal.box_pad_*)

    @classmethod
    def from_dict(cls, d: dict | None) -> "MaskSettings":
        d = dict(d or {})
        bad = set(d) - set(cls.__dataclass_fields__)
        if bad:
            raise ValueError(f"Unknown mask setting(s): {sorted(bad)}; allowed: {sorted(cls.__dataclass_fields__)}")
        m = cls(**d)
        m.validate()
        return m

    def validate(self) -> "MaskSettings":
        if self.type not in TYPES:
            raise ValueError(f"mask.type must be one of {TYPES}; got {self.type!r}")
        self.rgb  # parses the colour
        self.opacity = float(self.opacity)
        if not 0.0 < self.opacity <= 1.0:
            raise ValueError("mask.opacity must be in (0, 1]")
        self.blur_strength = float(self.blur_strength)
        if not 0.5 <= self.blur_strength <= 200:
            raise ValueError("mask.blur_strength must be between 0.5 and 200")
        self.pixel_size = int(self.pixel_size)
        if not 2 <= self.pixel_size <= 256:
            raise ValueError("mask.pixel_size must be between 2 and 256")
        self.padding_px = int(self.padding_px)
        if not 0 <= self.padding_px <= 500:
            raise ValueError("mask.padding_px must be between 0 and 500")
        return self

    @property
    def rgb(self) -> tuple[int, int, int]:
        return parse_color(self.color)

    @property
    def is_opaque_solid(self) -> bool:
        return self.type == "solid" and self.opacity >= 1.0

    def describe(self) -> dict:
        """Settings as recorded in report.json / diagnostics.json (only the ones that apply, plus the type)."""
        d = {"type": self.type, "padding_px": self.padding_px}
        if self.type == "solid":
            d |= {"color_hex": to_hex(self.rgb), "color_rgb": list(self.rgb), "opacity": self.opacity}
        elif self.type == "blur":
            d["blur_strength"] = self.blur_strength
        else:
            d["pixel_size"] = self.pixel_size
        return d

    def summary(self) -> str:
        if self.type == "solid":
            s = f"solid {to_hex(self.rgb)}" + (f" @ {self.opacity:g}" if self.opacity < 1 else "")
        elif self.type == "blur":
            s = f"blur strength {self.blur_strength:g}"
        else:
            s = f"pixelate {self.pixel_size}px"
        return s + (f", +{self.padding_px}px padding" if self.padding_px else "")

    def as_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------------------------------------------- geometry ----
def pad_box(box, pad: int, size: tuple[int, int]):
    if box is None:
        return None
    if not pad:
        return box
    w, h = size
    x1, y1, x2, y2 = box
    return (max(0, int(x1) - pad), max(0, int(y1) - pad), min(w, int(x2) + pad), min(h, int(y2) + pad))


def pad_boxes(boxes: list, pad: int, size: tuple[int, int]) -> list:
    return list(boxes) if not pad else [pad_box(b, pad, size) for b in boxes]


def union_region(runs: list, size: tuple[int, int]) -> tuple[int, int, int, int]:
    """Even-aligned union of all run boxes (x1, y1, x2, y2), clipped to the frame (chroma-safe crop/overlay)."""
    w, h = size
    x1 = min(r[2][0] for r in runs)
    y1 = min(r[2][1] for r in runs)
    x2 = max(r[2][2] for r in runs)
    y2 = max(r[2][3] for r in runs)
    x1, y1 = max(0, x1 - x1 % 2), max(0, y1 - y1 % 2)
    x2, y2 = min(w, x2 + x2 % 2), min(h, y2 + y2 % 2)
    return x1, y1, max(x1 + 2, x2), max(y1 + 2, y2)


def effect_filter(m: MaskSettings) -> str:
    if m.type == "solid":   # translucent fill: opaque colour layer, blended by the overlay's alpha (= opacity)
        return "drawbox=x=0:y=0:w=iw:h=ih:color=0x%02X%02X%02X:t=fill" % m.rgb
    if m.type == "blur":
        return f"gblur=sigma={m.blur_strength:g}:steps=2"
    if m.type == "pixelate":
        return f"pixelize=width={m.pixel_size}:height={m.pixel_size}:mode=avg"
    raise ValueError(f"no region effect for mask type {m.type}")


# ------------------------------------------------------------------------------------------- native ffmpeg ----
def solid_chain(runs: list, m: MaskSettings) -> str:
    """Opaque drawbox chain: exactly the historical filter (default solid white)."""
    hexcol = "0x%02X%02X%02X" % m.rgb
    filters = [f"drawbox=x={b[0]}:y={b[1]}:w={b[2] - b[0]}:h={b[3] - b[1]}:color={hexcol}:t=fill"
               f":enable='between(n,{s},{e})'" for s, e, b in runs]
    return ",\n".join(filters) if filters else "null"


def native_filter(runs: list, m: MaskSettings, size: tuple[int, int]) -> tuple[str, bool]:
    """Returns (filter text, is_complex). Simple chains go to -filter_script:v; complex graphs to
    -filter_complex_script with input [0:v] and output [vout]."""
    if m.is_opaque_solid or not runs:
        return solid_chain(runs, m), False
    # drawbox '@alpha' only blends luma (chroma is replaced), so translucent fills go through the overlay too
    level = 255 if m.type != "solid" else max(1, min(255, int(round(255 * m.opacity))))
    ux1, uy1, ux2, uy2 = union_region(runs, size)
    uw, uh = ux2 - ux1, uy2 - uy1
    boxes = [f"drawbox=x={b[0] - ux1}:y={b[1] - uy1}:w={b[2] - b[0]}:h={b[3] - b[1]}:color=white:t=fill"
             f":enable='between(n,{s},{e})'" for s, e, b in runs]
    graph = [
        "[0:v]split=2[base][fx0]",
        f"[fx0]crop={uw}:{uh}:{ux1}:{uy1}:exact=1,{effect_filter(m)},split=2[fx][mk0]",
        # alpha mask: black everywhere, white inside the frame's box; threshold to exact 0/255 (gray drawbox is
        # limited range)
        "[mk0]format=gray,drawbox=x=0:y=0:w=iw:h=ih:color=black:t=fill,\n" + ",\n".join(boxes)
        + f",\nlutyuv=y='if(gt(val,127),{level},0)'[mk]",
        "[fx][mk]alphamerge[fxa]",
        # yuv420 blending is ~15% faster than auto; odd frame sizes are encoded as yuv444p, so keep their chroma
        f"[base][fxa]overlay={ux1}:{uy1}:format={'yuv420' if size[0] % 2 == 0 and size[1] % 2 == 0 else 'auto'}[vout]",
    ]
    return ";\n".join(graph), True


# ------------------------------------------------------------------------------------- numpy (pipe/preview) ----
def region_effect(region: np.ndarray, m: MaskSettings, scale: float = 1.0) -> np.ndarray:
    """Blur / pixelate a BGR region (scale: preview downscale factor applied to sizes given in source pixels)."""
    import cv2
    h, w = region.shape[:2]
    if m.type == "blur":
        return cv2.GaussianBlur(region, (0, 0), max(0.5, m.blur_strength * scale))
    ps = max(1, int(round(m.pixel_size * scale)))
    # block average anchored at the region origin, partial edge blocks average their real pixels (= ffmpeg pixelize)
    ys, xs = np.arange(0, h, ps), np.arange(0, w, ps)
    sums = np.add.reduceat(np.add.reduceat(region.astype(np.int64), ys, axis=0), xs, axis=1)
    cnt = np.outer(np.diff(np.append(ys, h)), np.diff(np.append(xs, w)))[..., None]
    avg = (sums / cnt + 0.5).astype(np.uint8)
    return np.repeat(np.repeat(avg, ps, axis=0), ps, axis=1)[:h, :w].copy()


def apply_frame(frame: np.ndarray, box, m: MaskSettings, union=None, scale: float = 1.0) -> np.ndarray:
    """Return a copy of `frame` (BGR) with the mask applied to `box`. `union` = region the effect is computed on
    (defaults to the box), matching the native render's crop so block grids / blur context agree."""
    frame = frame.copy()
    x1, y1, x2, y2 = (int(v) for v in box)
    if x2 <= x1 or y2 <= y1:
        return frame
    if m.type == "solid":
        col = np.array(m.rgb[::-1], np.float32)
        if m.opacity >= 1.0:
            frame[y1:y2, x1:x2] = col.astype(np.uint8)
        else:
            reg = frame[y1:y2, x1:x2].astype(np.float32)
            frame[y1:y2, x1:x2] = np.clip(reg * (1 - m.opacity) + col * m.opacity + 0.5, 0, 255).astype(np.uint8)
        return frame
    ux1, uy1, ux2, uy2 = (int(v) for v in (union or box))
    fx = region_effect(frame[uy1:uy2, ux1:ux2], m, scale)
    frame[y1:y2, x1:x2] = fx[y1 - uy1:y2 - uy1, x1 - ux1:x2 - ux1]
    return frame


# ---------------------------------------------------------------------------------------------- validation ----
def _detail(img: np.ndarray) -> float:
    import cv2
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def check_region(out_reg: np.ndarray, src_reg: np.ndarray | None, m: MaskSettings) -> dict:
    """Mask-pixel check on the inner box region of one output frame.

    solid: mean abs error vs the expected fill (colour, or colour blended over the source) must be <= 12.
    blur / pixelate: the region's detail (Laplacian variance) must drop clearly below the source's
    (ratio <= 0.9) when the source region has texture at all."""
    if m.type == "solid":
        col = np.array(m.rgb[::-1], np.float32)
        if m.opacity >= 1.0 or src_reg is None:
            exp = col
        else:
            exp = src_reg.astype(np.float32) * (1 - m.opacity) + col * m.opacity
        err = float(np.abs(out_reg.astype(np.float32) - exp).mean())
        return {"metric": "mean_abs_error", "value": round(err, 2), "ok": err <= 12}
    if src_reg is None:
        return {"metric": "detail_ratio", "value": None, "ok": True, "note": "source frame unavailable"}
    ds, do = _detail(src_reg), _detail(out_reg)
    if ds < 30:  # flat source region: nothing to obscure, any output passes
        return {"metric": "detail_ratio", "value": None, "ok": True, "note": f"flat source region (detail {ds:.1f})"}
    ratio = do / ds
    return {"metric": "detail_ratio", "value": round(ratio, 3), "ok": ratio <= 0.9}
