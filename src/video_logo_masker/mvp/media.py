"""FFmpeg-based, container-independent video I/O: probe, raw-frame decode/encode, audio mux, validation."""
from __future__ import annotations

import json
import logging
import shutil
import os
import subprocess
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np

LOG = logging.getLogger(__name__)

# container -> (ffmpeg muxer, default video encoder, audio codecs that can be stream-copied, fallback audio encoder)
CONTAINERS = {
    ".mp4": ("mp4", "libx264", {"aac", "mp3", "ac3", "eac3", "alac", "opus"}, "aac"),
    ".m4v": ("mp4", "libx264", {"aac", "mp3", "ac3", "eac3", "alac"}, "aac"),
    ".mov": ("mov", "libx264", {"aac", "mp3", "ac3", "alac", "pcm_s16le", "pcm_s24le"}, "aac"),
    ".mkv": ("matroska", "libx264", {"aac", "mp3", "ac3", "eac3", "alac", "flac", "opus", "vorbis", "pcm_s16le", "dts"}, "aac"),
    ".webm": ("webm", "libvpx-vp9", {"opus", "vorbis"}, "libopus"),
    ".avi": ("avi", "libx264", {"mp3", "ac3", "pcm_s16le", "aac"}, "libmp3lame"),
}
INPUT_EXTENSIONS = set(CONTAINERS) | {".flv", ".ts", ".mts", ".m2ts", ".wmv", ".mpg", ".mpeg", ".3gp", ".ogv"}


class MediaError(RuntimeError):
    pass


def require_tools() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise MediaError(f"{tool} not found on PATH; install FFmpeg (apt install ffmpeg)")


@dataclass
class AudioInfo:
    index: int
    codec: str
    channels: int | None
    sample_rate: int | None
    language: str | None
    duration: float | None


@dataclass
class VideoInfo:
    path: Path
    container: str
    width: int
    height: int
    fps: Fraction
    frames: int
    duration: float
    codec: str
    pix_fmt: str | None
    bit_rate: int | None
    color: dict = field(default_factory=dict)
    audio: list[AudioInfo] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"path": str(self.path), "container": self.container, "width": self.width, "height": self.height,
                "fps": f"{self.fps.numerator}/{self.fps.denominator}", "fps_float": round(float(self.fps), 4),
                "frames": self.frames, "duration": round(self.duration, 3), "codec": self.codec, "pix_fmt": self.pix_fmt,
                "bit_rate": self.bit_rate, "audio": [a.__dict__ for a in self.audio]}


def _run(cmd: list[str], what: str, timeout: float | None = None) -> str:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise MediaError(f"{what}: timed out") from exc
    if p.returncode != 0:
        raise MediaError(f"{what}: {p.stderr.strip()[-800:]}")
    return p.stdout


def probe(path: Path, count_frames: bool = True) -> VideoInfo:
    if not path.is_file():
        raise MediaError(f"Input not found: {path}")
    args = ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json"]
    if count_frames:
        args.insert(3, "-count_packets")
    data = json.loads(_run(args + [str(path)], f"Cannot probe {path}"))
    vstreams = [s for s in data.get("streams", []) if s.get("codec_type") == "video"
                and not s.get("disposition", {}).get("attached_pic")]
    if not vstreams:
        raise MediaError(f"No video stream in {path}")
    v = vstreams[0]
    fps = Fraction(v.get("avg_frame_rate") or "0/1") if v.get("avg_frame_rate") not in (None, "0/0") else Fraction(0)
    if fps == 0:
        fps = Fraction(v.get("r_frame_rate", "25/1"))
    fmt = data.get("format", {})
    duration = float(v.get("duration") or fmt.get("duration") or 0)
    frames = int(v.get("nb_read_packets") or v.get("nb_frames") or round(duration * float(fps)))
    w, h = int(v["width"]), int(v["height"])
    rot = 0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = int(sd["rotation"])
    if abs(rot) % 180 == 90:  # ffmpeg auto-rotates on decode
        w, h = h, w
    audio = [AudioInfo(int(s["index"]), s.get("codec_name", "unknown"), s.get("channels"),
                       int(s["sample_rate"]) if s.get("sample_rate") else None,
                       (s.get("tags") or {}).get("language"), float(s["duration"]) if s.get("duration") else None)
             for s in data.get("streams", []) if s.get("codec_type") == "audio"]
    color = {k: v[k] for k in ("color_space", "color_primaries", "color_transfer", "color_range") if v.get(k) and v[k] != "unknown"}
    return VideoInfo(path, fmt.get("format_name", "?"), w, h, fps, frames, duration, v.get("codec_name", "?"),
                     v.get("pix_fmt"), int(fmt["bit_rate"]) if fmt.get("bit_rate") else None, color, audio)


_HWACCEL_CACHE: dict[str, bool] = {}


def hwaccel_available(kind: str = "cuda") -> bool:
    """True if ffmpeg can decode with this hwaccel on this machine (probed once with a tiny synthetic clip)."""
    if kind not in _HWACCEL_CACHE:
        ok = False
        try:
            r = subprocess.run(["ffmpeg", "-v", "error", "-hwaccel", kind, "-f", "lavfi", "-i",
                                "testsrc2=size=256x144:rate=5:duration=0.4", "-f", "null", "-"],
                               capture_output=True, timeout=30)
            hw = subprocess.run(["ffmpeg", "-hide_banner", "-hwaccels"], capture_output=True, text=True, timeout=10)
            ok = r.returncode == 0 and kind in hw.stdout.split()
        except Exception:
            ok = False
        _HWACCEL_CACHE[kind] = ok
    return _HWACCEL_CACHE[kind]


def decode_args(hwaccel: str = "none") -> list[str]:
    """ffmpeg input options for decoding. NVDEC output is bit-exact per codec spec; frames are downloaded to
    system memory, so filters/pipes behave as with software decode. Unsupported codecs fall back to software."""
    if hwaccel == "auto":
        hwaccel = "cuda" if hwaccel_available("cuda") else "none"
    return ["-hwaccel", hwaccel] if hwaccel not in ("none", "", None) else []


class FrameReader:
    """Iterate decoded BGR frames (np.uint8 HxWx3) through an ffmpeg pipe; no frame dropping/duplication.

    crop=(x1, y1, x2, y2) returns only that region (ffmpeg crops before conversion: far less pipe traffic).
    """

    def __init__(self, info: VideoInfo, hwaccel: str = "none", crop: tuple[int, int, int, int] | None = None):
        self.info, self.hwaccel, self.crop = info, hwaccel, crop
        if crop:
            x1, y1, x2, y2 = crop
            self.w, self.h = x2 - x1, y2 - y1
        else:
            self.w, self.h = info.width, info.height
        self.frame_bytes = self.w * self.h * 3

    def __iter__(self):
        cmd = ["ffmpeg", "-nostdin", "-v", "error", *decode_args(self.hwaccel), "-i", str(self.info.path),
               "-map", "0:v:0", "-an", "-sn", "-fps_mode", "passthrough"]
        if self.crop:
            x1, y1, _, _ = self.crop
            cmd += ["-vf", f"crop={self.w}:{self.h}:{x1}:{y1}:exact=1"]
        cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=self.frame_bytes * 2)
        try:
            while True:
                buf = proc.stdout.read(self.frame_bytes)
                if len(buf) < self.frame_bytes:
                    break
                yield np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 3)
        finally:
            proc.stdout.close()
            err = proc.stderr.read().decode(errors="replace")
            rc = proc.wait()
            if rc not in (0, None) and rc != -13:
                LOG.warning("decoder exit %s: %s", rc, err[-400:])


@dataclass
class EncodeSettings:
    video_codec: str = "auto"         # auto -> container default (libx264 / libvpx-vp9); or h264_nvenc, libx265, ...
    crf: int = 18                     # x264/x265 quality (lower = better)
    preset: str = "fast"              # x264 fast: same SSIM/PSNR as medium on our bench, ~18% faster
    vp9_crf: int = 24
    vp9_cpu_used: int = 4
    nvenc_cq: int = 19
    nvenc_preset: str = "p5"
    prefer_nvenc: bool = False        # auto codec: use h264_nvenc instead of libx264 when NVENC is available
    webm_codec: str = "auto"          # auto: av1_nvenc if available (7.7x faster than VP9, equal SSIM), else
                                      # libvpx-vp9; set libvpx-vp9 for players without AV1 (old Safari)
    av1_cq: int = 28
    vp9_tile_columns: int = 2         # log2 tile columns (parallelism); 2 = 4 tiles at 1080p
    threads: int = 0                  # encoder threads (0 = ffmpeg/libvpx default: all cores)
    pix_fmt: str = "auto"             # auto -> yuv420p (yuv444p if odd dimensions)
    extra_args: list[str] = field(default_factory=list)


def output_plan(info: VideoInfo, output: Path) -> dict:
    """Decide muxer/codecs for the output container and record any conversion."""
    ext = output.suffix.lower()
    if ext not in CONTAINERS:
        raise MediaError(f"Unsupported output container {ext}; use one of {sorted(CONTAINERS)}")
    muxer, vcodec, copyable, fallback = CONTAINERS[ext]
    audio_plan, conversions = [], []
    for a in info.audio:
        if a.codec in copyable:
            audio_plan.append((a, "copy"))
        else:
            audio_plan.append((a, fallback))
            conversions.append(f"audio stream {a.index}: {a.codec} -> {fallback} (not supported in {ext})")
    if info.path.suffix.lower() != ext:
        conversions.append(f"container: {info.path.suffix.lower()} -> {ext}")
    return {"muxer": muxer, "default_video_codec": vcodec, "audio": audio_plan, "conversions": conversions}


def nvenc_available(codec: str = "h264_nvenc") -> bool:
    key = "enc:" + codec
    if key not in _HWACCEL_CACHE:
        try:
            r = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=256x144:rate=5:duration=0.4",
                                "-c:v", codec, "-f", "null", "-"], capture_output=True, timeout=30)
            _HWACCEL_CACHE[key] = r.returncode == 0
        except Exception:
            _HWACCEL_CACHE[key] = False
    return _HWACCEL_CACHE[key]


def encode_args(info: VideoInfo, output: Path, settings: EncodeSettings, plan: dict) -> tuple[list[str], str, str]:
    """Output-side ffmpeg args (audio map from input #1, video codec, colour, muxer). Returns (args, vcodec, pix)."""
    vcodec = plan["default_video_codec"] if settings.video_codec == "auto" else settings.video_codec
    pix = settings.pix_fmt
    if pix == "auto":
        pix = "yuv420p" if info.width % 2 == 0 and info.height % 2 == 0 else "yuv444p"
    if settings.video_codec == "auto" and output.suffix.lower() == ".webm":
        wc = settings.webm_codec
        if wc == "auto":
            wc = "av1_nvenc" if pix == "yuv420p" and nvenc_available("av1_nvenc") else "libvpx-vp9"
        vcodec = wc
    if settings.video_codec == "auto" and vcodec == "libx264" and settings.prefer_nvenc and nvenc_available("h264_nvenc"):
        vcodec = "h264_nvenc"
    fps = f"{info.fps.numerator}/{info.fps.denominator}"
    cmd: list[str] = []
    for i, (a, codec) in enumerate(plan["audio"]):
        cmd += ["-map", f"1:{a.index}", f"-c:a:{i}", codec]
        if a.language:
            cmd += [f"-metadata:s:a:{i}", f"language={a.language}"]
    thr = ["-threads", str(settings.threads)] if settings.threads else []
    if vcodec == "libvpx-vp9":
        cmd += ["-c:v", vcodec, "-crf", str(settings.vp9_crf), "-b:v", "0", "-row-mt", "1", "-deadline", "good",
                "-cpu-used", str(settings.vp9_cpu_used), "-tile-columns", str(settings.vp9_tile_columns),
                "-threads", str(settings.threads or min(16, os.cpu_count() or 4))]
    elif vcodec.endswith("_nvenc"):
        cq = settings.av1_cq if vcodec == "av1_nvenc" else settings.nvenc_cq
        cmd += ["-c:v", vcodec, "-preset", settings.nvenc_preset, "-tune", "hq", "-rc", "vbr",
                "-cq", str(cq), "-b:v", "0", "-spatial-aq", "1"]
        if vcodec in ("h264_nvenc", "hevc_nvenc"):
            cmd += ["-temporal-aq", "1", "-bf", "3", "-b_ref_mode", "middle"]
    elif vcodec in ("libx264", "libx265"):
        cmd += ["-c:v", vcodec, "-crf", str(settings.crf), "-preset", settings.preset] + thr
    else:
        cmd += ["-c:v", vcodec, "-q:v", "2"] + thr
    cmd += ["-pix_fmt", pix, "-fps_mode", "passthrough"]
    for k, flag in (("color_space", "-colorspace"), ("color_primaries", "-color_primaries"),
                    ("color_transfer", "-color_trc"), ("color_range", "-color_range")):
        if k in info.color:
            cmd += [flag, info.color[k]]
    cmd += ["-map_metadata", "1", "-map_chapters", "1"]
    if plan["muxer"] in ("mp4", "mov"):
        cmd += ["-movflags", "+faststart"]
    cmd += settings.extra_args + ["-f", plan["muxer"], str(output)]
    return cmd, vcodec, pix


class FrameWriter:
    """Encode BGR frames from a pipe and mux the source audio streams in the same ffmpeg process."""

    def __init__(self, info: VideoInfo, output: Path, settings: EncodeSettings):
        plan = output_plan(info, output)
        self.plan = plan
        fps = f"{info.fps.numerator}/{info.fps.denominator}"
        out_args, vcodec, pix = encode_args(info, output, settings, plan)
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{info.width}x{info.height}", "-r", fps, "-i", "pipe:0", "-i", str(info.path),
               "-map", "0:v:0", *out_args]
        self.cmd, self.video_codec, self.pix_fmt = cmd, vcodec, pix
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        self.frames = 0

    def write(self, frame: np.ndarray) -> None:
        try:
            self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        except BrokenPipeError as exc:
            err = self.proc.stderr.read().decode(errors="replace")
            raise MediaError(f"Encoder stopped: {err[-800:]}") from exc
        self.frames += 1

    def close(self) -> None:
        self.proc.stdin.close()
        err = self.proc.stderr.read().decode(errors="replace")
        if self.proc.wait() != 0:
            raise MediaError(f"Encoding failed: {err[-800:]}")


def box_runs(boxes: list) -> list[tuple[int, int, tuple[int, int, int, int]]]:
    """Collapse per-frame boxes into runs (start, end_inclusive, box) of identical boxes."""
    runs: list = []
    for i, b in enumerate(boxes):
        if b is None:
            continue
        b = tuple(int(v) for v in b)
        if runs and runs[-1][1] == i - 1 and runs[-1][2] == b:
            runs[-1] = (runs[-1][0], i, b)
        else:
            runs.append((i, i, b))
    return runs


class NativeRender:
    """Single ffmpeg process: decode -> mask filter (frame-indexed enable) -> encode, audio muxed from the source.

    `mask` is a masking.MaskSettings (solid -> drawbox chain; blur/pixelate -> crop+effect+alpha overlay graph)
    or, for backwards compatibility, an RGB tuple (opaque solid fill).

    Equivalent to the Python pipe render for runs of constant boxes but avoids piping raw frames twice.
    `progress(frames_done)` is called from ffmpeg's -progress output; `cancel()` -> process killed.
    """

    def __init__(self, info: VideoInfo, runs: list, output: Path, settings: EncodeSettings,
                 mask=(255, 255, 255), hwaccel: str = "none"):
        from .masking import MaskSettings, native_filter
        if not isinstance(mask, MaskSettings):  # legacy call style: an RGB colour -> opaque solid fill
            mask = MaskSettings(type="solid", color=list(mask))
        self.plan = output_plan(info, output)
        out_args, self.video_codec, self.pix_fmt = encode_args(info, output, settings, self.plan)
        text, complex_graph = native_filter(runs, mask, (info.width, info.height))
        self.mask_filter = "complex" if complex_graph else "drawbox"
        self.filter_script = output.with_name(output.name + ".filters.txt")
        self.filter_script.write_text(text)
        vf = (["-filter_complex_script", str(self.filter_script), "-map", "[vout]"] if complex_graph
              else ["-filter_script:v", str(self.filter_script), "-map", "0:v:0"])
        self.cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-progress", "pipe:1", "-nostats",
                    *decode_args(hwaccel), "-i", str(info.path), "-i", str(info.path), *vf, *out_args]
        self.frames = 0

    def run(self, progress=None, cancel=None) -> int:
        proc = subprocess.Popen(self.cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            for line in proc.stdout:
                if line.startswith("frame="):
                    try:
                        self.frames = int(line.split("=", 1)[1])
                    except ValueError:
                        pass
                    if progress:
                        progress(self.frames)
                if cancel and cancel():
                    proc.kill()
                    proc.wait()
                    raise InterruptedError("render cancelled")
            err = proc.stderr.read()
            if proc.wait() != 0:
                raise MediaError(f"Native render failed: {err[-800:]}")
        finally:
            if proc.poll() is None:
                proc.kill()
            self.filter_script.unlink(missing_ok=True)
        return self.frames


def stream_copy(src: Path, dst: Path) -> None:
    """Copy all streams unchanged (used when no logo is verified)."""
    _run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(src), "-map", "0", "-c", "copy", str(dst)],
         f"Cannot copy {src}")


def _decode_messages(path: Path, audio_only: bool = False) -> tuple[int, set[str]]:
    import re

    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a?" if audio_only else "0", "-f", "null", "-"]
    p = subprocess.run(cmd, capture_output=True, text=True)
    msgs = {re.sub(r" @ 0x[0-9a-f]+", "", line).strip() for line in p.stderr.splitlines() if line.strip()}
    return p.returncode, msgs


def frames_at(path: Path, idxs: list[int], w: int, h: int) -> dict[int, np.ndarray]:
    """Decoded frames number `idxs` (0-based, decode order as the pipeline counts them) as BGR, in one decode pass."""
    want = sorted(set(int(i) for i in idxs))
    if not want:
        return {}
    expr = "+".join(f"eq(n\\,{i})" for i in want)
    p = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v:0", "-vf", f"select={expr}",
                        "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"], capture_output=True)
    fb = w * h * 3
    n = min(len(want), len(p.stdout) // fb)
    return {want[k]: np.frombuffer(p.stdout[k * fb:(k + 1) * fb], np.uint8).reshape(h, w, 3) for k in range(n)}


def validate_output(src: VideoInfo, out_path: Path, frames_written: int, mask_checks: list[tuple[int, tuple]] | None,
                    color=(255, 255, 255), full_decode: bool = True) -> dict:
    """Check playability, geometry, frame count, duration, audio streams/duration and mask pixels."""
    res: dict = {"ok": True, "errors": [], "warnings": []}
    try:
        out = probe(out_path)
    except MediaError as exc:
        return {"ok": False, "errors": [f"probe failed: {exc}"], "warnings": []}
    res["output"] = out.to_dict()
    if (out.width, out.height) != (src.width, src.height):
        res["errors"].append(f"resolution {out.width}x{out.height} != source {src.width}x{src.height}")
    if out.frames != frames_written:
        res["errors"].append(f"frame count {out.frames} != frames written {frames_written}")
    if frames_written != src.frames:
        res["warnings"].append(f"decoded {frames_written} frames, source reports {src.frames}")
    tol = max(0.1, 2.5 / float(src.fps))
    if abs(out.duration - src.duration) > tol:
        res["warnings"].append(f"video duration {out.duration:.3f}s vs source {src.duration:.3f}s")
    if abs(float(out.fps) - float(src.fps)) > 0.01:
        res["errors"].append(f"fps {float(out.fps):.3f} != source {float(src.fps):.3f}")
    if len(out.audio) != len(src.audio):
        res["errors"].append(f"audio streams {len(out.audio)} != source {len(src.audio)}")
    for a_src, a_out in zip(src.audio, out.audio):
        if a_src.duration and a_out.duration and abs(a_src.duration - a_out.duration) > 0.25:
            res["warnings"].append(f"audio duration {a_out.duration:.2f}s vs source {a_src.duration:.2f}s")
    if full_decode:
        rc, msgs = _decode_messages(out_path)
        res["decode_messages"] = sorted(msgs)[:20]
        if rc != 0:
            res["errors"].append("full decode failed")
        elif msgs:
            # Some decoder messages are emitted for perfectly valid streams (e.g. FFmpeg 8 Opus
            # "Error parsing Opus packet header"). Only messages NOT also produced by the source count.
            _, src_msgs = _decode_messages(src.path, audio_only=True)
            new = msgs - src_msgs
            if new:
                res["errors"].append(f"full decode reported errors not present in source: {sorted(new)[:5]}")
            else:
                res["warnings"].append("decoder messages also emitted by the source (benign baseline)")
    if mask_checks:
        from .masking import MaskSettings, check_region
        m = color if isinstance(color, MaskSettings) else MaskSettings(type="solid", color=list(color))
        need_src = not m.is_opaque_solid
        sampled, details = [], []
        idxs = [i for i, _ in mask_checks]
        out_frames = frames_at(out_path, idxs, out.width, out.height)
        src_frames = frames_at(src.path, idxs, src.width, src.height) if need_src else {}
        for idx, box in mask_checks:
            fr = out_frames.get(idx)
            if fr is None:
                continue
            x1, y1, x2, y2 = box
            # inner region (avoid chroma-subsampling bleed at edges)
            ix, iy = max(1, (x2 - x1) // 6), max(1, (y2 - y1) // 6)
            reg = fr[y1 + iy:y2 - iy, x1 + ix:x2 - ix]
            if not reg.size:
                continue
            sreg = None
            if need_src:
                sf = src_frames.get(idx)
                sreg = sf[y1 + iy:y2 - iy, x1 + ix:x2 - ix] if sf is not None else None
            c = check_region(reg, sreg, m)
            details.append({"frame": idx, **c})
            if c["metric"] == "mean_abs_error":
                sampled.append(c["value"])
        if m.type == "solid":
            res["mask_pixel_mean_abs_error"] = sampled
            if sampled and max(sampled) > 12:
                res["errors"].append(f"mask region not solid color in output (mean abs error {max(sampled):.1f})"
                                     if m.opacity >= 1 else f"mask region does not match the {m.opacity:g} opacity "
                                     f"blend (mean abs error {max(sampled):.1f})")
        else:
            ratios = [d["value"] for d in details if d["value"] is not None]
            res["mask_detail_ratio"] = ratios
            if any(not d["ok"] for d in details):
                res["errors"].append(f"mask region not obscured by {m.type} (detail ratio {max(ratios):.2f} > 0.9)")
        res["mask_checks"] = details
    res["ok"] = not res["errors"]
    return res
