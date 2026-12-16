"""Unified MVP path: decode -> sample -> YOLO detect -> temporal verify/track -> mask (solid/blur/pixelate) -> encode
-> validate.

One code path serves single-video and batch processing. Per-video failures are isolated in batch mode.
"""
from __future__ import annotations

import json
import logging
import os
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from . import media
from .masking import MaskSettings, pad_boxes
from .temporal import OnlineTracker, TemporalConfig, build_timeline, group_sites, select_target, sites_to_verify

LOG = logging.getLogger(__name__)
REPO = Path(__file__).resolve().parents[3]

ProgressFn = Callable[[dict], None]
CancelFn = Callable[[], bool]


class Cancelled(Exception):
    """Raised when the caller's cancel hook returns True; partial outputs are removed."""


class _Hooks:
    """Progress/cancel plumbing shared by CLI, batch and GUI/worker callers."""

    def __init__(self, progress: ProgressFn | None, cancel: CancelFn | None, video: str, every: int = 25):
        self.progress, self.cancel, self.video, self.every = progress, cancel, video, every

    def emit(self, stage: str, done: int | None = None, total: int | None = None, **extra) -> None:
        if self.progress:
            ev = {"video": self.video, "stage": stage, "done": done, "total": total,
                  "fraction": round(done / total, 4) if done is not None and total else None, **extra}
            try:
                self.progress(ev)
            except Exception:  # a broken UI callback must not kill processing
                LOG.exception("progress callback failed")

    def tick(self, stage: str, i: int, total: int) -> None:
        if self.cancel and self.cancel():
            raise Cancelled(f"cancelled during {stage} at frame {i}")
        if i % self.every == 0:
            self.emit(stage, i, total)


@dataclass
class PipelineConfig:
    detector: dict = field(default_factory=lambda: {"weights": "models/logo_watermark_yolo11s_v1.pt", "device": "auto",
                                                    "imgsz": 960, "conf": 0.2, "iou": 0.5, "half": True,
                                                    "max_det": 20, "batch_size": 16})
    sample_every_n_frames: int = 2
    template_downscale: int = 1
    decode_hwaccel: str = "none"                           # none (fastest here: NVDEC download costs more) | auto | cuda
    render_mode: str = "auto"                              # auto | native (ffmpeg drawbox) | pipe (python frames)
    native_max_runs: int = 400                             # auto: use native render up to this many box runs
    temporal: TemporalConfig = field(default_factory=TemporalConfig)
    mask: MaskSettings = field(default_factory=MaskSettings)  # type solid|blur|pixelate, color, opacity, ... padding
    mask_color: tuple[int, int, int] = (255, 255, 255)     # legacy alias of mask.color (RGB); kept in sync on load
    output_dir: str = "data/output/mvp"
    output_suffix: str = "_masked"
    output_container: str = "same"                         # same | mp4 | mkv | mov | webm | avi
    encode: media.EncodeSettings = field(default_factory=media.EncodeSettings)
    no_target_action: str = "copy"                         # copy (stream copy, untouched) | skip
    overwrite: bool = False
    validate_full_decode: bool = True
    mask_check_samples: int = 5
    diagnostics: bool = True                               # write <output>.diagnostics.json (timeline, tracks, sites)

    @classmethod
    def load(cls, path: str | Path | None, overrides: dict | None = None) -> "PipelineConfig":
        raw = yaml.safe_load(Path(path).read_text()) if path else {}
        raw = raw or {}
        for k, v in (overrides or {}).items():  # dotted keys: temporal.min_hits=4
            node = raw
            parts = k.split(".")
            for p in parts[:-1]:
                node = node.setdefault(p, {})
            node[parts[-1]] = v
        cfg = cls()
        legacy_color = None
        for k, v in raw.items():
            if k == "temporal":
                cfg.temporal = TemporalConfig.from_dict(v)
            elif k == "encode":
                cfg.encode = media.EncodeSettings(**v)
            elif k == "detector":
                cfg.detector = {**cfg.detector, **v}
            elif k == "mask":
                cfg.mask = MaskSettings.from_dict(v)
            elif k == "mask_color":   # legacy key: an explicit mask_color wins over mask.color
                legacy_color = v
            elif hasattr(cfg, k):
                setattr(cfg, k, v)
            else:
                raise ValueError(f"Unknown pipeline setting: {k}")
        if legacy_color is not None:
            cfg.mask.color = list(MaskSettings(color=legacy_color).rgb)
        cfg.mask.validate()
        cfg.mask_color = cfg.mask.rgb
        if cfg.sample_every_n_frames < 1:
            raise ValueError("sample_every_n_frames must be >= 1")
        if cfg.render_mode not in ("auto", "native", "pipe"):
            raise ValueError("render_mode must be auto, native or pipe")
        if cfg.no_target_action not in ("copy", "skip"):
            raise ValueError("no_target_action must be 'copy' or 'skip'")
        return cfg


def resolve(p: str | Path) -> Path:
    p = Path(os.path.expanduser(str(p)))
    return p if p.is_absolute() else (REPO / p)


def output_path_for(src: Path, cfg: PipelineConfig, output: Path | None = None) -> Path:
    if output is not None:
        return output
    ext = src.suffix.lower() if cfg.output_container == "same" else "." + cfg.output_container.lstrip(".")
    if ext not in media.CONTAINERS:  # e.g. .flv/.ts input: re-encode into MKV and report it
        ext = ".mkv"
    return resolve(cfg.output_dir) / f"{src.stem}{cfg.output_suffix}{ext}"


def build_detector(cfg: PipelineConfig):
    from .detector import YoloLogoDetector

    d = dict(cfg.detector)
    return YoloLogoDetector(resolve(d.pop("weights")), **d)


def analyze(info: media.VideoInfo, detector, cfg: PipelineConfig, hooks: _Hooks | None = None) -> dict:
    """Pass 1: sampled detection + online tracking; returns target timeline and diagnostics."""
    import cv2

    tracker = OnlineTracker(cfg.temporal, float(info.fps))
    stride = cfg.sample_every_n_frames
    bs = int(cfg.detector.get("batch_size", 16))
    buf_frames, buf_idx = [], []
    det_count = sampled = 0
    t_det = 0.0
    n = 0
    det_log: list = []

    def flush():
        nonlocal det_count, t_det
        t0 = time.time()
        results = detector.detect(buf_frames, buf_idx)
        t_det += time.time() - t0
        for fr, idx, dets in zip(buf_frames, buf_idx, results):
            det_count += len(dets)
            if cfg.diagnostics:
                det_log.append((idx, [tuple(map(float, d)) for d in dets]))
            gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if cfg.temporal.template_tracking else None
            tracker.update(idx, dets, gray)
        buf_frames.clear()
        buf_idx.clear()

    for n, frame in enumerate(media.FrameReader(info, hwaccel=cfg.decode_hwaccel)):
        if hooks:
            hooks.tick("analyze", n, info.frames)
        if n % stride == 0:
            buf_frames.append(frame.copy())
            buf_idx.append(n)
            sampled += 1
            if len(buf_frames) >= bs:
                flush()
    if buf_frames:
        flush()
    frames_decoded = n + 1 if sampled else 0
    fps, fsize = float(info.fps), (info.width, info.height)
    sites = group_sites(tracker.tracks, fps, cfg.temporal, fsize)
    to_verify = sites_to_verify(sites, cfg.temporal)
    verify_diag, t_verify = None, 0.0
    if to_verify and frames_decoded:
        from .verify import verify_sites
        t0 = time.time()
        verify_diag = verify_sites(info, to_verify, frames_decoded, cfg.temporal, hooks, hwaccel=cfg.decode_hwaccel)
        t_verify = time.time() - t0
    target = select_target(tracker.tracks, fps, cfg.temporal, fsize, sites, frames_decoded)
    boxes, segments = (build_timeline(target.obs, frames_decoded, float(info.fps), (info.width, info.height), cfg.temporal)
                       if target else ([None] * frames_decoded, []))
    boxes = pad_boxes(boxes, cfg.mask.padding_px, (info.width, info.height))  # mask.padding_px (default 0: no-op)
    site_summaries = [s.summary() | {"final_score": round(s.final_score(cfg.temporal, frames_decoded), 3),
                                     "is_target": False} for s in sites[:20]]
    diag = None
    if cfg.diagnostics:
        from . import diagnostics
        diag = diagnostics.build(tracker.tracks, sites, target, boxes, det_log, frames_decoded, fps, stride)
        diag["mask"] = cfg.mask.describe()
    return {"frames_decoded": frames_decoded, "frames_sampled": sampled, "raw_detections": det_count,
            "detector_seconds": round(t_det, 2), "tracker": tracker.stats, "target": target, "boxes": boxes,
            "verify": verify_diag, "verify_seconds": round(t_verify, 2),
            "segments": segments, "diagnostics": diag, "site_summaries": site_summaries}


def render(info: media.VideoInfo, boxes: list, out_tmp: Path, cfg: PipelineConfig,
           hooks: _Hooks | None = None):
    """Pass 2: apply the mask (cfg.mask) and encode with original audio. Returns (frames_written, writer).

    native: one ffmpeg process (decode -> mask filter per run of identical boxes -> encode); pipe: Python frames.
    Both renderers use the same mask semantics (masking.native_filter / masking.apply_frame).
    """
    runs = media.box_runs(boxes)
    mode = cfg.render_mode
    if mode == "auto":
        mode = "native" if len(runs) <= cfg.native_max_runs else "pipe"
    if mode == "native":
        nr = media.NativeRender(info, runs, out_tmp, cfg.encode, cfg.mask, cfg.decode_hwaccel)
        total = len(boxes)

        def prog(done):
            if hooks:
                hooks.emit("render", done, total)

        try:
            written = nr.run(prog, (lambda: hooks.cancel()) if hooks and hooks.cancel else None)
        except InterruptedError as exc:
            raise Cancelled(str(exc)) from exc
        nr.mode = "native"
        return written, nr
    from .masking import apply_frame, union_region
    writer = media.FrameWriter(info, out_tmp, cfg.encode)
    writer.mask_filter = "python"
    color = np.array(cfg.mask.rgb[::-1], np.uint8)  # BGR
    fast_solid = cfg.mask.is_opaque_solid
    union = union_region(runs, (info.width, info.height)) if runs and not fast_solid else None
    written = 0
    try:
        for i, frame in enumerate(media.FrameReader(info, hwaccel=cfg.decode_hwaccel)):
            if hooks:
                hooks.tick("render", i, len(boxes))
            box = boxes[i] if i < len(boxes) else None
            if box is not None:
                if fast_solid:
                    frame = frame.copy()
                    x1, y1, x2, y2 = box
                    frame[y1:y2, x1:x2] = color
                else:
                    frame = apply_frame(frame, box, cfg.mask, union)
            writer.write(frame)
            written += 1
    finally:
        writer.close()
    writer.mode = "pipe"
    return written, writer


def process_video(src: Path, cfg: PipelineConfig, detector, output: Path | None = None,
                  progress: ProgressFn | None = None, cancel: CancelFn | None = None) -> dict:
    """Mask one video. `progress(event_dict)` receives stage/frame updates; `cancel()` returning True aborts
    (raises Cancelled, removes partial output). Returns a structured report (also written as JSON)."""
    t_start = time.time()
    src = Path(src).resolve()
    out = output_path_for(src, cfg, output).resolve()
    if out == src:
        raise media.MediaError("Output path equals input path; refusing to overwrite the source video")
    report_path = out.with_name(out.name + ".report.json")
    if out.exists() and not cfg.overwrite:
        return {"input": str(src), "output": str(out), "status": "skipped_exists"}
    out.parent.mkdir(parents=True, exist_ok=True)
    hooks = _Hooks(progress, cancel, str(src))
    hooks.emit("probe")
    info = media.probe(src)
    LOG.info("%s: %dx%d %.3f fps %d frames %.1fs, %d audio", src.name, info.width, info.height, float(info.fps),
             info.frames, info.duration, len(info.audio))
    tmp = out.with_name(f".{out.stem}.partial{out.suffix}")
    try:
        return _process(src, out, info, cfg, detector, hooks, tmp, report_path, t_start)
    except Cancelled:
        if tmp.exists():
            tmp.unlink()
        hooks.emit("cancelled")
        raise
    except Exception as exc:
        if tmp.exists():
            tmp.unlink()
        hooks.emit("error", error=str(exc))
        raise


def _process(src, out, info, cfg, detector, hooks, tmp, report_path, t_start) -> dict:
    torch = None
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        torch = None
    gpu_peak = None
    t0 = time.time()
    a = analyze(info, detector, cfg, hooks)
    t_analyze = time.time() - t0
    target = a["target"]
    report = {"input": str(src), "output": str(out), "source": info.to_dict(), "config": {
        "sample_every_n_frames": cfg.sample_every_n_frames, "temporal": cfg.temporal.__dict__,
        "mask_color_rgb": list(cfg.mask_color), "mask": cfg.mask.describe(), "detector": detector.describe()},
        "analysis": {k: a[k] for k in ("frames_decoded", "frames_sampled", "raw_detections", "detector_seconds", "tracker",
                                       "verify", "verify_seconds")},
        "sites": target.sites if target else a.get("site_summaries", []), "tracks": target.candidates if target else [], "segments": a["segments"]}
    if a.get("diagnostics") is not None:
        dpath = out.with_name(out.name + ".diagnostics.json")
        dpath.write_text(json.dumps(a["diagnostics"]))
        report["diagnostics_file"] = str(dpath)
    if target is None:
        report["status"] = "no_logo_verified"
        if cfg.no_target_action == "copy":
            media.stream_copy(src, tmp)
            os.replace(tmp, out)
            report["output_note"] = "no verified logo: streams copied unchanged"
        else:
            report["output"] = None
    else:
        masked = sum(1 for b in a["boxes"] if b is not None)
        report["target"] = {"track_ids": target.track_ids, "score": round(target.score, 3), "detector_hits": target.hits,
                            "merged_reappearances": target.merged_reappearances, "masked_frames": masked,
                            "masked_fraction": round(masked / max(1, a["frames_decoded"]), 4)}
        t1 = time.time()
        hooks.emit("render", 0, a["frames_decoded"])
        written, writer = render(info, a["boxes"], tmp, cfg, hooks)
        t_render = time.time() - t1
        report["encode"] = {"video_codec": writer.video_codec, "pix_fmt": writer.pix_fmt, "render_mode": writer.mode,
                            "mask_filter": getattr(writer, "mask_filter", None),
                            "decode_hwaccel": cfg.decode_hwaccel,
                            "audio": [f"{x.codec}->{c}" for x, c in writer.plan["audio"]],
                            "conversions": writer.plan["conversions"]}
        masked_idx = [i for i, b in enumerate(a["boxes"]) if b is not None]
        checks = []
        if masked_idx and cfg.mask_check_samples:
            picks = np.linspace(0, len(masked_idx) - 1, min(cfg.mask_check_samples, len(masked_idx))).astype(int)
            checks = [(masked_idx[p], a["boxes"][masked_idx[p]]) for p in picks]
        hooks.emit("validate")
        val = media.validate_output(info, tmp, written, checks, cfg.mask, cfg.validate_full_decode)
        report["validation"] = val
        if not val["ok"]:
            report["status"] = "failed_validation"
            failed = out.with_name(f"{out.stem}.FAILED{out.suffix}")
            os.replace(tmp, failed)
            report["output"] = str(failed)
        else:
            os.replace(tmp, out)
            val["output"]["path"] = str(out)
            report["status"] = "masked"
        report["timing"] = {"analyze_s": round(t_analyze, 2), "render_s": round(t_render, 2)}
    if torch is not None and torch.cuda.is_available():
        gpu_peak = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    total = time.time() - t_start
    report.setdefault("timing", {})
    report["timing"].update({"detect_s": a["detector_seconds"], "verify_s": a["verify_seconds"],
                             "decode_track_s": round(max(0.0, t_analyze - a["detector_seconds"] - a["verify_seconds"]), 2),
                             "total_s": round(total, 2),
                             "speed_vs_realtime": round(info.duration / total, 3) if total else None,
                             "processing_fps": round(a["frames_decoded"] / total, 1) if total else None,
                             "gpu_peak_allocated_mb": gpu_peak})
    report_path.write_text(json.dumps(report, indent=1, default=str))
    report["report"] = str(report_path)
    hooks.emit("done", status=report["status"], output=report.get("output"))
    LOG.info("%s -> %s [%s] %.1fs (%.2fx realtime)", src.name, out.name, report["status"], total,
             report["timing"]["speed_vs_realtime"] or 0)
    return report


def collect_inputs(paths: list[str], recursive: bool = False) -> list[Path]:
    files: list[Path] = []
    for p in paths:
        q = Path(p).expanduser()
        if q.is_dir():
            it = q.rglob("*") if recursive else q.iterdir()
            files += sorted(f for f in it if f.is_file() and f.suffix.lower() in media.INPUT_EXTENSIONS)
        elif q.is_file():
            files.append(q)
        else:
            raise FileNotFoundError(p)
    seen, out = set(), []
    for f in files:
        r = f.resolve()
        if r not in seen and "_masked" not in r.stem and ".partial" not in r.name:
            seen.add(r)
            out.append(r)
    return out


def process_batch(inputs: list[Path], cfg: PipelineConfig, detector, summary_path: Path | None = None,
                  progress: ProgressFn | None = None, cancel: CancelFn | None = None) -> dict:
    """Process many videos with one loaded model; one failure does not stop the batch. Re-runs skip finished outputs."""
    results = []
    t0 = time.time()
    for i, src in enumerate(inputs, 1):
        LOG.info("[%d/%d] %s", i, len(inputs), src)
        if cancel and cancel():
            results.append({"input": str(src), "status": "cancelled"})
            continue
        if progress:
            progress({"stage": "batch", "done": i - 1, "total": len(inputs), "video": str(src)})
        try:
            r = process_video(src, cfg, detector, progress=progress, cancel=cancel)
        except Cancelled as exc:
            r = {"input": str(src), "status": "cancelled", "error": str(exc)}
        except Exception as exc:  # isolate per-video failures (corrupt input, codec errors, OOM...)
            LOG.error("failed %s: %s", src, exc)
            r = {"input": str(src), "status": "error", "error": str(exc), "traceback": traceback.format_exc()[-2000:]}
        results.append({k: r.get(k) for k in ("input", "output", "status", "error", "report")} |
                       {"speed_vs_realtime": (r.get("timing") or {}).get("speed_vs_realtime")})
        if summary_path:
            summary_path.write_text(json.dumps({"results": results, "elapsed_s": round(time.time() - t0, 1)}, indent=1))
    counts: dict[str, int] = {}
    for r in results:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    summary = {"results": results, "counts": counts, "elapsed_s": round(time.time() - t0, 1)}
    if summary_path:
        summary_path.write_text(json.dumps(summary, indent=1))
    return summary
