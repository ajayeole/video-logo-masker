"""Command line for the MVP logo masking pipeline.

  python -m video_logo_masker.mvp process INPUT [-o OUTPUT] [--config configs/mvp_pipeline.yaml] [--set k=v ...]
  python -m video_logo_masker.mvp batch INPUT_DIR_OR_FILES... [--output-dir DIR] [--recursive] [--set k=v ...]

Mask style (both commands; defaults from the config's `mask:` section, i.e. solid white):
  --mask-type solid|blur|pixelate  --mask-color '#ff0000'|red  --mask-opacity 0.6
  --blur-strength 20  --pixel-size 16  --mask-padding 6
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import yaml


def _overrides(items: list[str]) -> dict:
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--set expects key=value, got {it!r}")
        k, v = it.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out


MASK_FLAGS = {"mask_type": "mask.type", "mask_color": "mask.color", "mask_opacity": "mask.opacity",
              "blur_strength": "mask.blur_strength", "pixel_size": "mask.pixel_size", "mask_padding": "mask.padding_px"}


def mask_overrides(a: argparse.Namespace) -> dict:
    """--mask-* flags -> dotted config overrides (validated, so a bad value fails before any model loads)."""
    from .masking import MaskSettings
    ov = {key: getattr(a, attr) for attr, key in MASK_FLAGS.items() if getattr(a, attr, None) is not None}
    MaskSettings(**{k.split(".", 1)[1]: v for k, v in ov.items()}).validate()
    return ov


def main(argv: list[str] | None = None) -> int:
    from . import media, pipeline

    ap = argparse.ArgumentParser(prog="python -m video_logo_masker.mvp", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(pipeline.REPO / "configs" / "mvp_pipeline.yaml"))
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override config, e.g. --set temporal.min_hits=4 --set detector.conf=0.3")
    ap.add_argument("--log-file")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--no-gpu-lock", action="store_true", help="do not take the cross-process GPU lease")
    ap.add_argument("--gpu-wait-timeout", type=float, default=None,
                    help="seconds to wait for the GPU if another worker (e.g. training) holds it; default: wait")
    mk = argparse.ArgumentParser(add_help=False)
    g = mk.add_argument_group("mask style (overrides the config's mask: section)")
    g.add_argument("--mask-type", choices=["solid", "blur", "pixelate"])
    g.add_argument("--mask-color", help="solid fill: #rrggbb, #rgb or a name (white, black, red, ...)")
    g.add_argument("--mask-opacity", type=float, help="solid fill opacity, 0 < x <= 1 (default 1 = opaque)")
    g.add_argument("--blur-strength", type=float, help="blur: Gaussian sigma in pixels (default 20)")
    g.add_argument("--pixel-size", type=int, help="pixelate: block size in pixels (default 16)")
    g.add_argument("--mask-padding", type=int, help="extra pixels around the tracked box on every side (default 0)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("process", help="mask one video", parents=[mk])
    p1.add_argument("input")
    p1.add_argument("-o", "--output")
    p2 = sub.add_parser("batch", help="mask many videos (directory and/or files)", parents=[mk])
    p2.add_argument("inputs", nargs="+")
    p2.add_argument("--output-dir")
    p2.add_argument("--recursive", action="store_true")
    p2.add_argument("--summary")
    a = ap.parse_args(argv)
    # paths given on the command line are relative to the current directory (config-file paths: repo root)
    for attr in ("output", "output_dir", "summary", "log_file"):
        if getattr(a, attr, None):
            setattr(a, attr, str(Path(getattr(a, attr)).expanduser().resolve()))
    handlers = [logging.StreamHandler()]
    if a.log_file:
        Path(a.log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(a.log_file))
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", handlers=handlers)
    from . import services
    media.require_tools()
    ov = _overrides(a.set)
    try:
        ov |= mask_overrides(a)
    except ValueError as exc:
        ap.error(str(exc))

    def note(ev: dict) -> None:
        if ev.get("stage") == "gpu_wait":
            logging.getLogger("mvp").info("waiting for GPU (held by %s) %ss", ev.get("holder"), ev.get("waited_s"))

    stop = {"flag": False}

    def _term(signum, frame):  # SIGTERM/SIGINT -> cooperative cancel: partial outputs are removed
        stop["flag"] = True

    import signal
    signal.signal(signal.SIGTERM, _term)
    signal.signal(signal.SIGINT, _term)
    common = dict(config=a.config, overrides=ov, progress=note, cancel=lambda: stop["flag"],
                  gpu_lock=not a.no_gpu_lock, gpu_wait_timeout=a.gpu_wait_timeout)
    if a.cmd == "process":
        out = Path(a.output) if a.output else None
        if out is None:
            cfg = pipeline.PipelineConfig.load(a.config if Path(a.config).exists() else None, ov)
            out = pipeline.output_path_for(Path(a.input).resolve(), cfg)
        s = services.mask_videos([a.input], output=out, **common)
        r = s["results"][0]
        rep = json.loads(Path(r["report"]).read_text()) if r.get("report") and Path(r["report"]).exists() else {}
        print(json.dumps({"status": r["status"], "output": r.get("output"), "report": r.get("report"),
                          "error": r.get("error"), "target": rep.get("target"), "timing": rep.get("timing")},
                         indent=1, default=str))
        return 0 if r["status"] in ("masked", "no_logo_verified", "skipped_exists") else 1
    cfg = pipeline.PipelineConfig.load(a.config if Path(a.config).exists() else None,
                                       ov | ({"output_dir": a.output_dir} if a.output_dir else {}))
    summary_path = Path(a.summary) if a.summary else pipeline.resolve(cfg.output_dir) / "batch_summary.json"
    s = services.mask_videos(a.inputs, output_dir=a.output_dir, recursive=a.recursive, summary_path=summary_path, **common)
    print(json.dumps({"counts": s["counts"], "summary": str(summary_path), "elapsed_s": s["elapsed_s"]}, indent=1))
    return 0 if not s["counts"].get("error") else 2

if __name__ == "__main__":
    sys.exit(main())
