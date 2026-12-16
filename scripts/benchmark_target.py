"""Measure the reference CLI on four reproducible, static-logo workload sizes."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

SCENARIOS = {
    "small": (1280, 720, 60),
    "medium": (1920, 1080, 600),
    "large": (1920, 1080, 3600),
    "high_resolution": (3840, 2160, 600),
}


def run(name: str, fps: int, work: Path, reference: Path) -> dict[str, object]:
    width, height, seconds = SCENARIOS[name]
    source, output = work / "source.mp4", work / "output.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-nostdin", "-n", "-filter_complex_threads", "1",
        "-f", "lavfi", "-i", f"color=0x353535:s={width}x{height}:r={fps}:d={seconds}",
        "-i", str(reference), "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
        "-filter_complex", "[0:v][1:v]overlay=48:64[v]",
        "-map", "[v]", "-map", "2:a", "-c:v", "libx264", "-threads:v", "4",
        "-preset", "ultrafast", "-g", str(fps * 2), "-c:a", "aac", str(source),
    ], check=True)
    resources = work / "resources.txt"
    process = subprocess.run([
        "/usr/bin/time", "-o", str(resources), "-f", "%e %U %S %M",
        sys.executable, "-m", "video_logo_masker.cli.commands", "process-target",
        "--input", str(source), "--output", str(output), "--reference", str(reference),
    ], check=True, stdout=subprocess.PIPE, text=True,
        env={**os.environ, "OPENCV_FOR_THREADS_NUM": "2"})
    metrics = json.loads(process.stdout)
    metrics.pop("output")
    wall, user, system, peak = map(float, resources.read_text().split())
    if metrics["frames_processed"] != seconds * fps or metrics["masked_frames"] != seconds * fps:
        raise RuntimeError(f"{name} did not mask every scheduled frame: {metrics}")
    with source.open("rb") as stream:
        source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "width": width, "height": height, "fps": fps, "duration_seconds": seconds,
        "input_sha256": source_hash, "output_bytes": output.stat().st_size,
        "wall_seconds": wall, "cpu_seconds": user + system,
        "mean_cpu_percent": round((user + system) / wall * 100, 1),
        "peak_process_rss_kib": int(peak), **metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fps", type=int, default=5)
    parser.add_argument("--scenario", choices=SCENARIOS, action="append")
    args = parser.parse_args()
    if args.fps < 1:
        parser.error("--fps must be positive")
    rng = np.random.default_rng(2026)
    image = cv2.resize(rng.integers(32, 224, (12, 18), dtype=np.uint8), (108, 72),
                       interpolation=cv2.INTER_NEAREST)
    cpu = next(
        (line.partition(":")[2].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
         if line.startswith("model name")),
        platform.processor(),
    )
    print(json.dumps({
        "host": {"cpu": cpu, "platform": platform.platform(), "python": platform.python_version()},
        "packages": {name: version(name) for name in ("av", "numpy", "opencv-python-headless")},
        "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
        "reference_pixel_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
    }), flush=True)
    for name in args.scenario or SCENARIOS:
        with TemporaryDirectory(prefix="logo-target-benchmark-") as directory:
            work = Path(directory)
            reference = work / "target.png"
            if not cv2.imwrite(str(reference), image):
                raise RuntimeError("Cannot write benchmark reference")
            print(json.dumps({"scenario": name, **run(name, args.fps, work, reference)}), flush=True)


if __name__ == "__main__":
    main()
