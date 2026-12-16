"""Live machine stats for the dashboard: GPU (nvidia-smi), RAM/CPU (psutil or /proc), disk, GPU lease holder."""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

_cache: dict = {"t": 0.0, "gpu": None}


def gpu_stats(index: int = 0, max_age_s: float = 1.0) -> dict | None:
    if time.time() - _cache["t"] < max_age_s and _cache["gpu"] is not None:
        return _cache["gpu"]
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", f"--id={index}", "--query-gpu=name,memory.used,memory.total,utilization.gpu,"
                              "temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout.strip()
        name, used, total, util, temp, power = [x.strip() for x in out.splitlines()[0].split(",")]
        g = {"name": name, "vram_used_mb": float(used), "vram_total_mb": float(total),
             "vram_free_mb": float(total) - float(used), "util": float(util), "temp_c": float(temp),
             "power_w": float(power) if power not in ("[N/A]", "") else None}
    except Exception as exc:
        g = {"error": str(exc)[:200]}
    _cache.update(t=time.time(), gpu=g)
    return g


def gpu_free_mb(index: int = 0) -> float | None:
    g = gpu_stats(index, max_age_s=0)
    return g.get("vram_free_mb") if g else None


def host_stats(disk_path: str | Path = ".") -> dict:
    try:
        import psutil
        vm = psutil.virtual_memory()
        ram = {"ram_total_mb": vm.total // 2**20, "ram_used_mb": (vm.total - vm.available) // 2**20,
               "ram_percent": vm.percent}
        cpu = psutil.cpu_percent(interval=None)
    except ImportError:
        info = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":")
            info[k] = int(v.split()[0]) // 1024
        ram = {"ram_total_mb": info["MemTotal"], "ram_used_mb": info["MemTotal"] - info["MemAvailable"],
               "ram_percent": round(100 * (1 - info["MemAvailable"] / info["MemTotal"]), 1)}
        cpu = None
    du = shutil.disk_usage(disk_path)
    return {**ram, "cpu_percent": cpu, "cpus": os.cpu_count(), "load1": os.getloadavg()[0],
            "disk_free_gb": round(du.free / 1e9, 1), "disk_total_gb": round(du.total / 1e9, 1)}


def snapshot(gpu_index: int = 0, disk_path: str | Path = ".") -> dict:
    from video_logo_masker.mvp import gpu as lease
    try:
        holder = lease.holder(gpu_index)
    except Exception as exc:
        holder = {"error": str(exc)}
    return {"time": time.time(), "gpu": gpu_stats(gpu_index), "host": host_stats(disk_path), "gpu_lease": holder}
