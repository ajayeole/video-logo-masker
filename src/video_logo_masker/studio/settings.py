"""Studio settings: configs/studio.yaml + environment overrides. No machine-specific paths are hardcoded."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]


def _abs(base: Path, p: str | Path) -> Path:
    p = Path(os.path.expanduser(str(p)))
    return p if p.is_absolute() else (base / p)


@dataclass
class Settings:
    repo: Path
    home: Path
    asset_root: Path
    pipeline_config: Path
    train_config: Path
    output_dir: Path
    model_dirs: list[Path]
    run_dirs: list[Path]
    dataset_dirs: list[Path]
    input_dirs: list[Path]
    gpu: dict = field(default_factory=dict)
    api: dict = field(default_factory=dict)
    python: str = sys.executable

    @property
    def db_path(self) -> Path:
        return self.home / "studio.db"

    def sub(self, name: str) -> Path:
        p = self.home / name
        p.mkdir(parents=True, exist_ok=True)
        return p

    def to_public(self) -> dict:
        return {"repo": str(self.repo), "home": str(self.home), "asset_root": str(self.asset_root),
                "pipeline_config": str(self.pipeline_config), "train_config": str(self.train_config),
                "output_dir": str(self.output_dir), "model_dirs": [str(p) for p in self.model_dirs],
                "dataset_dirs": [str(p) for p in self.dataset_dirs], "input_dirs": [str(p) for p in self.input_dirs],
                "gpu": self.gpu, "python": self.python,
                "roboflow_key_set": bool(os.environ.get("ROBOFLOW_API_KEY"))}


def load(path: str | Path | None = None) -> Settings:
    path = path or os.environ.get("VLM_STUDIO_CONFIG") or (REPO / "configs" / "studio.yaml")
    raw = yaml.safe_load(Path(path).read_text()) if Path(path).exists() else {}
    raw = raw or {}
    home = _abs(REPO, os.environ.get("VLM_STUDIO_HOME") or raw.get("home", "data/studio")).resolve()
    assets = _abs(REPO, os.environ.get("VLM_ASSET_ROOT") or raw.get("asset_root", ".")).resolve()
    gpu = {"index": 0, "check_vram": True, "vram_train_mb": 9000, "vram_eval_mb": 3000, "vram_video_mb": 2500,
           "poll_s": 3, **(raw.get("gpu") or {})}
    s = Settings(
        repo=REPO, home=home, asset_root=assets,
        pipeline_config=_abs(REPO, raw.get("pipeline_config", "configs/mvp_pipeline.yaml")),
        train_config=_abs(REPO, raw.get("train_config", "configs/mvp_train.yaml")),
        output_dir=_abs(REPO, raw.get("output_dir", "data/studio/outputs")),
        model_dirs=[_abs(assets, p) for p in raw.get("model_dirs", ["models"])],
        run_dirs=[_abs(assets, p) for p in raw.get("run_dirs", ["runs/mvp"])],
        dataset_dirs=[_abs(assets, p) for p in raw.get("dataset_dirs", ["datasets/mvp"])],
        input_dirs=[_abs(assets, p) for p in raw.get("input_dirs", ["data/input"])],
        gpu=gpu, api={"host": "127.0.0.1", "port": 8765, **(raw.get("api") or {})})
    s.home.mkdir(parents=True, exist_ok=True)
    return s
