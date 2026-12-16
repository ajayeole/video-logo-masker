import shutil
import subprocess
from pathlib import Path

import pytest

from video_logo_masker.studio import jobs
from video_logo_masker.studio.settings import REPO, Settings


@pytest.fixture
def studio(tmp_path, monkeypatch):
    """Isolated Studio settings (tmp home, tmp GPU lock, VRAM check off) + cleanup of test hooks."""
    monkeypatch.setenv("VLM_GPU_LOCK", str(tmp_path / "gpu.lock"))
    monkeypatch.delenv("ROBOFLOW_API_KEY", raising=False)
    (tmp_path / "models").mkdir()
    (tmp_path / "inputs").mkdir()
    s = Settings(repo=REPO, home=tmp_path / "home", asset_root=tmp_path,
                 pipeline_config=REPO / "configs" / "mvp_pipeline.yaml", train_config=REPO / "configs" / "mvp_train.yaml",
                 output_dir=tmp_path / "out", model_dirs=[tmp_path / "models"], run_dirs=[tmp_path / "runs"],
                 dataset_dirs=[tmp_path / "linked"], input_dirs=[tmp_path / "inputs"],
                 gpu={"index": 0, "check_vram": False, "vram_train_mb": 1, "vram_eval_mb": 1, "vram_video_mb": 1,
                      "poll_s": 0.2},
                 api={"host": "127.0.0.1", "port": 0})
    s.home.mkdir()
    yield s
    jobs.DETECTOR_FACTORY = None
    jobs.TRAINING_JOB_CLS = jobs.services.TrainingJob
    jobs.EVAL_JOB_CLS = jobs.services.EvalJob
    jobs.COMPARE_JOB_CLS = jobs.services.CompareJob
    jobs.BUILD_JOB_CLS = jobs.services.DatasetBuildJob


BOX = (250, 20, 310, 50)


def make_video(path: Path, seconds: int = 3, fps: int = 25) -> Path:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not available")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size=320x240:rate={fps}:duration={seconds}",
                    "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
                    "-vf", f"drawbox=x={BOX[0]}:y={BOX[1]}:w={BOX[2]-BOX[0]}:h={BOX[3]-BOX[1]}:color=red@0.8:t=fill",
                    "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(path)], check=True)
    return path


def make_yolo_folder(root: Path, n_train: int = 6, n_val: int = 2) -> Path:
    """Roboflow-style export: train/images, train/labels, valid/... with 2 original classes and a polygon row."""
    from PIL import Image
    import random
    rng = random.Random(0)
    (root).mkdir(parents=True, exist_ok=True)
    (root / "data.yaml").write_text("names: ['cnn', 'bbc']\nnc: 2\n")
    for split, n in (("train", n_train), ("valid", n_val)):
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)
        for i in range(n):
            im = Image.new("RGB", (64, 48), (rng.randrange(255), rng.randrange(255), rng.randrange(255)))
            for _ in range(30):
                im.putpixel((rng.randrange(64), rng.randrange(48)), (255, 255, 255))
            im.save(root / split / "images" / f"{split}_{i}.jpg")
            rows = ["0 0.5 0.5 0.2 0.2", "1 0.1 0.1 0.3 0.1 0.3 0.3 0.1 0.3"] if i % 3 else []
            (root / split / "labels" / f"{split}_{i}.txt").write_text("\n".join(rows))
    return root
