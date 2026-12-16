"""Run real Ultralytics training and score checkpoints in the optional training environment."""

import logging
import math
import platform
import shutil
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter

import yaml

from video_logo_masker.core.exceptions import ConfigurationError, ModelError
from video_logo_masker.training.artifacts import sha256_file, write_json
from video_logo_masker.training.dataset import SPLITS, inspect_dataset
from video_logo_masker.training.settings import TrainingSettings, checked_device

_LOG = logging.getLogger("video_logo_masker.training")
_VAL_CONF = 0.001
_NMS_IOU = 0.7
_CONFUSION_IOU = 0.5


def _versions() -> dict[str, str | None]:
    versions = {}
    for dependency in ("ultralytics", "torch", "torchvision", "numpy", "Pillow", "opencv-python"):
        try:
            versions[dependency] = version(dependency)
        except PackageNotFoundError:
            versions[dependency] = None
    return versions


def _backend(device: str):
    try:
        import torch
        from ultralytics import YOLO
    except (ImportError, OSError) as exc:
        raise ModelError(
            "YOLO requires the isolated training environment. "
            "Run UV_PROJECT_ENVIRONMENT=.venv-training uv sync --locked --no-dev --extra training."
        ) from exc
    if device == "cpu":
        return YOLO, {"type": "cpu"}
    if not torch.cuda.is_available() or int(device) >= torch.cuda.device_count():
        raise ModelError(f"CUDA device {device} is unavailable in this training environment")
    return YOLO, {
        "type": "cuda", "index": int(device), "name": torch.cuda.get_device_name(int(device)),
        "runtime": torch.version.cuda,
    }


def _checkpoint(path: Path) -> dict[str, object]:
    if path.suffix.lower() != ".pt" or not path.is_file() or path.stat().st_size == 0:
        raise ModelError(f"Expected a nonempty local .pt checkpoint: {path}")
    return {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}


def _metrics(results) -> dict[str, float | None]:
    if results is None:
        return {}
    values = {}
    for name, value in results.results_dict.items():
        number = float(value)
        values[name] = number if math.isfinite(number) else None
    return values


def _runtime_manifest() -> dict[str, object]:
    return {"python": sys.version.split()[0], "platform": platform.platform(), "packages": _versions()}


def _write_dataset(path: Path, data: dict[str, object]) -> None:
    with path.open("x", encoding="utf-8") as file:
        yaml.safe_dump(data, file, sort_keys=False)


def train_model(settings: TrainingSettings, *, dry_run: bool = False) -> dict[str, object]:
    """Validate a training plan or fit a local checkpoint and record the experiment."""
    dataset = inspect_dataset(settings.dataset)
    dataset.require_valid()
    metadata: dict[str, object] = {
        "status": "DRY_RUN" if dry_run else "RUNNING",
        "run_id": settings.output.name, "dataset_fingerprint": dataset.fingerprint,
        "dataset": dataset.report(), "configuration": asdict(settings),
        "initial_checkpoint_exists": settings.model.is_file(), "amp": False, **_runtime_manifest(),
    }
    if dry_run:
        return metadata
    metadata["initial_checkpoint"] = _checkpoint(settings.model)
    yolo, device_info = _backend(settings.device)
    metadata["device"] = device_info
    settings.output.mkdir(parents=True, exist_ok=False)
    data_yaml = settings.output / "dataset.yaml"
    _write_dataset(data_yaml, dataset.yolo_config())
    report = settings.output / "run.json"
    metadata["started_at"] = datetime.now(UTC).isoformat()
    write_json(report, metadata)
    start = perf_counter()
    try:
        model = yolo(str(settings.model), task="detect")
        results = model.train(
            data=str(data_yaml), project=str(settings.output), name="fit", exist_ok=False,
            device=settings.device, imgsz=settings.imgsz, epochs=settings.epochs, batch=settings.batch,
            seed=settings.seed, patience=settings.patience, workers=settings.workers,
            deterministic=True, pretrained=True, save=True, plots=False, amp=False,
            **settings.augmentation,
        )
        best, last = _checkpoint(Path(model.trainer.best)), _checkpoint(Path(model.trainer.last))
        metadata.update(
            status="COMPLETED", best_checkpoint=best, last_checkpoint=last,
            validation_metrics=_metrics(results), training_log=str(Path(model.trainer.save_dir) / "results.csv"),
        )
    except BaseException as exc:
        metadata.update(status="FAILED", error=str(exc) or type(exc).__name__)
        if isinstance(exc, Exception):
            raise ModelError(f"YOLO training failed: {exc}") from exc
        raise
    finally:
        metadata.update(elapsed_seconds=perf_counter() - start, finished_at=datetime.now(UTC).isoformat())
        write_json(report, metadata, replace=True)
    _LOG.info("Training completed", extra={"stage": "train"})
    return metadata


def _score(model, config: Path, split: str, device: str, imgsz: int, folder: Path) -> dict[str, object]:
    results = model.val(
        data=str(config), split=split, device=device, imgsz=imgsz, plots=True,
        project=str(folder.parent), name=folder.name, exist_ok=False, workers=0,
        conf=_VAL_CONF, iou=_NMS_IOU,
    )
    matrix = results.confusion_matrix.matrix
    return {"metrics": _metrics(results), "false_positives": int(matrix[0, 1]), "false_negatives": int(matrix[1, 0])}


def evaluate_models(
    models: list[Path], dataset_path: Path, output: Path, *, split: str = "test",
    device: str = "0", imgsz: int = 960,
) -> dict[str, object]:
    """Score local detector checkpoints on the same dataset and save comparable reports."""
    device = checked_device(device)
    if split not in SPLITS or imgsz <= 0 or not models:
        raise ConfigurationError("Evaluation requires a model, valid split and positive image size")
    dataset = inspect_dataset(dataset_path)
    dataset.require_valid()
    checkpoints = [_checkpoint(path.resolve()) for path in models]
    yolo, device_info = _backend(device)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    dataset_config = dataset.yolo_config()
    data_yaml = output / "dataset.yaml"
    _write_dataset(data_yaml, dataset_config)
    cohorts = dataset.cohorts(split)
    cohort_configs = {}
    for name, entries in cohorts.items():
        if not any(entry.boxes for entry in entries):
            continue
        images = output / f"{name}.txt"
        images.write_text("".join(f"{dataset.root / entry.image}\n" for entry in entries), encoding="utf-8")
        config = output / f"{name}.yaml"
        _write_dataset(config, {**dataset_config, split: str(images)})
        cohort_configs[name] = config

    report: dict[str, object] = {
        "dataset_fingerprint": dataset.fingerprint, "split": split, "device": device_info,
        "imgsz": imgsz, "cohort_images": {name: len(items) for name, items in cohorts.items()},
        "unfamiliar_available": "unfamiliar" in cohorts, **_runtime_manifest(),
        "confidence_floor": _VAL_CONF, "nms_iou": _NMS_IOU, "confusion_match_iou": _CONFUSION_IOU,
    }
    results = []
    try:
        for index, checkpoint in enumerate(checkpoints, 1):
            model = yolo(checkpoint["path"], task="detect")
            if model.names != {0: "logo"}:
                raise ModelError(f"Expected a trained class-zero logo checkpoint: {checkpoint['path']}")
            folder = output / f"model-{index}"
            results.append({
                "checkpoint": checkpoint, "overall": _score(model, data_yaml, split, device, imgsz, folder / "overall"),
                "cohorts": {
                    name: _score(model, config, split, device, imgsz, folder / name)
                    for name, config in cohort_configs.items()
                },
            })
    except Exception as exc:
        write_json(output / "evaluation.json", {**report, "status": "FAILED", "error": str(exc), "models": results})
        raise ModelError(f"YOLO evaluation failed: {exc}") from exc
    report.update(status="COMPLETED", models=results)
    write_json(output / "evaluation.json", report)
    return report


def export_checkpoint(checkpoint: Path, output: Path) -> dict[str, object]:
    """Create a versioned local checkpoint bundle with a verified copy and SHA-256."""
    source = _checkpoint(checkpoint.resolve())
    output.mkdir(parents=True, exist_ok=False)
    try:
        target = output / "model.pt"
        shutil.copyfile(checkpoint, target)
        exported = _checkpoint(target)
        if source["sha256"] != exported["sha256"]:
            raise ModelError("Exported checkpoint differs from the source")
        report = {
            "version": output.name, "source": source, "checkpoint": exported,
            "exported_at": datetime.now(UTC).isoformat(),
        }
        write_json(output / "checkpoint.json", report)
    except BaseException:
        shutil.rmtree(output)
        raise
    return report
