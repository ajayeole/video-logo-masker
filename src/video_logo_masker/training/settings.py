"""Validate explicit options for YOLO training and detector evaluation."""

from dataclasses import dataclass, field
from pathlib import Path

from video_logo_masker.core.exceptions import ConfigurationError
from video_logo_masker.training.dataset import read_yaml

_AUGMENTATION = {"mosaic", "mixup", "hsv_h", "hsv_s", "hsv_v", "fliplr", "flipud"}


def checked_device(device: object) -> str:
    """Accept explicit CPU or a single nonnegative CUDA device index."""
    if device == "cpu":
        return "cpu"
    if type(device) is int and device >= 0:
        return str(device)
    if isinstance(device, str) and device.isascii() and device.isdecimal():
        return str(int(device))
    raise ConfigurationError("Device must be cpu or a CUDA device index such as 0")


@dataclass(frozen=True, slots=True)
class TrainingSettings:
    dataset: Path
    model: Path
    output: Path
    device: str = "0"
    imgsz: int = 960
    epochs: int = 100
    batch: int = 8
    seed: int = 42
    patience: int = 20
    workers: int = 4
    notes: str = ""
    augmentation: dict[str, float] = field(default_factory=dict)


def load_training(path: Path) -> TrainingSettings:
    """Resolve artifact paths relative to the training YAML and validate scalar settings."""
    raw = read_yaml(path)
    unknown = set(raw) - set(TrainingSettings.__dataclass_fields__)
    if unknown:
        raise ConfigurationError(f"Unknown training configuration keys in {path}: {', '.join(map(str, unknown))}")
    for name in ("dataset", "model", "output"):
        if not isinstance(value := raw.get(name), str) or not value.strip() or "\0" in value:
            raise ConfigurationError(f"training.{name} must be a nonempty path")
        raw[name] = (path.resolve().parent / value).absolute()
    for key in ("imgsz", "epochs", "batch", "seed", "patience", "workers"):
        if key in raw and (type(raw[key]) is not int or raw[key] < (1 if key in {"imgsz", "epochs", "batch"} else 0)):
            raise ConfigurationError(f"training.{key} has an invalid integer value")
    raw["device"] = checked_device(raw.get("device", "0"))
    if not isinstance(raw.get("notes", ""), str):
        raise ConfigurationError("training.notes must be a string")
    augmentation = raw.get("augmentation", {})
    if not isinstance(augmentation, dict) or any(
        key not in _AUGMENTATION or type(value) not in (int, float) or not 0 <= value <= 1
        for key, value in augmentation.items()
    ):
        raise ConfigurationError(
            "Augmentation settings must use mosaic, mixup, hsv_h, hsv_s, hsv_v, fliplr or flipud in [0, 1]"
        )
    settings = TrainingSettings(**raw)
    if settings.model.suffix.lower() != ".pt":
        raise ConfigurationError("Training requires a local .pt starting checkpoint")
    return settings
