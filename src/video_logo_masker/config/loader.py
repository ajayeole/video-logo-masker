"""Load packaged profiles and validate optional YAML overrides."""

import math
import os
from collections.abc import Mapping
from importlib.resources import files
from pathlib import Path
from typing import Any

import yaml
from yaml.nodes import MappingNode

from video_logo_masker.core.exceptions import ConfigurationError

from .settings import (
    ApplicationSettings,
    BatchSettings,
    DetectionSettings,
    MaskingSettings,
    Profile,
    SegmentationSettings,
    Settings,
    TrackingSettings,
    VideoSettings,
)


class _SettingsLoader(yaml.SafeLoader):
    def construct_mapping(self, node: MappingNode, deep: bool = False) -> dict[Any, Any]:
        keys: set[str] = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str):
                raise ConfigurationError(f"Configuration keys must be strings ({key_node.start_mark})")
            if key in keys:
                raise ConfigurationError(f"Duplicate configuration key {key!r} ({key_node.start_mark})")
            keys.add(key)
        return super().construct_mapping(node, deep=deep)


def _parse(text: str, source: str) -> dict[str, object]:
    try:
        data = yaml.load(text, Loader=_SettingsLoader)
    except (yaml.YAMLError, ConfigurationError) as exc:
        raise ConfigurationError(f"{source}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigurationError(f"{source}: expected a YAML mapping")
    return data


def _merge(
    base: dict[str, object], overrides: dict[str, object], prefix: str = ""
) -> dict[str, object]:
    merged = base.copy()
    for key, value in overrides.items():
        name = f"{prefix}{key}"
        if key not in base:
            raise ConfigurationError(f"Unknown configuration key {name}")
        if isinstance(base_value := base[key], dict):
            if not isinstance(value, dict):
                raise ConfigurationError(f"{name} must be a mapping")
            value = _merge(base_value, value, f"{name}.")
        merged[key] = value
    return merged


def _choice(value: object, name: str, choices: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ConfigurationError(f"{name} must be one of {', '.join(choices)}")
    return value


def _path(value: object, name: str, base_dir: Path) -> Path:
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ConfigurationError(f"{name} must be a nonempty path")
    try:
        return base_dir / Path(value).expanduser()
    except RuntimeError as exc:
        raise ConfigurationError(f"{name}: {exc}") from exc


def _optional_path(value: object, name: str, base_dir: Path) -> Path | None:
    return None if value is None else _path(value, name, base_dir)


def _tracking_settings(raw: dict[str, Any]) -> TrackingSettings:
    fixed = raw["fixed_interval"]
    if fixed is not None and (type(fixed) is not int or fixed < 1):
        raise ConfigurationError("tracking.fixed_interval must be null or a positive integer")
    for key in (
        "initial_interval", "moving_interval", "stable_interval",
        "max_detection_interval_ms", "max_missing_frames",
    ):
        if type(raw[key]) is not int or raw[key] < 1:
            raise ConfigurationError(f"tracking.{key} must be a positive integer")
    for key in ("confidence_threshold", "association_iou", "scene_threshold"):
        if type(raw[key]) not in (int, float) or not 0 < raw[key] <= 1:
            raise ConfigurationError(f"tracking.{key} must be greater than 0 and at most 1")
    motion = raw["motion_threshold"]
    if type(motion) not in (int, float) or motion <= 0 or (
        isinstance(motion, float) and not math.isfinite(motion)
    ):
        raise ConfigurationError("tracking.motion_threshold must be a finite positive number")
    return TrackingSettings(**raw)


def _build_settings(data: dict[str, object], profile: Profile, base_dir: Path) -> Settings:
    application = data["application"]
    video = data["video"]
    detection = data["detection"]
    segmentation = data["segmentation"]
    masking = data["masking"]
    tracking = data["tracking"]
    batch = data["batch"]
    assert isinstance(application, dict) and isinstance(video, dict)
    assert isinstance(detection, dict) and isinstance(segmentation, dict)
    assert isinstance(masking, dict)
    assert isinstance(tracking, dict)
    assert isinstance(batch, dict)

    backend = _choice(detection["backend"], "detection.backend", ("mock", "yolo"))
    device = _choice(detection["device"], "detection.device", ("auto", "cpu", "cuda"))
    checkpoint = _optional_path(detection["checkpoint"], "detection.checkpoint", base_dir)
    if backend == "yolo" and checkpoint is None:
        raise ConfigurationError("detection.checkpoint is required when detection.backend is yolo")
    confidence = detection["confidence"]
    image_size = detection["image_size"]
    half = detection["half"]
    if type(confidence) not in (int, float) or not 0 < confidence <= 1:
        raise ConfigurationError("detection.confidence must be greater than 0 and at most 1")
    if type(image_size) is not int or image_size < 32 or image_size % 32:
        raise ConfigurationError("detection.image_size must be a positive multiple of 32")
    if type(half) is not bool or (half and device == "cpu"):
        raise ConfigurationError("detection.half must be a boolean and requires CUDA when enabled")

    enabled = segmentation["enabled"]
    if not isinstance(enabled, bool):
        raise ConfigurationError("segmentation.enabled must be a boolean")
    segment_checkpoint = _optional_path(
        segmentation["checkpoint"], "segmentation.checkpoint", base_dir
    )
    if enabled and segment_checkpoint is None:
        raise ConfigurationError("segmentation.checkpoint is required when segmentation is enabled")
    max_gap = segmentation["max_gap_frames"]
    if type(max_gap) is not int or max_gap < 1:
        raise ConfigurationError("segmentation.max_gap_frames must be a positive integer")

    tolerance = video["validation_tolerance_ms"]
    if type(tolerance) is not int or tolerance < 0:
        raise ConfigurationError("video.validation_tolerance_ms must be a nonnegative integer")
    retries = batch["retry_attempts"]
    if type(retries) is not int or retries < 0:
        raise ConfigurationError("batch.retry_attempts must be a nonnegative integer")
    padding_pixels = masking["padding_pixels"]
    padding_percent = masking["padding_percent"]
    if type(padding_pixels) is not int or padding_pixels < 0:
        raise ConfigurationError("masking.padding_pixels must be a nonnegative integer")
    if type(padding_percent) not in (int, float) or padding_percent < 0 or (
        isinstance(padding_percent, float) and not math.isfinite(padding_percent)
    ):
        raise ConfigurationError("masking.padding_percent must be a finite nonnegative number")

    return Settings(
        profile=profile,
        application=ApplicationSettings(
            log_level=_choice(
                application["log_level"],
                "application.log_level",
                ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
            ),
            log_file=_optional_path(application["log_file"], "application.log_file", base_dir),
        ),
        video=VideoSettings(
            input_dir=_path(video["input_dir"], "video.input_dir", base_dir),
            output_dir=_path(video["output_dir"], "video.output_dir", base_dir),
            temp_dir=_path(video["temp_dir"], "video.temp_dir", base_dir),
            validation_tolerance_ms=tolerance,
        ),
        detection=DetectionSettings(backend, device, checkpoint, confidence, image_size, half),
        segmentation=SegmentationSettings(enabled, segment_checkpoint, max_gap),
        masking=MaskingSettings(padding_pixels, padding_percent),
        tracking=_tracking_settings(tracking),
        batch=BatchSettings(_path(batch["database"], "batch.database", base_dir), retries),
    )


def load_settings(
    *,
    profile: str | None = None,
    config_path: Path | None = None,
    environ: Mapping[str, str] | None = None,
    base_dir: Path | None = None,
) -> Settings:
    """Apply explicit flags, environment defaults, and validated profile overrides."""
    env = os.environ if environ is None else environ
    base_dir = Path.cwd() if base_dir is None else base_dir.absolute()
    if profile is None:
        profile = env.get("VIDEO_LOGO_MASKER_PROFILE", Profile.DEVELOPMENT)
    try:
        chosen = Profile(profile)
    except ValueError as exc:
        raise ConfigurationError(f"Unknown profile {profile!r}. Choose development or production.") from exc

    package = files(__package__)
    data = _parse(package.joinpath("development.yaml").read_text(encoding="utf-8"), "development")
    if chosen is Profile.PRODUCTION:
        overrides = _parse(package.joinpath("production.yaml").read_text(encoding="utf-8"), "production")
        data = _merge(data, overrides)

    override = config_path if config_path is not None else env.get("VIDEO_LOGO_MASKER_CONFIG")
    if override is not None:
        path = _path(str(override), "Configuration file", base_dir)
        try:
            contents = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise ConfigurationError(f"Cannot read configuration file {path}: {exc}") from exc
        try:
            data = _merge(data, _parse(contents, "YAML"))
            return _build_settings(data, chosen, base_dir)
        except ConfigurationError as exc:
            raise ConfigurationError(f"{path}: {exc}") from exc
    return _build_settings(data, chosen, base_dir)
