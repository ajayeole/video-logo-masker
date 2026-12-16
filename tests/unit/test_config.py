from pathlib import Path

import pytest

from video_logo_masker.config.loader import load_settings
from video_logo_masker.config.settings import Profile
from video_logo_masker.core.exceptions import ConfigurationError


def test_development_profile_needs_no_checkpoint(tmp_path):
    settings = load_settings(environ={}, base_dir=tmp_path)

    assert settings.profile is Profile.DEVELOPMENT
    assert settings.detection.backend == "mock"
    assert settings.detection.checkpoint is None
    assert settings.segmentation.enabled is False
    assert settings.video.output_dir == tmp_path / "data/output"


def test_profile_and_config_precedence(tmp_path):
    path = tmp_path / "local.yaml"
    path.write_text("video:\n  output_dir: rendered\ndetection:\n  device: auto\n", encoding="utf-8")
    settings = load_settings(
        profile="production",
        config_path=Path("local.yaml"),
        environ={"VIDEO_LOGO_MASKER_PROFILE": "development", "VIDEO_LOGO_MASKER_CONFIG": "missing.yaml"},
        base_dir=tmp_path,
    )

    assert settings.profile is Profile.PRODUCTION
    assert settings.detection.backend == "yolo"
    assert settings.detection.device == "auto"
    assert settings.detection.checkpoint == tmp_path / "models/yolo11s_logo.pt"
    assert settings.application.log_file == tmp_path / "data/logs/application.jsonl"
    assert settings.video.output_dir == tmp_path / "rendered"
    assert settings.video.input_dir == tmp_path / "data/input"


def test_profile_and_config_can_come_from_environment(tmp_path):
    (tmp_path / "local.yaml").write_text("application:\n  log_level: DEBUG\n", encoding="utf-8")
    settings = load_settings(
        environ={"VIDEO_LOGO_MASKER_PROFILE": "production", "VIDEO_LOGO_MASKER_CONFIG": "local.yaml"},
        base_dir=tmp_path,
    )

    assert settings.profile is Profile.PRODUCTION
    assert settings.application.log_level == "DEBUG"


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("video: []", "video must be a mapping"),
        ("video: {output: path}", "Unknown configuration key video.output"),
        ("video: {input_dir: 1}", "video.input_dir must be a nonempty path"),
        ("video: {validation_tolerance_ms: -1}", "video.validation_tolerance_ms must be a nonnegative integer"),
        ("masking: {padding_pixels: true}", "masking.padding_pixels must be a nonnegative integer"),
        ("masking: {padding_percent: .inf}", "masking.padding_percent must be a finite nonnegative number"),
        ("tracking: {moving_interval: 0}", "tracking.moving_interval must be a positive integer"),
        ("tracking: {association_iou: 1.5}", "tracking.association_iou must be greater than 0 and at most 1"),
        ("batch: {retry_attempts: -1}", "batch.retry_attempts must be a nonnegative integer"),
        ("application: {log_level: VERBOSE}", "application.log_level"),
        ("segmentation: {enabled: 'false'}", "segmentation.enabled must be a boolean"),
        ("segmentation: {enabled: true}", "segmentation.checkpoint is required"),
        ("detection: {backend: yolo}", "detection.checkpoint is required"),
        ("video: {input_dir: first, input_dir: second}", "Duplicate configuration key 'input_dir'"),
        ("video: [", "expected the node content"),
    ],
)
def test_invalid_configuration_has_actionable_errors(tmp_path, content, message):
    path = tmp_path / "invalid.yaml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ConfigurationError, match=message) as error:
        load_settings(config_path=path, environ={})
    assert str(path) in str(error.value)


def test_invalid_profile_and_missing_file(tmp_path):
    with pytest.raises(ConfigurationError, match="Unknown profile"):
        load_settings(profile="other", environ={})
    with pytest.raises(ConfigurationError, match="Cannot read configuration file"):
        load_settings(config_path=tmp_path / "missing.yaml", environ={})
