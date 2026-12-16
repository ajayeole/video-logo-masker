import json

from video_logo_masker.cli.commands import main
from video_logo_masker.monitoring import diagnostics


def test_doctor_runs_without_media_tools_or_models(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("VIDEO_LOGO_MASKER_CONFIG", raising=False)
    monkeypatch.setattr(diagnostics.shutil, "which", lambda name: None)
    monkeypatch.setattr(diagnostics, "_package_version", lambda name: None)

    assert main(["--profile", "development", "doctor", "--json"]) == 0

    stdout, stderr = capsys.readouterr()
    report = json.loads(stdout)
    assert report["media_tools"]["ffmpeg"]["status"] == "missing"
    assert report["nvidia"]["cuda_inference"] == "not_executed"
    assert report["packages"]["torch"] is None
    assert report["checkpoints"]["detection"]["exists"] is False
    assert report["storage"]["output"]["exists"] is False
    assert json.loads(stderr)["stage"] == "doctor"


def test_production_doctor_writes_structured_file_log(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("VIDEO_LOGO_MASKER_CONFIG", raising=False)
    monkeypatch.setattr(diagnostics.shutil, "which", lambda name: None)

    assert main(["--profile", "production", "doctor", "--json"]) == 0

    report = json.loads(capsys.readouterr().out)
    assert report["profile"] == "production"
    log = json.loads((tmp_path / "data/logs/application.jsonl").read_text(encoding="utf-8"))
    assert log["timestamp"].endswith("+00:00")
    assert log["level"] == "INFO"
    assert log["stage"] == "doctor"


def test_cli_reports_configuration_errors_and_requires_yolo_for_benchmark(tmp_path, capsys):
    assert main(["--config", str(tmp_path / "missing.yaml"), "doctor"]) == 1
    assert "Cannot read configuration file" in capsys.readouterr().err
    assert main(["benchmark", "--input", "source.mp4", "--output", "masked.mp4"]) == 1
    assert "benchmark requires detection.backend" in capsys.readouterr().err


def test_remove_logo_python_entry_point_passes_options(tmp_path, monkeypatch):
    from video_logo_masker import RemoveLogo
    from video_logo_masker.pipeline import target_video

    calls = []
    def fake_process(*args, **kwargs):
        calls.append((args, kwargs))
        return {"discovery": {"seed_box": {"x1": 1, "y1": 2, "x2": 3, "y2": 4}}}

    monkeypatch.setattr(target_video, "process_reference", fake_process)
    source = tmp_path / "clip.mp4"
    result = RemoveLogo(source, "red", "pixelize")
    assert result == tmp_path / "clip_masked.mp4"
    assert calls[0][0] == (source, result)
    assert calls[0][1]["masker"].mask_type == "pixelize"
    assert calls[0][1]["masker"].color == (255, 0, 0)
    path, report = RemoveLogo(source, return_report=True)
    assert path == result
    assert report["discovery"]["seed_box"] == {"x1": 1, "y1": 2, "x2": 3, "y2": 4}
