import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from video_logo_masker.cli.commands import main
from video_logo_masker.core.exceptions import ConfigurationError, ModelError
from video_logo_masker.training import yolo
from video_logo_masker.training.dataset import inspect_dataset, validate_labels
from video_logo_masker.training.settings import TrainingSettings
from video_logo_masker.training.split import split_dataset


@pytest.fixture
def corpus(tmp_path):
    image_module = pytest.importorskip("PIL.Image")
    root = tmp_path / "corpus"
    metadata = {}
    for index in range(8):
        prefix = Path(f"video-{index // 2}") / f"frame-{index}"
        image, label = root / "images" / prefix.with_suffix(".png"), root / "labels" / prefix.with_suffix(".txt")
        image.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        image_module.new("RGB", (48, 40), (index * 23, 45, 120)).save(image)
        label.write_text("0 0.5 0.5 0.25 0.25\n")
        metadata[image.relative_to(root).as_posix()] = {
            "source_video": f"video-{index // 2}",
            "logo_ids": ["held-out" if index >= 6 else "known"],
            "tags": ["small", "transparent"] if index >= 6 else ["moving"],
        }
    (root / "sources.json").write_text(json.dumps(metadata))
    return root


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("1 0.5 0.5 0.2 0.3", "expected 0"),
        ("0 NaN 0.5 0.2 0.3", "finite"),
        ("0 0.5 0.5 0 0.3", "positive"),
        ("0 0.05 0.5 0.2 0.3", "outside"),
        ("0 0.5 0.5 0.2", "expected 0"),
        ("0 0.5 0.5 0.2 0.3\n0 0.5 0.5 0.2 0.3", "duplicate"),
    ],
)
def test_normalized_annotation_errors_are_actionable(tmp_path, text, error):
    label = tmp_path / "image.txt"
    label.write_text(text)
    with pytest.raises(ValueError, match=error):
        validate_labels(label)
    label.write_text("")
    assert validate_labels(label) == 0


def test_source_group_splits_are_reproducible_and_hold_out_logo_id(corpus, tmp_path):
    options = {"seed": 77, "holdout_logos": ("held-out",)}
    first = split_dataset(corpus, tmp_path / "one", **options)
    second = split_dataset(corpus, tmp_path / "two", **options)
    assert first["groups"] == second["groups"]
    assert first["dataset_fingerprint"] == second["dataset_fingerprint"]
    dataset = inspect_dataset(Path(first["dataset"]))
    assert dataset.report()["valid"] is True
    assert dataset.report()["test_cohorts"]["unfamiliar"] == 2
    assert dataset.report()["test_cohorts"]["transparent"] == 2
    for record in dataset.records:
        assert first["groups"][record.source_video] == record.split
        if record.logo_ids == ("held-out",):
            assert record.split == "test"
    with pytest.raises(FileExistsError):
        split_dataset(corpus, tmp_path / "one", **options)


def test_audit_detects_leakage_duplicate_pixels_and_missing_labels(corpus, tmp_path):
    image_module = pytest.importorskip("PIL.Image")
    split_dataset(corpus, tmp_path / "dataset", holdout_logos=("held-out",))
    root = tmp_path / "dataset"
    data = inspect_dataset(root / "data.yaml")
    train = next(record for record in data.records if record.split == "train")
    val, second_val = [record for record in data.records if record.split == "val"][:2]
    with image_module.open(root / train.image) as image:
        image.save(root / val.image, compress_level=2)
    metadata_path = root / "sources.json"
    metadata = json.loads(metadata_path.read_text())
    metadata[val.image]["source_video"] = train.source_video
    metadata_path.write_text(json.dumps(metadata))
    (root / second_val.label).unlink()
    errors = inspect_dataset(root / "data.yaml").errors
    assert any("multiple splits" in issue for issue in errors)
    assert any("Duplicate image pixels" in issue for issue in errors)
    assert any("missing local label" in issue for issue in errors)


def test_training_dry_run_validates_without_model_or_run_artifacts(corpus, tmp_path, capsys):
    paths = split_dataset(corpus, tmp_path / "dataset")
    config = tmp_path / "train.yaml"
    config.write_text(yaml.safe_dump({
        "dataset": "dataset/data.yaml", "model": "yolo11s.pt", "output": "run",
        "device": "cpu", "epochs": 1, "imgsz": 96, "augmentation": {"mosaic": 0.0},
    }))
    loaded_before = {"torch", "ultralytics"} & sys.modules.keys()
    assert main(["train", "--config", str(config), "--dry-run"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "DRY_RUN"
    assert report["dataset_fingerprint"] == paths["dataset_fingerprint"]
    assert report["initial_checkpoint_exists"] is False
    assert not (tmp_path / "run").exists()
    assert {"torch", "ultralytics"} & sys.modules.keys() == loaded_before
    assert main(["train", "--config", str(config)]) == 1
    assert "Expected a nonempty local .pt checkpoint" in capsys.readouterr().err


def test_holdout_rejects_unknown_logo_id(corpus, tmp_path):
    with pytest.raises(ConfigurationError, match="Unknown holdout"):
        split_dataset(corpus, tmp_path / "absent", holdout_logos=("absent",))
    assert not (tmp_path / "absent").exists()


def test_detector_comparison_reports_same_split_and_unfamiliar_cohort(corpus, tmp_path, monkeypatch):
    dataset = split_dataset(corpus, tmp_path / "dataset", holdout_logos=("held-out",))
    calls = []

    class ValidationDouble:
        names = {0: "logo"}

        def val(self, **settings):
            calls.append(settings)
            return SimpleNamespace(
                results_dict={"metrics/mAP50(B)": 0.75, "metrics/precision(B)": 0.8},
                confusion_matrix=SimpleNamespace(matrix={(0, 1): 3, (1, 0): 2}),
            )

    # Substitute adapter data without creating model weights or loading a model runtime.
    monkeypatch.setattr(yolo, "_checkpoint", lambda path: {"path": str(path), "sha256": "fixture"})
    monkeypatch.setattr(yolo, "_backend", lambda device: (lambda filename, task: ValidationDouble(), {"type": "cpu"}))
    output = tmp_path / "evaluation"
    report = yolo.evaluate_models(
        [tmp_path / "first.pt", tmp_path / "second.pt"], Path(dataset["dataset"]), output, device="cpu",
    )
    assert report["status"] == "COMPLETED"
    assert report["cohort_images"]["unfamiliar"] == 2
    assert len(report["models"]) == 2
    for model in report["models"]:
        assert model["overall"]["false_positives"] == 3
        assert model["cohorts"]["unfamiliar"]["metrics"]["metrics/mAP50(B)"] == 0.75
    assert all(call["split"] == "test" and call["plots"] for call in calls)
    assert (output / "evaluation.json").is_file()


def test_missing_checkpoint_cannot_be_exported(tmp_path):
    with pytest.raises(ModelError, match="Expected a nonempty local .pt"):
        yolo.export_checkpoint(tmp_path / "missing.pt", tmp_path / "release")
    assert not (tmp_path / "release").exists()


@pytest.mark.parametrize("fails", [False, True])
def test_training_adapter_records_outcome_without_creating_test_weights(
    corpus, tmp_path, monkeypatch, fails,
):
    dataset = split_dataset(corpus, tmp_path / "dataset")
    output = tmp_path / "training"
    settings = TrainingSettings(
        Path(dataset["dataset"]), tmp_path / "yolo11s.pt", output, device="cpu",
        epochs=2, seed=77, augmentation={"mosaic": 0.5},
    )
    calls = []

    class TrainingDouble:
        trainer = SimpleNamespace(best=output / "best.pt", last=output / "last.pt", save_dir=output)

        def train(self, **options):
            calls.append(options)
            if fails:
                raise RuntimeError("Training adapter failure")
            return SimpleNamespace(results_dict={"metrics/mAP50(B)": 0.7})

    monkeypatch.setattr(yolo, "_checkpoint", lambda path: {"path": str(path), "sha256": "fixture"})
    monkeypatch.setattr(yolo, "_backend", lambda device: (lambda filename, task: TrainingDouble(), {"type": "cpu"}))
    if fails:
        with pytest.raises(ModelError, match="Training adapter failure"):
            yolo.train_model(settings)
    else:
        yolo.train_model(settings)
    assert calls[0]["deterministic"] and calls[0]["seed"] == 77 and calls[0]["mosaic"] == 0.5
    report = json.loads((output / "run.json").read_text())
    assert report["status"] == ("FAILED" if fails else "COMPLETED")
    assert report["device"]["type"] == "cpu"
    assert report["dataset_fingerprint"] == dataset["dataset_fingerprint"]
    assert not list(output.glob("*.pt"))
