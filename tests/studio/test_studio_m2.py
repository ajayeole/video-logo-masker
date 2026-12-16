"""Milestone 2 (CPU): dataset analytics, experiment comparison, model versions/lineage/rollback/export, core
service hooks (extra args, inherited fds, clean cancel, loss progress)."""
import io
import json
import os
import sys
import textwrap
import time
import zipfile
from pathlib import Path

import pytest
import yaml

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from video_logo_masker.mvp import services  # noqa: E402
from video_logo_masker.studio import analytics, jobs, worker  # noqa: E402
from video_logo_masker.studio.api import create_app  # noqa: E402

from .conftest import make_yolo_folder  # noqa: E402
from .test_studio_api import FakeTraining  # noqa: E402

RESULTS = ("epoch,train/box_loss,train/cls_loss,val/box_loss,metrics/precision(B),metrics/recall(B),"
           "metrics/mAP50(B),metrics/mAP50-95(B),lr/pg0\n1,1.5,2.0,1.6,0.4,0.3,0.3,0.2,0.01\n2,1.2,1.5,1.3,0.6,0.5,0.5,0.35,0.009\n")


@pytest.fixture
def client(studio):
    (studio.asset_root / "models" / "yolo11n.pt").write_bytes(b"coco")
    with TestClient(create_app(studio)) as c:
        yield c


def _dataset(root: Path) -> Path:
    """Ultralytics layout with known issues: tiny, out-of-bounds, overlapping and duplicate boxes, a missing label
    file, an empty label file, a train/val exact duplicate and a train/test near duplicate."""
    from PIL import Image, ImageDraw
    import random
    rng = random.Random(1)
    for s in ("train", "val", "test"):
        (root / "images" / s).mkdir(parents=True)
        (root / "labels" / s).mkdir(parents=True)
    (root / "data.yaml").write_text("names: {0: logo_watermark}\n")

    def img(s, name, seed, label):
        r = random.Random(seed)
        im = Image.new("RGB", (200, 100), (r.randrange(255), r.randrange(255), r.randrange(255)))
        d = ImageDraw.Draw(im)
        for _ in range(6):
            x, y = r.randrange(180), r.randrange(80)
            d.rectangle([x, y, x + r.randrange(5, 40), y + r.randrange(5, 30)], fill=(r.randrange(255),) * 3)
        im.save(root / "images" / s / name, quality=95)
        if label is not None:
            (root / "labels" / s / (Path(name).stem + ".txt")).write_text(label)
    for i in range(8):
        img("train", f"cbc_{i}.jpg", 100 + i, "0 0.8 0.1 0.1 0.08\n")
    img("train", "tiny.jpg", 200, "0 0.5 0.5 0.01 0.01\n")
    img("train", "oob.jpg", 201, "0 0.98 0.5 0.1 0.1\n")
    img("train", "overlap.jpg", 202, "0 0.5 0.5 0.2 0.2\n0 0.55 0.5 0.2 0.2\n")
    img("train", "dupbox.jpg", 203, "0 0.3 0.3 0.2 0.2\n0 0.3 0.3 0.2 0.2\n")
    img("train", "nolabel.jpg", 204, None)
    img("train", "empty.jpg", 205, "")
    img("val", "val_0.jpg", 300, "0 0.2 0.2 0.1 0.1\n")
    (root / "images" / "val" / "leak.jpg").write_bytes((root / "images" / "train" / "cbc_0.jpg").read_bytes())
    (root / "labels" / "val" / "leak.txt").write_text("0 0.8 0.1 0.1 0.08\n")
    from PIL import Image as I
    I.open(root / "images" / "train" / "cbc_1.jpg").save(root / "images" / "test" / "near.jpg", quality=60)
    (root / "labels" / "test" / "near.txt").write_text("0 0.8 0.1 0.1 0.08\n")
    return root


def test_analytics_finds_issues_duplicates_and_leakage(tmp_path):
    a = analytics.analyze(_dataset(tmp_path / "ds"))
    c = a["issues"]["counts"]
    assert c["tiny_box"] == 1 and c["out_of_bounds"] == 1 and c["overlapping_boxes"] == 1
    assert c["duplicate_box"] == 1 and c["missing_label_file"] == 1
    assert a["splits"]["train"]["negatives"] == 2 and a["splits"]["train"]["empty_label_file"] == 1
    assert a["splits"]["train"]["boxes_per_image"]["2"] == 2
    grid = a["boxes"]["all"]["center_grid"]
    assert len(grid) == 18 and len(grid[0]) == 32 and sum(map(sum, grid)) == a["boxes"]["all"]["count"]
    assert sum(map(sum, a["boxes"]["train"]["wh_grid"])) == a["boxes"]["train"]["count"]
    assert a["sources"]["by"] == "file-name prefix" and a["sources"]["counts"]["train"]["cbc"] == 8
    assert a["duplicates"]["exact_groups"] == 1
    assert a["leakage"]["exact_by_pair"] == {"train-val": 1}
    assert a["leakage"]["clusters_by_pair"].get("test-train", 0) >= 1 and not a["leakage"]["ok"]
    assert a["classes"]["train"] == {"0": 14}
    ex = a["issues"]["examples"]["tiny_box"][0]
    assert ex["image"] == "tiny.jpg" and ex["boxes"][0][2] == 0.01


def test_analyze_job_api(client, studio, tmp_path):
    root = _dataset(studio.asset_root / "linked" / "qa_ds")
    d = next(d for d in client.get("/api/datasets").json() if d["name"] == "qa_ds")
    assert client.get(f"/api/datasets/{d['id']}/analytics").status_code == 404
    j = client.post(f"/api/datasets/{d['id']}/analyze", json={}).json()
    assert j["queue"] == "cpu"
    assert client.post(f"/api/datasets/{d['id']}/analyze", json={}).json()["id"] == j["id"]   # no duplicate jobs
    worker.serve("cpu", once=True, s=studio)
    assert client.get(f"/api/jobs/{j['id']}").json()["status"] == "done"
    a = client.get(f"/api/datasets/{d['id']}/analytics").json()
    assert a["images"] == 17 and a["issues"]["counts"]["tiny_box"] == 1
    d2 = client.get(f"/api/datasets/{d['id']}").json()
    assert d2["stats"]["analytics"]["leakage_ok"] is False
    assert root.exists() and not list(root.glob("*.json"))     # linked dataset untouched


def _fake_run(root: Path, name: str, epochs: int, lr0: float, ev: dict | None):
    d = root / name
    (d / "weights").mkdir(parents=True)
    (d / "results.csv").write_text(RESULTS if epochs == 2 else RESULTS.rsplit("\n", 2)[0] + "\n")
    (d / "args.yaml").write_text(yaml.safe_dump({"model": "yolo11n.pt", "epochs": epochs, "lr0": lr0, "imgsz": 320,
                                                 "save_dir": str(d), "batch": 8}))
    (d / "weights" / "best.pt").write_bytes(b"w-" + name.encode())
    if ev:
        (d / "eval.json").write_text(json.dumps(ev))
    return d


class FakeCompare:
    def __init__(self, runs, out, dataset=None, imgsz=960, progress=None, cancel=None, python=None, extra_args=None):
        self.runs, self.out, self.log_path, self.progress, self.pass_fds = runs, Path(out), Path(out).with_suffix(".log"), progress, ()
        assert extra_args == ["--no-gpu-lock"] and dataset

    def wait(self, poll_s=2):
        self.progress({"stage": "started", "pid": os.getpid()})
        self.out.write_text(json.dumps({n: {"run_dir": d, "eval": None, "fp_by_video": {"0.25": {"cbc": [1, 10]}}}
                                        for n, d in self.runs.items()}))
        return {"status": "done"}


def test_experiment_compare_and_fp_job(client, studio):
    ev = {"test_x": {"precision": 0.7, "recall": 0.5, "mAP50": 0.6, "mAP50_95": 0.4, "images": 10,
                     "at_conf_0.25": {"tp": 5, "fp": 2, "fn": 5, "fp_image_rate": 0.1}}}
    _fake_run(studio.run_dirs[0], "run_a", 2, 0.01, ev)
    _fake_run(studio.home / "experiments", "run_b", 1, 0.02, None)
    runs = client.get("/api/experiments").json()
    ids = {r["name"]: r["id"] for r in runs}
    assert ids == {"run_a": "runs:run_a", "run_b": "studio:run_b"}
    a = next(r for r in runs if r["name"] == "run_a")
    assert a["epochs"] == 2 and a["best"]["metrics/mAP50(B)"] == 0.5 and a["has_eval"]
    assert client.get("/api/experiments/compare", params={"ids": "runs:run_a"}).status_code == 400
    assert client.get("/api/experiments/compare", params={"ids": "runs:run_a,runs:../x"}).status_code == 404
    c = client.get("/api/experiments/compare", params={"ids": "runs:run_a,studio:run_b"}).json()
    diff = {d["key"]: d["values"] for d in c["config_diff"]}
    assert diff["args.epochs"] == [2, 1] and diff["args.lr0"] == [0.01, 0.02] and "args.save_dir" not in diff
    assert any(d["key"] == "args.imgsz" for d in c["config_same"])
    assert c["runs"][0]["curves"]["metrics/mAP50(B)"] == [0.3, 0.5] and c["runs"][1]["curves"]["epoch"] == [1.0]
    assert c["eval_table"][0]["set"] == "test_x" and c["eval_table"][0]["values"][1] is None
    assert c["eval_table"][0]["values"][0]["fp_image_rate"] == 0.1
    # false positives per background video (scripts/compare_checkpoints.py) as a GPU job on the training queue
    r = client.post("/api/experiments/compare-fp", json={"run_ids": ["runs:run_a", "studio:run_b"]})
    assert r.status_code == 400 and "synthetic_test.jsonl" in r.json()["detail"]
    dset = studio.asset_root / "datasets" / "mvp" / "logo_watermark_v1"
    dset.mkdir(parents=True)
    (dset / "synthetic_test.jsonl").write_text("")
    j = client.post("/api/experiments/compare-fp", json={"run_ids": ["runs:run_a", "studio:run_b"]}).json()
    assert j["queue"] == "train"
    jobs.COMPARE_JOB_CLS = FakeCompare
    worker.serve("train", once=True, s=studio)
    assert client.get(f"/api/jobs/{j['id']}").json()["status"] == "done"
    c = client.get("/api/experiments/compare", params={"ids": "runs:run_a,studio:run_b"}).json()
    assert c["runs"][0]["fp_by_video"]["fp_by_video"]["0.25"]["cbc"] == [1, 10]


def test_model_versions_lineage_rollback_export(client, studio, tmp_path):
    src = make_yolo_folder(tmp_path / "rf")
    client.post("/api/datasets/import", json={"source": "folder", "name": "ds1", "path": str(src)})
    worker.serve("cpu", once=True, s=studio)
    d = next(d for d in client.get("/api/datasets").json() if d["name"] == "ds1")
    base = next(m for m in client.get("/api/models").json() if m["name"] == "yolo11n")
    jobs.TRAINING_JOB_CLS = FakeTraining
    ids = []
    for name in ("m_a", "m_b"):
        t = client.post("/api/train", json={"name": name, "dataset_ids": [d["id"]], "base_model_id": base["id"],
                                            "hyperparameters": {"epochs": 2, "imgsz": 320}}).json()
        worker.serve("train", once=True, s=studio)
        assert client.get(f"/api/jobs/{t['id']}").json()["status"] == "done"
        ids.append(next(m for m in client.get("/api/models").json() if m["name"] == name)["id"])
    a, b = (client.get(f"/api/models/{i}").json() for i in ids)
    assert (a["version"], b["version"]) == (1, 2)
    assert a["parent_id"] == base["id"] and a["ancestors"][0]["name"] == "yolo11n"
    lin = a["lineage"]
    assert lin["datasets"][0]["name"] == "ds1" and len(lin["datasets"][0]["fingerprint"]) == 64
    assert lin["train"]["epochs"] == 2 and lin["config_path"].endswith("train.yaml")
    assert any(c["id"] == ids[0] for c in client.get(f"/api/models/{base['id']}").json()["children"])
    # notes / tags
    assert client.patch(f"/api/models/{ids[0]}", json={"tags": ["bad tag!"]}).status_code == 400
    e = client.patch(f"/api/models/{ids[0]}", json={"notes": "first try", "tags": ["baseline", "cbc"]}).json()
    assert e["notes"] == "first try" and e["tags"] == ["baseline", "cbc"]
    # approve / rollback
    assert client.post("/api/models/rollback").status_code == 400          # nothing approved yet
    client.post(f"/api/models/{ids[0]}/approve", json={"note": "ship it"})
    client.post(f"/api/models/{ids[1]}/approve")
    assert client.get("/api/dashboard").json()["active_model"]["name"] == "m_b"
    g = client.get(f"/api/models/{ids[0]}").json()
    assert any("rollback target" in x for x in g["delete_blockers"])
    r = client.post("/api/models/rollback").json()
    assert r["from"]["name"] == "m_b" and r["active"]["name"] == "m_a"
    hist = client.get("/api/models/history").json()
    assert hist[0]["action"] == "rollback" and hist[0]["detail"]["note"] == "rollback from m_b"
    r = client.post("/api/models/rollback").json()                       # m_a was approved over the config default
    assert r["active"] is None or r["active"]["active_source"] != "approved"
    # export
    dl = client.get(f"/api/models/{ids[1]}/download")
    assert dl.status_code == 200 and dl.content == b"fake-checkpoint" and "m_b_v2.pt" in dl.headers["content-disposition"]
    z = zipfile.ZipFile(io.BytesIO(client.get(f"/api/models/{ids[1]}/bundle").content))
    names = set(z.namelist())
    assert {"m_b_v2.pt", "model_card.json", "run/results.csv", "run/train.yaml", "run/dataset_manifest.json"} <= names
    card = json.loads(z.read("model_card.json"))
    assert card["version"] == 2 and card["lineage"]["parent"]["name"] == "yolo11n"
    assert not list((studio.home / "tmp").glob("*.zip"))
    # safe delete: tombstone keeps lineage readable
    r = client.delete(f"/api/models/{ids[0]}").json()
    assert r["file_deleted"]
    assert all(m["id"] != ids[0] for m in client.get("/api/models").json())
    assert any(m["id"] == ids[0] for m in client.get("/api/models", params={"include_deleted": True}).json())
    assert client.get(f"/api/models/{ids[0]}").json()["deleted"] == 1


def test_subprocess_job_extra_args_fds_and_clean_cancel(tmp_path):
    script = tmp_path / "child.py"
    script.write_text(textwrap.dedent('''
        import os, sys, time
        print("args", sys.argv[1:], flush=True)
        fd = int(sys.argv[-1]) if sys.argv[-1].isdigit() else None
        print("fd_ok", fd is not None and os.read(fd, 5) == b"hello", flush=True)
        try:
            time.sleep(60)
        except KeyboardInterrupt:
            print("CANCELLED cleanly", flush=True)
            sys.exit(130)
    '''))
    r, w = os.pipe()
    os.write(w, b"hello")
    job = services._SubprocessJob([str(script)], tmp_path / "child.log", extra_args=["--no-gpu-lock", str(r)],
                                  pass_fds=(r,))
    job.start()
    time.sleep(1.0)
    job.cancel(grace_s=5)
    log = (tmp_path / "child.log").read_text()
    assert "'--no-gpu-lock'" in log and "fd_ok True" in log and "CANCELLED cleanly" in log
    assert "Traceback" not in log and job.proc.returncode == 130
    os.close(r)
    os.close(w)


def test_training_job_emits_losses(tmp_path):
    cfg = tmp_path / "t.yaml"
    cfg.write_text(yaml.safe_dump({"run_name": "r", "project": str(tmp_path), "train": {"epochs": 2}}))
    (tmp_path / "r").mkdir()
    (tmp_path / "r" / "results.csv").write_text(RESULTS)
    evs = []
    job = services.TrainingJob(cfg, progress=evs.append, extra_args=["--no-gpu-lock"])
    assert job.args[-1] == "--no-gpu-lock"
    job._tick()
    ev = evs[-1]
    assert ev["done"] == 2 and ev["losses"]["train/box_loss"] == 1.2 and ev["losses"]["val/box_loss"] == 1.3
    assert ev["metrics"]["metrics/mAP50(B)"] == 0.5 and ev["lr"]["lr/pg0"] == 0.009


def test_train_script_paths_and_cancel_message():
    import importlib.util
    spec = importlib.util.spec_from_file_location("train_mvp_t", services.REPO / "scripts" / "train_mvp.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.rel(services.REPO / "models" / "x.pt") == "models/x.pt"
    assert mod.rel(Path("/tmp/elsewhere/x.pt")) == "/tmp/elsewhere/x.pt"
    src = (services.REPO / "scripts" / "train_mvp.py").read_text()
    assert "except KeyboardInterrupt" in src and "sys.exit(130)" in src
