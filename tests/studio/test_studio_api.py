"""API + worker integration on CPU: scripted detector for video, fake training subprocess, real dataset import."""
import json
import os
import time
from pathlib import Path

import pytest
import yaml

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from video_logo_masker.mvp.detector import ScriptedDetector  # noqa: E402
from video_logo_masker.studio import jobs, worker  # noqa: E402
from video_logo_masker.studio.api import create_app  # noqa: E402

from .conftest import BOX, make_video, make_yolo_folder  # noqa: E402


class FakeTraining:
    """Stands in for TrainingJob (scripts/train_mvp.py): writes results.csv + a release checkpoint."""

    def __init__(self, config, resume=False, progress=None, cancel=None, python=None, extra_args=None):
        self.cfg = yaml.safe_load(Path(config).read_text())
        self.run_dir = Path(self.cfg["project"]) / self.cfg["run_name"]
        self.log_path = self.run_dir.parent / f"train_{self.cfg['run_name']}.log"
        self.progress, self.cancel_hook, self.pass_fds = progress, cancel, ()
        assert extra_args == ["--no-gpu-lock"]

    def wait(self, poll_s=3):
        self.progress({"stage": "started", "pid": os.getpid(), "log": str(self.log_path)})
        self.log_path.write_text("epoch 1\nepoch 2\n")
        (self.run_dir / "weights").mkdir(parents=True, exist_ok=True)
        (self.run_dir / "results.csv").write_text(
            "epoch,train/box_loss,metrics/mAP50(B),metrics/mAP50-95(B)\n1,1.5,0.3,0.2\n2,1.2,0.5,0.35\n")
        self.progress({"stage": "epoch", "done": 2, "total": 2, "metrics": {"metrics/mAP50(B)": 0.5}})
        Path(self.cfg["release_checkpoint"]).write_bytes(b"fake-checkpoint")
        return {"status": "done", "returncode": 0, "release_checkpoint": self.cfg["release_checkpoint"],
                "eval": {"x": {"mAP50": 0.5}}, "train_seconds": 1}


@pytest.fixture
def client(studio):
    (studio.asset_root / "models" / "logo_test.pt").write_bytes(b"weights")
    (studio.asset_root / "models" / "yolo11n.pt").write_bytes(b"coco")
    with TestClient(create_app(studio)) as c:
        yield c


def run_queue(studio, queue):
    worker.serve(queue, once=True, s=studio)


def test_video_job_end_to_end(client, studio):
    src = make_video(studio.asset_root / "inputs" / "clip.mp4")
    models = client.get("/api/models").json()
    trained = next(m for m in models if m["name"] == "logo_test")
    pretrained = next(m for m in models if m["name"] == "yolo11n")
    assert client.post("/api/process", json={"inputs": [str(src)], "model_id": pretrained["id"]}).status_code == 400
    assert client.post("/api/process", json={"inputs": ["/nope.mp4"], "model_id": trained["id"]}).status_code == 400
    assert client.post("/api/process", json={"inputs": [str(src)], "model_id": trained["id"],
                                             "settings": {"bogus": 1}}).status_code == 400
    r = client.post("/api/process", json={"inputs": [str(studio.asset_root / "inputs")], "model_id": trained["id"],
                                          "settings": {"mask_color": "#ffffff", "encode.preset": "ultrafast",
                                                       "temporal.box_pad_px": 2}})
    assert r.status_code == 200, r.text
    jid = r.json()["id"]
    assert r.json()["status"] == "queued" and r.json()["queue"] == "video"
    jobs.DETECTOR_FACTORY = lambda: ScriptedDetector(lambda i: [(*map(float, BOX), 0.9)])
    run_queue(studio, "train")                 # the training worker must not pick up video jobs
    assert client.get(f"/api/jobs/{jid}").json()["status"] == "queued"
    run_queue(studio, "video")
    j = client.get(f"/api/jobs/{jid}").json()
    assert j["status"] == "done", j
    assert j["progress"]["fraction"] == 1.0 and j["result"]["counts"] == {"masked": 1}
    ex = client.get("/api/exports").json()
    assert len(ex) == 1 and ex[0]["status"] == "masked" and ex[0]["model"] == "logo_test"
    e = client.get(f"/api/exports/{ex[0]['id']}").json()
    assert e["output_exists"] and Path(e["output"]).suffix == ".mp4"
    assert e["report_data"]["validation"]["ok"] and e["report_data"]["target"]["masked_fraction"] == 1.0
    assert len(e["report_data"]["source"]["audio"]) == 1
    for which in ("before", "after", "regions"):
        p = client.get(f"/api/exports/{ex[0]['id']}/preview", params={"which": which})
        assert p.status_code == 200 and p.content[:2] == b"\xff\xd8", which
    o = client.post(f"/api/exports/{ex[0]['id']}/open").json()
    assert o["path"] == str(studio.output_dir)
    assert src.exists()
    dash = client.get("/api/dashboard").json()
    assert dash["exports"] == {"masked": 1}


def test_dataset_import_validate_train_approve(client, studio, tmp_path):
    src = make_yolo_folder(tmp_path / "rf")
    insp = client.post("/api/datasets/inspect", json={"path": str(src)}).json()
    assert insp["layout"] == "roboflow"
    r = client.post("/api/datasets/import", json={"source": "folder", "name": "rf test", "path": str(src)})
    assert r.status_code == 200, r.text
    assert client.post("/api/datasets/import", json={"source": "roboflow", "name": "x", "workspace": "a",
                                                     "project": "b"}).status_code == 400   # no key in env
    run_queue(studio, "cpu")
    j = client.get(f"/api/jobs/{r.json()['id']}").json()
    assert j["status"] == "done", j
    d = next(d for d in client.get("/api/datasets").json() if d["name"] == "rf_test")
    assert d["status"] == "ready" and d["stats"]["counts"]["train"]["images"] == 6
    smp = client.get(f"/api/datasets/{d['id']}/samples", params={"split": "train"}).json()
    img = client.get(f"/api/datasets/{d['id']}/image/train/{smp['items'][0]['name']}")
    assert img.status_code == 200
    v = client.post(f"/api/datasets/{d['id']}/validate").json()
    run_queue(studio, "cpu")
    assert client.get(f"/api/jobs/{v['id']}").json()["status"] == "done"
    base = next(m for m in client.get("/api/models").json() if m["name"] == "yolo11n")
    bad = client.post("/api/train", json={"name": "e1", "dataset_ids": [d["id"]], "base_model_id": base["id"],
                                          "hyperparameters": {"imgsz": 333}})
    assert bad.status_code == 400
    t = client.post("/api/train", json={"name": "e1", "dataset_ids": [d["id"]], "base_model_id": base["id"],
                                        "hyperparameters": {"epochs": 2, "batch": 4, "imgsz": 320, "lr0": 0.01,
                                                            "mosaic": 0.0}})
    assert t.status_code == 200, t.text
    cfg = yaml.safe_load(Path(t.json()["params"]["config"]).read_text())
    assert cfg["train"]["epochs"] == 2 and cfg["train"]["mosaic"] == 0.0 and cfg["eval_sets"]
    data = yaml.safe_load(Path(cfg["data"]).read_text())
    assert data["names"] == {0: "logo_watermark"} and data["train"][0].endswith("images/train")
    jobs.TRAINING_JOB_CLS = FakeTraining
    run_queue(studio, "video")                 # the video worker must not pick up training jobs
    assert client.get(f"/api/jobs/{t.json()['id']}").json()["status"] == "queued"
    run_queue(studio, "train")
    tj = client.get(f"/api/jobs/{t.json()['id']}").json()
    assert tj["status"] == "done", tj
    m = client.get("/api/models").json()
    new = next(x for x in m if x["name"] == "e1")
    assert new["kind"] == "trained" and new["metrics"]["val_best"]["metrics/mAP50(B)"] == 0.5
    met = client.get(f"/api/jobs/{t.json()['id']}/metrics").json()
    assert len(met["epochs"]) == 2
    assert client.post(f"/api/models/{base['id']}/approve").status_code == 400
    assert client.post(f"/api/models/{new['id']}/approve").json()["approved"] == 1
    assert client.get("/api/dashboard").json()["active_model"]["name"] == "e1"
    assert client.post("/api/train", json={"name": "e1", "dataset_ids": [d["id"]],
                                           "base_model_id": base["id"]}).status_code == 400   # name taken
    assert client.delete(f"/api/models/{new['id']}").status_code == 400                      # approved
    other = next(x for x in m if x["name"] == "logo_test")
    assert client.post(f"/api/models/{other['id']}/approve").status_code == 200
    blocked = client.delete(f"/api/models/{new['id']}")
    assert blocked.status_code == 400 and "rollback target" in blocked.json()["detail"]
    assert client.post(f"/api/models/{other['id']}/approve").status_code == 200   # previous is now `other` itself
    ckpt = Path(new["path"])
    r = client.delete(f"/api/models/{new['id']}").json()
    assert r["file_deleted"] and not ckpt.exists()
    assert all(x["id"] != new["id"] for x in client.get("/api/models").json())


def test_cancel_queued_and_ws(client, studio):
    src = make_video(studio.asset_root / "inputs" / "c2.mp4", seconds=1)
    mid = next(m for m in client.get("/api/models").json() if m["name"] == "logo_test")["id"]
    jid = client.post("/api/process", json={"inputs": [str(src)], "model_id": mid}).json()["id"]
    assert client.post(f"/api/jobs/{jid}/cancel").json()["status"] == "cancelled"
    with client.websocket_connect("/ws") as ws:
        hello = ws.receive_json()
        assert hello["type"] == "hello" and any(j["id"] == jid for j in hello["jobs"])
        tick = ws.receive_json()
        assert tick["type"] == "tick" and "host" in tick["system"]


def test_mask_defaults_preview_and_job_settings(client, studio):
    d = client.get("/api/process/defaults").json()["settings"]
    assert d["mask.type"] == "solid" and d["mask.color"] == "#ffffff" and d["mask.opacity"] == 1.0
    assert d["mask.padding_px"] == 0 and "mask_color" not in d
    for q in ("type=solid&color=%23ff0000&opacity=0.5", "type=blur&blur_strength=12", "type=pixelate&pixel_size=8&padding_px=4"):
        r = client.get(f"/api/process/mask_preview?{q}")
        assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg" and r.content[:2] == b"\xff\xd8"
        assert r.headers["x-mask-box"] == "sample"
    src = make_video(studio.asset_root / "inputs" / "clip.mp4")
    r = client.get(f"/api/process/mask_preview?path={src}&type=pixelate")
    assert r.status_code == 200 and r.headers["x-mask-box"] == "example"
    assert client.get("/api/process/mask_preview?type=smear").status_code == 400
    trained = next(m for m in client.get("/api/models").json() if m["name"] == "logo_test")
    assert client.post("/api/process", json={"inputs": [str(src)], "model_id": trained["id"],
                                             "settings": {"mask.type": "smear"}}).status_code == 400
    r = client.post("/api/process", json={"inputs": [str(src)], "model_id": trained["id"],
                                          "settings": {"mask.type": "pixelate", "mask.pixel_size": 6,
                                                       "mask.padding_px": 2, "encode.preset": "ultrafast"}})
    assert r.status_code == 200, r.text
    jid = r.json()["id"]
    jobs.DETECTOR_FACTORY = lambda: ScriptedDetector(lambda i: [(*map(float, BOX), 0.9)])
    run_queue(studio, "video")
    j = client.get(f"/api/jobs/{jid}").json()
    assert j["status"] == "done", j
    assert j["params"]["settings"]["mask.type"] == "pixelate"
    ex = client.get("/api/exports").json()[0]
    assert ex["config"]["mask.type"] == "pixelate"
    e = client.get(f"/api/exports/{ex['id']}").json()
    assert e["report_data"]["config"]["mask"] == {"type": "pixelate", "padding_px": 2, "pixel_size": 6}
    assert e["report_data"]["validation"]["ok"]
    dg = client.get(f"/api/exports/{ex['id']}/diagnostics").json()
    assert dg["mask"]["type"] == "pixelate"
    r = client.get(f"/api/process/mask_preview?path={src}&type=blur")       # now the last export's target box
    assert r.status_code == 200 and r.headers["x-mask-box"] == "target of the last export"


def test_delete_scanned_model_dataset_experiment_export(client, studio):
    models = client.get("/api/models").json()
    logo = next(m for m in models if m["name"] == "logo_test")
    base = next(m for m in models if m["name"] == "yolo11n")
    extra = studio.asset_root / "models" / "yolo11m.pt"
    extra.write_bytes(b"coco-m")
    extra_m = next(m for m in client.get("/api/models").json() if m["name"] == "yolo11m")
    # scanned/pretrained: registry entry removed, file kept unless delete_file; rescan never re-adds it
    r = client.delete(f"/api/models/{extra_m['id']}").json()
    assert r["removed"] == extra_m["id"] and not r["file_deleted"] and extra.exists()
    assert all(m["name"] != "yolo11m" for m in client.get("/api/models").json())
    assert client.delete(f"/api/models/{extra_m['id']}").status_code == 404
    kept = studio.asset_root / "models" / "other.pt"
    kept.write_bytes(b"x")
    oid = next(m for m in client.get("/api/models").json() if m["name"] == "other")["id"]
    r = client.delete(f"/api/models/{oid}", params={"delete_file": True}).json()
    assert r["file_deleted"] and not kept.exists()
    # never the active model (pipeline default / approved)
    assert client.post(f"/api/models/{logo['id']}/approve").status_code == 200
    blocked = client.delete(f"/api/models/{logo['id']}", params={"delete_file": True})
    assert blocked.status_code == 400 and "active" in blocked.json()["detail"] and Path(logo["path"]).exists()
    assert client.delete(f"/api/models/{base['id']}").status_code == 200

    # datasets: only those inside the Studio folder
    src = make_yolo_folder(studio.asset_root / "ds_src")
    d = client.post("/api/datasets/import", json={"source": "folder", "name": "tmp_ds", "path": str(src)})
    assert d.status_code == 200, d.text
    run_queue(studio, "cpu")
    dsets = client.get("/api/datasets").json()
    imported = next(x for x in dsets if x["name"] == "tmp_ds")
    assert Path(imported["path"]).is_dir()
    bd = studio.home / "builds" / "tmp_ds"
    bd.mkdir(parents=True)
    (bd / "config.yaml").write_text("x: 1")
    (bd / "build.log").write_text("log")
    assert client.delete(f"/api/datasets/{imported['id']}").json()["paths_deleted"]
    assert not (bd / "config.yaml").exists() and (bd / "build.log").exists()
    assert not Path(imported["path"]).exists() and src.exists()
    assert all(x["name"] != "tmp_ds" for x in client.get("/api/datasets").json())
    assert client.delete(f"/api/datasets/{imported['id']}").status_code == 404

    # experiments: studio folders only, blocked while a registered model came from them
    exp = studio.home / "experiments" / "e_old"
    exp.mkdir(parents=True)
    (exp / "results.csv").write_text("epoch,metrics/mAP50(B)\n1,0.5\n")
    (studio.home / "experiments" / "train_e_old.log").write_text("log")
    assert any(e["id"] == "studio:e_old" for e in client.get("/api/experiments").json())
    assert client.delete("/api/experiments/runs:e_old").status_code == 400
    assert client.delete("/api/experiments/studio:nope").status_code == 404
    assert client.delete("/api/experiments/studio:e_old").status_code == 200
    assert not exp.exists() and (studio.home / "experiments" / "train_e_old.log").exists()

    # exports: row + files inside the Studio folder; a row sharing the output keeps the file
    out = studio.home / "outputs" / "a_masked.mp4"
    out.parent.mkdir(parents=True)
    out.write_bytes(b"v")
    side = Path(str(out) + ".report.json")
    side.write_text("{}")
    from video_logo_masker.studio.db import DB
    db = DB(studio.home / "studio.db")
    for st in ("masked", "skipped_exists"):
        db.exec("insert into exports(input, output, status) values(?,?,?)", ("/in.mp4", str(out), st))
    e1, e2 = [r["id"] for r in client.get("/api/exports").json()][::-1]
    r = client.delete(f"/api/exports/{e1}").json()
    assert r["output_shared_with_other_rows"] and out.exists()
    r = client.delete(f"/api/exports/{e2}").json()
    assert not out.exists() and not side.exists() and len(r["files_deleted"]) == 2
    assert client.delete(f"/api/exports/{e2}").status_code == 404
    linked = next(x for x in client.get("/api/datasets").json() if x["kind"] == "linked") if any(
        x["kind"] == "linked" for x in client.get("/api/datasets").json()) else None
    if linked:
        assert client.delete(f"/api/datasets/{linked['id']}").status_code == 400
