"""Milestone 2 part 2: GPU queue policy/priority/admission/history, synthetic dataset builds (preview, progress,
registration, cancel), processing diagnostics (timeline sidecar, target explanation, overlay frames)."""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

fastapi = pytest.importorskip("fastapi")
cv2 = pytest.importorskip("cv2")
from fastapi.testclient import TestClient  # noqa: E402

from video_logo_masker.mvp import pipeline  # noqa: E402
from video_logo_masker.mvp.detector import ScriptedDetector  # noqa: E402
from video_logo_masker.studio import builds, diag, jobs, scheduler, worker  # noqa: E402
from video_logo_masker.studio.api import create_app  # noqa: E402
from video_logo_masker.studio.db import DB  # noqa: E402
from video_logo_masker.studio.settings import REPO  # noqa: E402

from .conftest import BOX, make_video  # noqa: E402


@pytest.fixture
def client(studio):
    (studio.asset_root / "models" / "yolo11n.pt").write_bytes(b"coco")
    with TestClient(create_app(studio)) as c:
        yield c


# ------------------------------------------------------------------------------------------- scheduling ----
def _w(i, kind, prio=0, age=0.0, reason="gpu_lease", seq=None):
    return {"id": i, "kind": kind, "priority": prio, "seq": seq, "updated": time.time() - age,
            "progress": {"gpu_wait": {"reason": reason}}, "title": f"{kind} {i}"}


def test_queue_policy_order():
    now = time.time()
    train, video = _w(1, "train"), _w(2, "video")
    assert scheduler.ahead_of("video_first", train, [video], now)["id"] == 2
    assert scheduler.ahead_of("video_first", video, [train], now) is None
    assert scheduler.ahead_of("training_first", video, [train], now)["id"] == 1
    assert scheduler.ahead_of("fifo", video, [train], now)["id"] == 1          # arrival order
    assert scheduler.ahead_of("fifo", train, [video], now) is None
    assert scheduler.ahead_of("fifo", train, [_w(2, "video", prio=5)], now)["id"] == 2   # priority beats arrival
    assert scheduler.ahead_of("video_first", train, [_w(2, "video", age=120)], now) is None  # dead worker ignored
    assert scheduler.ahead_of("video_first", train, [_w(2, "video", reason="vram")], now) is None  # cannot start
    assert scheduler.ahead_of("video_first", train, [_w(3, "dataset_build")], now) is None  # CPU job


def test_scheduler_waits_for_turn(studio):
    calls, turns = [], iter([{"id": 9, "kind": "video"}, {"id": 9, "kind": "video"}, None, None])
    sch = scheduler.GpuScheduler({"index": 0, "check_vram": False, "poll_s": 0.1}, sleep=lambda s: None)
    with sch.acquire("t", 1, calls.append, lambda: False, turn=lambda: next(turns)) as lease:
        assert lease is not None
    assert [c["reason"] for c in calls] == ["queue", "queue"] and calls[0]["ahead"]["id"] == 9
    with pytest.raises(InterruptedError):
        with sch.acquire("t", 1, calls.append, lambda: True, turn=lambda: {"id": 1, "kind": "video"}):
            pass


def test_vram_need_change_applies_while_waiting(studio):
    need = {"mb": 3000}
    calls = []

    def waiting(info):
        calls.append(info)
        if len(calls) == 2:
            need["mb"] = 500          # user lowers the need on the Queue page while the job waits

    sch = scheduler.GpuScheduler({"index": 0, "check_vram": True, "poll_s": 0.1}, free_mb_fn=lambda: 1000,
                                 sleep=lambda s: None)
    with sch.acquire("t", lambda: need["mb"], waiting, lambda: False) as lease:
        assert lease is not None
    assert calls[0] == {"reason": "vram", "free_mb": 1000, "need_mb": 3000} and len(calls) == 2


def test_claim_priority_and_move(studio):
    db = DB(studio.db_path)
    a, b, c = (db.create_job("dataset_analyze", {"dataset_id": i}, f"j{i}") for i in range(3))
    order = lambda: [r["id"] for r in db.q("select id from jobs where status='queued' order by " + db.ORDER)]  # noqa
    assert order() == [a, b, c]
    db.move_job(c, "up")
    assert order() == [a, c, b]
    db.move_job(a, "down")
    assert order() == [c, a, b]
    db.update_job(b, priority=5)
    assert order() == [b, c, a]
    db.move_job(c, "up")              # crosses into the priority-5 group, ahead of b
    assert order() == [c, b, a] and db.job(c)["priority"] == 5
    assert db.claim("cpu", 1)["id"] == c


def test_queue_api(client, studio):
    db = DB(studio.db_path)
    t = db.create_job("train", {"config": "x"}, "Train x")
    v = db.create_job("video", {"files": []}, "Mask y")
    cpu = db.create_job("dataset_analyze", {"dataset_id": 1}, "Analyze")
    q = client.get("/api/queue").json()
    assert q["policy"] == "video_first" and {r["id"] for r in q["jobs"]} == {t, v, cpu}
    assert q["gpu_order"] == [v, t]
    assert client.put("/api/scheduler", json={"policy": "bogus"}).status_code == 400
    assert client.put("/api/scheduler", json={"policy": "training_first"}).json()["policy"] == "training_first"
    assert client.get("/api/queue").json()["gpu_order"] == [t, v]
    assert client.post(f"/api/jobs/{t}/priority", json={"priority": 3}).json()["priority"] == 3
    assert client.post(f"/api/jobs/{v}/vram", json={"vram_need_mb": 1234}).json()["vram_need_mb"] == 1234
    assert client.post(f"/api/jobs/{cpu}/vram", json={"vram_need_mb": 1}).status_code == 400
    row = next(r for r in client.get("/api/queue").json()["jobs"] if r["id"] == v)
    assert row["need_mb"] == 1234 and row["uses_gpu"]
    assert client.post(f"/api/jobs/{v}/move", json={"direction": "sideways"}).status_code == 422
    client.post(f"/api/jobs/{v}/cancel")
    assert client.post(f"/api/jobs/{v}/priority", json={"priority": 1}).status_code == 400


def test_gpu_history_recorded(studio):
    db = DB(studio.db_path)
    jid = db.create_job("train", {}, "t")
    db.update_job(jid, vram_need_mb=77)
    ctx = jobs.JobContext(db, studio, db.job(jid))
    with ctx.gpu("test", 1) as lease:
        assert lease is not None
        time.sleep(0.2)
    g = db.job(jid)["gpu"]
    assert g["need_mb"] == 77 and g["run_s"] >= 0.2 and "wait_s" in g and isinstance(g["samples"], list)


# --------------------------------------------------------------------------------------- dataset builds ----
def _assets(root: Path) -> None:
    """Tiny frames/logos library in the asset-root layout the Studio reads (datasets/mvp/{frames,logos})."""
    from PIL import Image, ImageDraw
    mvp = root / "datasets" / "mvp"
    fman = {}
    for name, role in (("vid_a", "train"), ("vid_b", "val"), ("vid_c", "test")):
        d = mvp / "frames" / name
        d.mkdir(parents=True)
        for i in range(3):
            im = Image.new("RGB", (640, 360), (30 + 40 * i, 60, 90))
            ImageDraw.Draw(im).rectangle((100, 100, 300, 200), fill=(200, 180, 40))
            im.save(d / f"f{i}.jpg")
        fman[name] = {"role": role, "exclude": [], "frames": 3}
    (mvp / "frames" / "manifest.json").write_text(json.dumps(fman))
    logos = []
    for split in ("train", "val", "test"):
        (mvp / "logos" / split).mkdir(parents=True)
        for k, src in enumerate(("srcA", "srcB")):
            lid = f"{src}_{split}_{k}"
            im = Image.new("RGBA", (120, 60), (0, 0, 0, 0))
            ImageDraw.Draw(im).rectangle((5, 5, 115, 55), fill=(255, 255, 255, 255), outline=(255, 0, 0, 255), width=4)
            ImageDraw.Draw(im).text((20, 20), "LOGO", fill=(0, 0, 0, 255))
            im.save(mvp / "logos" / split / f"{lid}.png")
            logos.append({"id": lid, "split": split, "source": src, "identity_group": f"brand{k}"})
    (mvp / "logos" / "manifest.json").write_text(json.dumps({"sources": {}, "logos_per_split": {},
                                                             "identity_groups_per_split": {}, "logos": logos}))


def _req(**kw):
    return {"synthetic": {"counts": {"train": 12, "val": 4, "test": 0}, "opacity": [0.6, 1.0],
                          "styles": {"original": 1, "white": 1}}, "seed": 7, **kw}


def test_build_validation(studio):
    _assets(studio.asset_root)
    d = builds.defaults(studio)
    assert {v["name"] for v in d["videos"]} == {"vid_a", "vid_b", "vid_c"}
    assert d["logo_sources"] == {"srcA": {"train": 1, "val": 1, "test": 1}, "srcB": {"train": 1, "val": 1, "test": 1}}
    cfg = builds.validate(studio, _req(logo_sources=["srcA"]))
    assert cfg["synthetic"]["counts"] == {"train": 12, "val": 4, "test": 0} and cfg["seed"] == 7
    assert cfg["synthetic"]["styles"] == {"original": 1.0, "white": 1.0}
    assert cfg["frames_root"].endswith("datasets/mvp/frames") and cfg["real_annotated"]["groups"] == {}
    bad = [({"synthetic": {"opacity": [0.9, 0.2]}}, "opacity"), ({"synthetic": {"styles": {"neon": 1}}}, "neon"),
           ({"synthetic": {"styles": {"white": 0}}}, "at least one"), ({"videos": ["vid_a"]}, "val split"),
           ({"synthetic": {"counts": {"train": 0, "val": 1}}}, "at least 1"), ({"logo_sources": ["nope"]}, "unknown"),
           ({"synthetic": {"foo": 1}}, "unknown setting")]
    for body, msg in bad:
        with pytest.raises(ValueError, match=msg):
            builds.validate(studio, {**_req(), **body} if "synthetic" not in body else
                            {**_req(), "synthetic": {**_req()["synthetic"], **body["synthetic"]}})


def test_builder_cli_preview_and_build(studio, tmp_path):
    """The real build_mvp_dataset.py: preview sheet, PROGRESS lines, filters, data.yaml, leakage check."""
    _assets(studio.asset_root)
    cfg = builds.validate(studio, _req(videos=["vid_a", "vid_b"], logo_sources=["srcB"]))
    p = builds.write_config(cfg, tmp_path / "cfg.yaml", tmp_path / "out", "ds1")
    r = subprocess.run([sys.executable, "scripts/dataset/build_mvp_dataset.py", "--config", str(p), "preview", "synth",
                        "yaml"], cwd=REPO, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    prog = [json.loads(l[9:]) for l in r.stdout.splitlines() if l.startswith("PROGRESS ")]
    assert {"step": "synth", "split": "val", "done": 16, "total": 16} in prog
    ds = tmp_path / "out" / "ds1"
    assert (ds / "_preview" / "sheet.jpg").exists() and cv2.imread(str(ds / "_preview" / "sheet.jpg")) is not None
    assert len(list((ds / "images" / "train").glob("*.jpg"))) == 12 and len(list((ds / "images" / "val").glob("*"))) == 4
    man = json.loads((ds / "dataset_manifest.json").read_text())
    assert man["leakage_violations"] == 0 and not (ds / "data_test_real.yaml").exists()
    recs = [json.loads(l) for l in (ds / "synthetic_train.jsonl").open()]
    assert {Path(r["background"]).parent.name for r in recs} == {"vid_a"}
    assert all(lg["logo"].startswith("srcB") for r in recs for lg in r["logos"])
    assert all(0.6 <= lg["opacity"] <= 1.0 for r in recs for lg in r["logos"])


def test_build_jobs_via_api(client, studio):
    _assets(studio.asset_root)
    db = DB(studio.db_path)
    assert client.post("/api/builds", json=_req()).status_code == 400            # name required
    assert client.post("/api/builds/preview", json=_req(synthetic={"opacity": [2, 3]})).status_code == 400
    pj = client.post("/api/builds/preview", json={**_req(), "preview_count": 6}).json()
    worker.serve("cpu", once=True, s=studio)
    j = db.job(pj["id"])
    assert j["status"] == "done", j["error"]
    assert j["result"]["samples"] == 6
    assert client.get(f"/api/builds/preview/{pj['id']}/sheet.jpg").headers["content-type"] == "image/jpeg"
    bj = client.post("/api/builds", json={**_req(), "name": "Syn Test"}).json()
    assert client.post("/api/builds", json={**_req(), "name": "syn_test"}).status_code == 400   # already queued
    worker.serve("cpu", once=True, s=studio)
    j = db.job(bj["id"])
    assert j["status"] == "done", j["error"]
    d = client.get(f"/api/datasets/{j['result']['dataset_id']}").json()
    assert d["name"] == "Syn_Test" and d["status"] == "ready" and d["kind"] == "built"
    assert d["stats"]["counts"]["train"]["images"] == 12
    assert Path(d["source"]["config"]).exists() and j["progress"]["fraction"] > 0.5
    assert db.job(j["result"]["analyze_job"])["kind"] == "dataset_analyze"
    # cancel during the build: partial output removed, dataset row gone
    bj2 = client.post("/api/builds", json={**_req(synthetic={"counts": {"train": 3000, "val": 10}}), "name": "big"}).json()
    import threading
    th = threading.Thread(target=worker.serve, args=("cpu",), kwargs={"once": True, "s": studio})
    db.update_job(j["result"]["analyze_job"], status="cancelled")
    th.start()
    for _ in range(200):
        if (db.job(bj2["id"])["progress"] or {}).get("done"):
            break
        time.sleep(0.1)
    client.post(f"/api/jobs/{bj2['id']}/cancel")
    th.join(timeout=120)
    assert db.job(bj2["id"])["status"] == "cancelled"
    assert not (studio.home / "datasets" / "big").exists()
    assert not db.one("select id from datasets where name='big'")


# ------------------------------------------------------------------------------------------ diagnostics ----
def _cfg(tmp_path):
    return pipeline.PipelineConfig.load(None, {"output_dir": str(tmp_path / "out"), "encode.preset": "ultrafast",
                                               "detector.batch_size": 4})


def test_diagnostics_sidecar_and_api(client, studio, tmp_path):
    src = make_video(tmp_path / "in.mp4", seconds=3)
    det = ScriptedDetector(lambda i: [(*map(float, BOX), 0.9), (10.0, 200.0, 40.0, 230.0, 0.3)] if i < 60 else [])
    r = pipeline.process_video(src, _cfg(tmp_path), det)
    sc = json.loads(Path(r["diagnostics_file"]).read_text())
    assert sc["n_frames"] == 75 and len(sc["timeline"]["detections"]) == 75 and sc["bin_frames"] == 1
    assert sc["timeline"]["target_source"][0] == 3 and sum(sc["timeline"]["mask_fraction"]) > 0
    assert sc["detections"][0][0] == 0 and len(sc["detections"][0][1]) == 2
    assert any(t["is_target"] for t in sc["tracks"])
    assert {"detect_s", "verify_s", "decode_track_s"} <= set(r["timing"])
    st = diag.at_frame(sc, 10)
    assert st["mask"] is not None and st["tracks"] and len(st["detections"]) == 2
    ex = diag.explain(json.loads(Path(r["report"]).read_text()))
    assert "highest final score" in ex["why"] and any(s["is_target"] for s in ex["sites"])
    db = DB(studio.db_path)
    eid = db.exec("insert into exports(job_id, input, output, status, report, model, model_sha, config, created) "
                  "values(?,?,?,?,?,?,?,?,?)", (0, str(src), r["output"], r["status"], r["report"], "m", "x", "{}",
                                                time.time()))
    d = client.get(f"/api/exports/{eid}/diagnostics").json()
    assert d["has_timeline"] and d["timeline"]["max_conf"][0] == 0.9 and d["timings"]
    img = client.get(f"/api/exports/{eid}/frame", params={"t": 0.4})
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
    assert client.get(f"/api/exports/{eid}/frame-state", params={"t": 0.4}).json()["mask"]
    assert client.get(f"/api/exports/{eid}/report.json").json()["status"] == "masked"
    assert client.get(f"/api/exports/{eid}/diagnostics.json").json()["version"] == 1


def test_diagnostics_no_target_explains(tmp_path):
    src = make_video(tmp_path / "in.mp4", seconds=2)
    det = ScriptedDetector(lambda i: [(*map(float, BOX), 0.9)] if i in (4, 6) else [])   # too few hits
    r = pipeline.process_video(src, _cfg(tmp_path), det)
    rep = json.loads(Path(r["report"]).read_text())
    assert rep["status"] == "no_logo_verified" and rep["sites"]
    ex = diag.explain(rep)
    assert "No site passed" in ex["why"] and "detector hits" in ex["why"]
    assert json.loads(Path(rep["diagnostics_file"]).read_text())["timeline"]["target_source"] == [0] * 50


def test_diagnostics_can_be_disabled(tmp_path):
    src = make_video(tmp_path / "in.mp4", seconds=1)
    cfg = pipeline.PipelineConfig.load(None, {"output_dir": str(tmp_path / "out"), "encode.preset": "ultrafast",
                                              "diagnostics": False})
    r = pipeline.process_video(src, cfg, ScriptedDetector(lambda i: [(*map(float, BOX), 0.9)]))
    assert "diagnostics_file" not in json.loads(Path(r["report"]).read_text())
