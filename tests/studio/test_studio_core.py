"""CPU tests for the Studio job DB, GPU scheduler and dataset tools (no GPU, no network)."""
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from video_logo_masker.studio import datasets as ds
from video_logo_masker.studio import jobs
from video_logo_masker.studio.db import DB
from video_logo_masker.studio.scheduler import GpuScheduler
from video_logo_masker.studio.settings import REPO

from .conftest import make_yolo_folder


def test_claim_is_per_queue_and_cancel_and_recover(tmp_path):
    db = DB(tmp_path / "s.db")
    t = db.create_job("train", {})
    v = db.create_job("video", {})
    c = db.create_job("dataset_import", {})
    assert db.claim("video", os.getpid())["id"] == v          # training and video are separate queues
    assert db.claim("video", os.getpid()) is None
    assert db.claim("cpu", os.getpid())["id"] == c
    assert db.request_cancel(t)["status"] == "cancelled"      # queued job: cancelled immediately
    assert db.claim("train", os.getpid()) is None
    db.update_job(v, status="running", worker_pid=999999999)  # dead worker
    assert db.recover("video") == [v]
    assert db.job(v)["status"] == "interrupted"


def _hold_lock(lock: Path, release_flag: Path) -> subprocess.Popen:
    code = ("import sys,time,pathlib;sys.path.insert(0,%r);from video_logo_masker.mvp.gpu import GpuLease\n"
            "with GpuLease('other-worker'):\n print('held',flush=True)\n"
            " while not pathlib.Path(%r).exists(): time.sleep(0.05)\n") % (str(REPO / "src"), str(release_flag))
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True,
                         env={**os.environ, "VLM_GPU_LOCK": str(lock)})
    assert p.stdout.readline().strip() == "held"
    return p


def test_scheduler_waits_for_lease_then_runs(studio, tmp_path):
    lock = Path(os.environ["VLM_GPU_LOCK"])
    flag = tmp_path / "release"
    holder = _hold_lock(lock, flag)
    db = DB(studio.db_path)
    jid = db.create_job("video", {})
    job = db.claim("video", os.getpid())
    ctx = jobs.JobContext(db, studio, job)
    got = {}

    def run():
        with ctx.gpu("studio-video-worker", 1):
            got["status_inside"] = "held"
            ctx.running()
    th = threading.Thread(target=run)
    th.start()
    deadline = time.time() + 10
    while db.job(jid)["status"] != "waiting_gpu" and time.time() < deadline:
        time.sleep(0.05)
    j = db.job(jid)
    assert j["status"] == "waiting_gpu"                       # visible to the UI, no crash
    assert j["progress"]["gpu_wait"]["holder"]["owner"] == "other-worker"
    assert "status_inside" not in got
    flag.touch()
    th.join(10)
    holder.wait(10)
    assert got["status_inside"] == "held"
    assert db.job(jid)["status"] == "running"


def test_scheduler_vram_shortfall_waits_and_cancel(tmp_path, monkeypatch):
    monkeypatch.setenv("VLM_GPU_LOCK", str(tmp_path / "g.lock"))
    free = iter([100.0, 100.0, 5000.0])
    calls = []
    sch = GpuScheduler({"poll_s": 0.1}, free_mb_fn=lambda: next(free), sleep=lambda s: None)
    with sch.acquire("t", 4000, calls.append, lambda: False):
        pass
    assert [c["reason"] for c in calls] == ["vram", "vram"]
    sch2 = GpuScheduler({"poll_s": 0.1}, free_mb_fn=lambda: 10.0, sleep=lambda s: None)
    with pytest.raises(InterruptedError):
        with sch2.acquire("t", 4000, lambda i: None, lambda: True):
            pass


def test_inspect_convert_validate_and_duplicates(tmp_path):
    src = make_yolo_folder(tmp_path / "rf")
    before = sorted(str(p) + str(p.stat().st_mtime_ns) for p in src.rglob("*"))
    info = ds.inspect(src)
    assert info["layout"] == "roboflow" and set(info["splits"]) == {"train", "val"}
    assert {c["name"] for c in info["classes"]} == {"cnn", "bbc"}
    dest = tmp_path / "conv"
    conv = ds.convert(src, dest, keep_classes=[0, 1])
    assert conv["splits"]["train"]["images"] == 6 and conv["splits"]["val"]["images"] == 2
    lab = (dest / "labels" / "train" / "train_1.txt").read_text().splitlines()
    assert len(lab) == 2 and all(l.startswith("0 ") for l in lab)  # both classes -> logo_watermark, polygon -> box
    poly = [float(x) for x in lab[1].split()[1:]]
    assert poly == pytest.approx([0.2, 0.2, 0.2, 0.2])
    only_cnn = ds.convert(src, tmp_path / "conv2", keep_classes=[0])
    assert only_cnn["dropped_boxes"] == {1: 5}
    assert sorted(str(p) + str(p.stat().st_mtime_ns) for p in src.rglob("*")) == before   # source untouched
    shutil.copy2(dest / "images" / "train" / "train_1.jpg", dest / "images" / "val" / "leak.jpg")
    (dest / "labels" / "val" / "leak.txt").write_text("0 0.5 0.5 1.5 0.2\n")              # out of range
    v = ds.validate(dest)
    assert v["duplicates"]["exact_cross_split"] == 1
    assert v["totals"]["out_of_range"] == 1 and not v["ok"]
    assert v["splits"]["train"]["negatives"] == 2
    smp = ds.samples(dest, "train", which="positive")
    assert all(it["boxes"] for it in smp["items"]) and len(smp["items"]) == 4


def test_flat_folder_gets_deterministic_val_split(tmp_path):
    src = make_yolo_folder(tmp_path / "rf", n_train=40, n_val=0)
    flat = tmp_path / "flat"
    shutil.copytree(src / "train", flat)
    info = ds.convert(flat, tmp_path / "c")
    assert info["created_val_split"] and info["layout"] == "flat"
    assert info["splits"]["train"]["images"] + info["splits"].get("val", {"images": 0})["images"] == 40
    again = ds.convert(flat, tmp_path / "c2")
    assert again["splits"] == info["splits"]


def test_zip_extract_and_find_root(tmp_path):
    import zipfile
    src = make_yolo_folder(tmp_path / "rf")
    z = tmp_path / "d.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for p in src.rglob("*"):
            zf.write(p, "nested/" + str(p.relative_to(src)))
    root = ds.extract_zip(z, tmp_path / "x")
    assert root.name == "nested" and ds.detect_layout(root)["layout"] == "roboflow"


def test_video_overrides_validation():
    ov = jobs.video_overrides({"mask_color": "#ff0000", "temporal.min_hits": 4}, "/m.pt")
    assert ov["mask_color"] == [255, 0, 0] and ov["detector.weights"] == "/m.pt"
    with pytest.raises(ValueError):
        jobs.video_overrides({"rm -rf": 1}, "/m.pt")
    with pytest.raises(ValueError):
        jobs.parse_color("#12")
    ov = jobs.video_overrides({"mask.type": "blur", "mask.blur_strength": 9, "mask.color": "red"}, "/m.pt")
    assert ov["mask.type"] == "blur" and ov["mask.color"] == "#ff0000"
    for bad in ({"mask.type": "smear"}, {"mask.opacity": 0}, {"mask.pixel_size": 1}, {"mask.color": "#12"}):
        with pytest.raises(ValueError):
            jobs.video_overrides(bad, "/m.pt")
