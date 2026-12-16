#!/usr/bin/env python3
"""Milestone 2 browser smoke test (headless Chrome over the DevTools protocol, real stack, real data).

  --part a : dataset analytics (run from the UI, heatmaps, issue thumbnails, near-duplicate clusters),
             experiment comparison (pick 2 runs, curves, test metrics, config diff, "Measure on GPU"),
             model versions (notes/tags, approve, lineage, export bundle, roll back)
  --part b : GPU queue (priorities, reorder, cancel queued, VRAM-aware admission, policy), synthetic dataset
             generation (sample sheet preview, build job, registration), processing diagnostics
             (timeline, candidate sites, stage timings, scrubber overlay, report.json),
             mask styles (--sections mask: type selector, per-type controls, live preview, a pixelate job and its
             mask settings in the job card / Export & History / diagnostics)

Usage: python scripts/studio_ui_smoke_m2.py --part a --runs runs:yolo11s_lw_v1,runs:yolo11s_lw_v2_hn \\
          --analyze-dataset channel-logo-detection --issues-dataset logo_watermark_v1 --model logo_watermark_yolo11s_v1
Screenshots go to --out (default data/studio/ui_smoke_m2) as m2_*.png.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("studio_ui_smoke", HERE / "studio_ui_smoke.py")
smoke = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(smoke)
Page, api = smoke.Page, smoke.api


def post(url: str, path: str, body: dict | None = None, method: str = "POST"):
    import urllib.request
    req = urllib.request.Request(url + path, data=json.dumps(body or {}).encode(), method=method,
                                 headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def wait_job(U: str, jid: int, timeout: float = 600) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        j = api(U, f"/api/jobs/{jid}")
        if j["status"] not in ("queued", "starting", "waiting_gpu", "running"):
            return j
        time.sleep(1)
    raise TimeoutError(f"job {jid}")


def part_a(p: Page, U: str, a, shot, checks: dict) -> bool:
    # ---- 1. dataset analytics
    p.goto(U + "/datasets", "page-datasets")
    p.wait("document.querySelectorAll('[data-testid=dataset-table] tbody tr').length > 0", 20, "dataset rows")
    p.click_text("[data-testid=dataset-table] tbody tr", a.analyze_dataset)
    p.click("tab-analytics")
    before = {j["id"] for j in api(U, "/api/jobs?kind=dataset_analyze")}
    p.click("analyze")
    jid = None
    for _ in range(50):
        new = [j for j in api(U, "/api/jobs?kind=dataset_analyze") if j["id"] not in before]
        if new:
            jid = new[0]["id"]
            break
        time.sleep(0.2)
    assert jid, "analysis job not created"
    j = wait_job(U, jid, 600)
    checks["analyze_job"] = {"id": jid, "status": j["status"], "result": j.get("result")}
    p.wait("!!document.querySelector('[data-testid=heat-position] rect') && !!document.querySelector('[data-testid=split-table]')", 30, "heatmaps")
    shot("datasets_analytics")
    p.click_text("[data-testid=dataset-table] tbody tr", a.issues_dataset)
    p.click("tab-analytics")
    p.wait("!!document.querySelector('[data-testid=issue-tiny_box]')", 30, "issue chips")
    p.click("issue-tiny_box")
    p.wait("[...document.querySelectorAll('[data-testid=issues] img')].filter(i => i.complete && i.naturalWidth > 0).length >= 6", 30, "issue thumbnails")
    p.wait("[...document.querySelectorAll('[data-testid=near-dups] img')].filter(i => i.complete && i.naturalWidth > 0).length >= 2", 30, "cluster thumbnails")
    checks["issues_text"] = p.js("document.querySelector('[data-testid=issues]').textContent.slice(0, 160)")
    checks["leakage_text"] = p.js("document.querySelector('[data-testid=near-dups]').textContent.slice(0, 220)")
    shot("datasets_analytics_issues_clusters")
    # ---- 2. experiment comparison
    p.goto(U + "/experiments", "page-experiments")
    p.wait("document.querySelectorAll('[data-testid=runs] tbody tr').length >= 2", 20, "runs")
    for rid in a.runs:
        p.click(f"pick-{rid.split(':', 1)[1]}")
    p.click("compare")
    p.wait("document.querySelectorAll('[data-testid=curves] polyline').length >= 8", 30, "overlaid curves")
    p.wait("!!document.querySelector('[data-testid=eval-table] tbody tr')", 10, "eval table")
    checks["config_diff_rows"] = p.js("document.querySelectorAll('[data-testid=config-diff] tbody tr').length")
    if a.measure_fp:
        before = {j["id"] for j in api(U, "/api/jobs?kind=compare")}
        p.click("measure-fp")
        cid = None
        for _ in range(50):
            new = [j for j in api(U, "/api/jobs?kind=compare") if j["id"] not in before]
            if new:
                cid = new[0]["id"]
                break
            time.sleep(0.2)
        assert cid, "compare job not created"
        time.sleep(3)
        shot("experiments_measuring_fp")
        j = wait_job(U, cid, 900)
        checks["compare_job"] = {"id": cid, "status": j["status"]}
    p.wait("document.querySelectorAll('[data-testid=fp-table] tbody tr').length > 0", 60, "FP table")
    checks["fp_first_row"] = p.js("document.querySelector('[data-testid=fp-table] tbody tr').textContent")
    shot("experiments_compare")
    # ---- 3. model versions
    p.goto(U + "/models", "page-models")
    mid = next(m["id"] for m in api(U, "/api/models") if m["name"] == a.model)
    orig = api(U, f"/api/models/{mid}")
    p.click(f"model-{a.model}")
    p.wait(f"(document.querySelector('[data-testid=detail-id]')||{{}}).textContent === '{mid}'", 15, "model detail")
    p.wait("document.querySelectorAll('[data-testid=lineage] button').length >= 1", 15, "lineage chain")
    checks["lineage"] = p.js("document.querySelector('[data-testid=lineage]').textContent.slice(0, 200)")
    note = f"UI smoke note {int(time.time())}"
    p.set_value("tags", "smoke, candidate")
    p.js(f"""(() => {{ const e = document.querySelector('[data-testid=notes]'); Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set.call(e, {json.dumps(note)}); e.dispatchEvent(new Event('input', {{bubbles: true}})); }})()""")
    p.click("save-info")
    p.wait("(document.querySelector('[data-testid=model-msg]')||{}).textContent === 'Saved notes and tags'", 10, "saved")
    m = api(U, f"/api/models/{mid}")
    checks["notes_saved"] = m["notes"] == note and m["tags"] == ["candidate", "smoke"]
    size = p.js(f"fetch('/api/models/{mid}/bundle').then(r => r.blob()).then(b => b.size)")
    checks["bundle_bytes"] = size
    active_before = next((x["name"] for x in api(U, "/api/models") if x["active"]), None)
    p.click("approve")
    p.wait(f"[...document.querySelectorAll('[data-testid=models] button')].some(b => b.textContent.includes({json.dumps(a.model)}) && b.textContent.includes('active'))", 15, "approved")
    checks["approved_active"] = next((x["name"] for x in api(U, "/api/models") if x["active"]), None)
    shot("models_lineage_approved")
    p.click("rollback")
    p.wait("!!document.querySelector('[data-testid=rollback-msg]')", 15, "rollback message")
    checks["rollback_msg"] = p.js("document.querySelector('[data-testid=rollback-msg]').textContent")
    checks["active_after_rollback"] = next((x["name"] for x in api(U, "/api/models") if x["active"]), None)
    checks["active_before"] = active_before
    p.wait("document.querySelector('[data-testid=history]').textContent.includes('Rolled back') || document.querySelector('[data-testid=history]').textContent.includes('Approved')", 10, "history")
    shot("models_rolled_back")
    post(U, f"/api/models/{mid}", {"notes": orig.get("notes") or "", "tags": orig.get("tags") or []}, "PATCH")  # leave no smoke notes
    return bool(checks["analyze_job"]["status"] == "done" and checks["notes_saved"] and size and size > 1000
                and checks["approved_active"] == a.model and checks["active_after_rollback"] == active_before
                and checks.get("compare_job", {"status": "done"})["status"] == "done")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--part", choices=["a", "b"], required=True)
    ap.add_argument("--runs", default="runs:yolo11s_lw_v1,runs:yolo11s_lw_v2_hn")
    ap.add_argument("--analyze-dataset", default="channel-logo-detection")
    ap.add_argument("--issues-dataset", default="logo_watermark_v1")
    ap.add_argument("--model", default="logo_watermark_yolo11s_v1")
    ap.add_argument("--measure-fp", action="store_true", help="also click 'Measure on GPU' (about a minute of GPU)")
    ap.add_argument("--video", help="part b: short clip for the diagnostics job")
    ap.add_argument("--sections", default="queue,diag,build", help="part b sections (comma list of queue,diag,build,preview,mask)")
    ap.add_argument("--output-dir", help="mask section: output folder for the processed video")
    ap.add_argument("--train-dataset", default="logo-dataset-3itmd", help="part b: dataset for the queued training job")
    ap.add_argument("--out", default="data/studio/ui_smoke_m2")
    ap.add_argument("--chrome", default=shutil.which("google-chrome") or shutil.which("chromium") or "chromium")
    ap.add_argument("--port", type=int, default=9334)
    a = ap.parse_args()
    a.runs = [r for r in a.runs.split(",") if r]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prof = tempfile.mkdtemp(prefix="studio-chrome-")
    chrome = subprocess.Popen([a.chrome, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
                               f"--user-data-dir={prof}", f"--remote-debugging-port={a.port}", "--window-size=1440,1000",
                               "--remote-allow-origins=*", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    checks: dict = {}
    try:
        for _ in range(100):
            try:
                pg = next(t for t in api(f"http://127.0.0.1:{a.port}", "/json/list") if t.get("type") == "page")
                break
            except Exception:
                time.sleep(0.2)
        else:
            raise RuntimeError("Chrome DevTools did not come up")
        p = Page(pg["webSocketDebuggerUrl"])
        p.send("Page.enable")
        p.send("Runtime.enable")
        p.send("Emulation.setDeviceMetricsOverride", {"width": 1440, "height": 1000, "deviceScaleFactor": 1, "mobile": False})
        U = a.url.rstrip("/")

        def shot(name):
            p.shot(out / f"m2_{a.part}_{name}.png")

        ok = part_a(p, U, a, shot, checks) if a.part == "a" else part_b(p, U, a, shot, checks)
        checks["ui_error_banners_on_last_page"] = p.js("[...document.querySelectorAll('[data-testid=error]')].map(e => e.textContent)")
        print(json.dumps({"ok": ok, **checks}, indent=1, default=str))
        return 0 if ok else 1
    finally:
        chrome.terminate()
        try:
            chrome.wait(10)
        except subprocess.TimeoutExpired:
            chrome.kill()
        shutil.rmtree(prof, ignore_errors=True)


def shot_el(p, path: Path, testid: str, width: int = 1440) -> None:
    """Screenshot of one element (full page laid out, then clipped to the element)."""
    import base64
    h = p.js("Math.min(Math.max(document.documentElement.scrollHeight, document.body.scrollHeight), 6000)") or 1000
    p.send("Emulation.setDeviceMetricsOverride", {"width": width, "height": int(h), "deviceScaleFactor": 1, "mobile": False})
    time.sleep(0.8)
    r = p.js(f"(() => {{ const b = document.querySelector('[data-testid={testid}]').getBoundingClientRect(); "
             f"return [b.left + window.scrollX, b.top + window.scrollY, b.width, b.height]; }})()")
    data = p.send("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": True,
                                             "clip": {"x": r[0], "y": r[1], "width": r[2], "height": r[3], "scale": 1}})["data"]
    path.write_bytes(base64.b64decode(data))
    p.send("Emulation.setDeviceMetricsOverride", {"width": width, "height": 1000, "deviceScaleFactor": 1, "mobile": False})
    print(f"screenshot {path}", flush=True)


def _new_job(U: str, kind: str, before: set, timeout: float = 10) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        new = [j for j in api(U, f"/api/jobs?kind={kind}") if j["id"] not in before]
        if new:
            return new[0]
        time.sleep(0.2)
    raise AssertionError(f"no new {kind} job")


def _wait_status(U: str, jid: int, statuses: tuple, timeout: float = 120) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        j = api(U, f"/api/jobs/{jid}")
        if j["status"] in statuses:
            return j
        time.sleep(0.5)
    raise TimeoutError(f"job {jid} never reached {statuses} (now {j['status']})")


def part_b(p, U, a, shot, checks) -> bool:
    """GPU queue with real jobs (tiny yolo11n training that holds the GPU, a video job that must wait, queued
    eval + training to reorder/cancel), diagnostics of the processed video, synthetic dataset preview + build."""
    secs = set(a.sections.split(","))
    if "queue" in secs:
        assert a.video, "--video is required for the queue section"
        v1 = _part_b_queue(p, U, a, shot, checks)
    else:
        v1 = None
    if "diag" in secs:
        _part_b_diag(p, U, a, shot, checks, v1)
    if "build" in secs or "preview" in secs:
        _part_b_build(p, U, a, shot, checks, preview_only="build" not in secs)
    if "mask" in secs:
        assert a.video, "--video is required for the mask section"
        _part_b_mask(p, U, a, shot, checks)
    q = checks.get("queue")
    ok_q = q is None or bool(q["train_order_after_move"].index(q["t2"]) < q["train_order_after_move"].index(q["e1"])
                             and q["e1_priority"] == 5 and q["v1_need"] == 2000
                             and q["gpu_order_video_first"][0] == q["v1"] and q["gpu_order_training_first"][0] != q["v1"]
                             and q["after_t1"]["e1_wait"] and q["after_t1"]["e1_wait"].get("reason") == "queue"
                             and q["t1_status"] == "cancelled" and q["v1_final"] == "done")
    dg = checks.get("diagnostics")
    ok_d = dg is None or (dg["report_http"] == 200 and dg["diag_file_http"] == 200 and "mask ON" in dg["state_in_mask"]
                          and dg["detections_at_scrub"] > 0)
    b = checks.get("build")
    ok_b = b is None or "status" not in b or (b["status"] == "done" and b["analytics"] == "done")
    mk = checks.get("mask")
    ok_m = mk is None or bool(mk["options"] == ["solid", "blur", "pixelate"] and mk["solid_controls"] == [True, True, False, False]
                              and mk["blur_controls"] == [False, False, True, False]
                              and mk["pixelate_controls"] == [False, False, False, True] and mk["preview_changes"] >= 3
                              and mk["job_status"] == "done" and mk["job_settings"].get("mask.type") == "pixelate"
                              and "pixelate" in mk["job_card"] and "pixelate" in mk["export_mask"]
                              and "pixelate" in mk["diag_mask"] and mk["report_mask"]["type"] == "pixelate"
                              and "mask.color" not in mk["job_settings"])
    return bool(ok_q and ok_d and ok_b and ok_m)


def _part_b_mask(p, U, a, shot, checks) -> None:
    """Mask type selector: only the controls of the chosen type are shown, the preview follows every change, and a
    pixelate job records its settings (job card, Export & History, diagnostics, report.json)."""
    p.goto(U + "/processing", "page-processing")
    p.wait("!!document.querySelector('[data-testid=mask-type]')", 20, "mask selector")
    vis = lambda: p.js("['mask-color','mask-opacity','blur-strength','pixel-size'].map(t => !!document.querySelector(`[data-testid=${t}]`))")
    img = "(document.querySelector('[data-testid=mask-preview]')||{}).src || ''"
    def wait_preview(prev):
        p.wait(f"(() => {{ const i = document.querySelector('[data-testid=mask-preview]'); return !!i && i.src !== {json.dumps(prev)} && i.complete && i.naturalWidth > 0; }})()", 30, "preview update")
        return p.js(img)
    mk = {"options": p.js("[...document.querySelector('[data-testid=mask-type]').options].map(o => o.value)")}
    src0 = wait_preview("")
    p.set_value("input-path", a.video)
    p.click("add-path")
    p.wait("document.querySelector('[data-testid=inputs]').textContent.includes('fps')", 30, "probe info")
    src1 = wait_preview(src0)
    changes = 1
    mk["solid_controls"] = vis()
    p.set_value("mask-color", "#ff0000"); p.set_value("mask-opacity", "0.6")
    src2 = wait_preview(src1); changes += 1
    shot("mask_solid_red_60")
    p.set_value("mask-type", "blur")
    p.wait("!!document.querySelector('[data-testid=blur-strength]')", 10, "blur control")
    mk["blur_controls"] = vis()
    p.set_value("blur-strength", "30")
    src3 = wait_preview(src2); changes += 1
    shot("mask_blur")
    p.set_value("mask-type", "pixelate")
    p.wait("!!document.querySelector('[data-testid=pixel-size]')", 10, "pixel control")
    mk["pixelate_controls"] = vis()
    p.set_value("pixel-size", "20"); p.set_value("mask-padding", "6")
    wait_preview(src3); changes += 1
    mk["preview_changes"] = changes
    mk["preview_note"] = p.js("document.querySelector('[data-testid=mask-preview-note]').textContent")
    p.wait("document.querySelector('[data-testid=model-select]').value !== ''", 10, "model selected")
    if a.output_dir:
        p.set_value("output-dir", a.output_dir)
    shot("mask_pixelate_form")
    before = {j["id"] for j in api(U, "/api/jobs?kind=video")}
    p.click("start-processing")
    j = _new_job(U, "video", before, 20)
    j = wait_job(U, j["id"], 900)
    mk["job_status"], mk["job_settings"] = j["status"], j["params"]["settings"]
    p.wait("[...document.querySelectorAll('[data-testid=job-mask]')].some(e => e.textContent.includes('pixelate'))", 20, "job card mask")
    mk["job_card"] = p.js("document.querySelector('[data-testid=job-mask]').textContent")
    shot("mask_job_done")
    ex = next(e for e in api(U, "/api/exports") if e["job_id"] == j["id"])
    p.goto(U + f"/exports?id={ex['id']}", "page-exports")
    p.wait("!!document.querySelector('[data-testid=export-mask]')", 20, "export mask")
    p.wait("!!document.querySelector('[data-testid=diag-mask]')", 30, "diag mask")
    mk["export_mask"] = p.js("document.querySelector('[data-testid=export-mask]').textContent")
    mk["diag_mask"] = p.js("document.querySelector('[data-testid=diag-mask]').textContent")
    mk["report_mask"] = (api(U, f"/api/exports/{ex['id']}")["report_data"]["config"] or {}).get("mask")
    mk["validation_ok"] = api(U, f"/api/exports/{ex['id']}")["report_data"]["validation"]["ok"]
    p.wait("(() => { const i = document.querySelector('[data-testid=preview-after]'); return i && i.complete && i.naturalWidth > 0; })()", 30, "after preview")
    shot("mask_export_detail")
    checks["mask"] = mk


def _part_b_queue(p, U, a, shot, checks) -> int:
    models = api(U, "/api/models")
    base = next(m for m in models if m["kind"] != "trained" and "yolo11n" in m["name"])
    active = next(m for m in models if m.get("active"))
    dsid = next(d["id"] for d in api(U, "/api/datasets") if d["name"] == a.train_dataset)
    post(U, "/api/scheduler", {"policy": "video_first"}, "PUT")
    hp = {"epochs": 1, "imgsz": 320, "batch": 16, "workers": 2}
    stamp = time.strftime("%H%M%S")
    # ---- 1. GPU queue: T1 trains (holds the GPU); V1 video waits; E1 eval + T2 train queue behind T1
    t1 = post(U, "/api/train", {"name": f"m2smoke_q1_{stamp}", "dataset_ids": [dsid], "base_model_id": base["id"],
                                "hyperparameters": hp})["id"]
    _wait_status(U, t1, ("running",), 180)
    v1 = post(U, "/api/process", {"inputs": [a.video], "model_id": active["id"],
                                  "output_dir": str(Path(a.out).resolve() / "videos"), "settings": {"overwrite": True}})["id"]
    e1 = post(U, f"/api/models/{active['id']}/evaluate", {"dataset_ids": [dsid]})["id"]
    t2 = post(U, "/api/train", {"name": f"m2smoke_q2_{stamp}", "dataset_ids": [dsid], "base_model_id": base["id"],
                                "hyperparameters": hp})["id"]
    _wait_status(U, v1, ("waiting_gpu",), 60)
    p.goto(U + "/queue", "page-queue")
    p.wait(f"!!document.querySelector('[data-testid=qrow-{t2}]') && !!document.querySelector('[data-testid=qrow-{v1}]')", 20, "queue rows")
    order0 = [r["id"] for r in api(U, "/api/queue")["jobs"] if r["queue"] == "train"]
    p.click(f"up-{t2}")                       # T2 above E1
    p.wait(f"(() => {{ const r = [...document.querySelectorAll('[data-testid=queue-table] tbody tr')].map(x => x.dataset.testid); return r.indexOf('qrow-{t2}') < r.indexOf('qrow-{e1}'); }})()", 15, "reordered")
    order1 = [r["id"] for r in api(U, "/api/queue")["jobs"] if r["queue"] == "train"]
    p.set_value(f"prio-{e1}", "5")
    p.click(f"setprio-{e1}")
    p.wait(f"(() => {{ const r = [...document.querySelectorAll('[data-testid=queue-table] tbody tr')].map(x => x.dataset.testid); return r.indexOf('qrow-{e1}') < r.indexOf('qrow-{t2}'); }})()", 15, "priority reorder")
    p.set_value(f"vram-{v1}", "2000")
    p.click(f"setvram-{v1}")
    p.wait(f"document.querySelector('[data-testid=adm-{v1}]').textContent.includes('GPU busy')", 15, "admission text")
    p.click("policy-training_first")
    p.wait("document.querySelector('[data-testid=policy-training_first]').checked", 10, "policy switched")
    pol_order_tf = api(U, "/api/queue")["gpu_order"]
    p.click("policy-video_first")
    p.wait("document.querySelector('[data-testid=policy-video_first]').checked", 10, "policy back")
    pol_order_vf = api(U, "/api/queue")["gpu_order"]
    checks["queue"] = {"t1": t1, "v1": v1, "e1": e1, "t2": t2, "train_order_before": order0,
                       "train_order_after_move": order1, "e1_priority": api(U, f"/api/jobs/{e1}")["priority"],
                       "v1_need": api(U, f"/api/jobs/{v1}")["vram_need_mb"], "gpu_order_training_first": pol_order_tf,
                       "gpu_order_video_first": pol_order_vf,
                       "v1_wait": api(U, f"/api/jobs/{v1}")["progress"].get("gpu_wait")}
    shot("queue_priorities_policy")
    p.click(f"cancel-{t2}")
    _wait_status(U, t2, ("cancelled",), 15)
    time.sleep(8)                             # let T1 train a little, then cancel it: V1 must get the GPU next
    p.click(f"cancel-{t1}")
    j = _wait_status(U, t1, ("cancelled", "done", "error"), 120)
    checks["queue"]["t1_status"] = j["status"]
    jv = _wait_status(U, v1, ("running", "done"), 60)
    je = api(U, f"/api/jobs/{e1}")
    checks["queue"]["after_t1"] = {"v1": jv["status"], "e1": je["status"], "e1_wait": (je.get("progress") or {}).get("gpu_wait")}
    p.goto(U + "/queue", "page-queue")
    time.sleep(2)
    shot("queue_video_admitted_first")
    jv = wait_job(U, v1, 900)
    checks["queue"]["v1_final"] = jv["status"]
    post(U, f"/api/jobs/{e1}/cancel")         # evaluation is not needed for the smoke: free the GPU
    wait_job(U, e1, 120)
    p.goto(U + "/queue", "page-queue")
    p.wait(f"!!document.querySelector('[data-testid=hist-{v1}]') && !!document.querySelector('[data-testid=hist-{t1}]')", 20, "history rows")
    checks["queue"]["history"] = {h["id"]: {k: (h["gpu"] or {}).get(k) for k in ("wait_s", "run_s", "peak_vram_mb", "avg_util", "need_mb")}
                                  for h in api(U, "/api/queue")["history"] if h["id"] in (t1, v1, e1)}
    shot("queue_history")
    return v1


def _part_b_diag(p, U, a, shot, checks, v1) -> None:
    exs = api(U, "/api/exports")
    ex = next(e for e in exs if e["job_id"] == v1) if v1 else next(
        e for e in exs if e["status"] == "masked" and api(U, f"/api/exports/{e['id']}/diagnostics")["has_timeline"])
    p.goto(U + f"/exports?id={ex['id']}", "page-exports")
    p.wait("!!document.querySelector('[data-testid=diag-timeline] rect')", 30, "timeline")
    p.wait("!!document.querySelector('[data-testid=diag-state]')", 30, "frame state")
    p.wait("(() => { const i = document.querySelector('[data-testid=diag-frame]'); return i && i.complete && i.naturalWidth > 0; })()", 30, "overlay frame")
    p.js("document.querySelector('[data-testid=diagnostics]').scrollIntoView()")
    d = api(U, f"/api/exports/{ex['id']}/diagnostics")
    checks["diagnostics"] = {"export": ex["id"], "status": d["status"], "why": d["explain"]["why"][:240],
                             "sites": len(d["explain"]["sites"]), "timings": d["timings"],
                             "state": p.js("document.querySelector('[data-testid=diag-state]').textContent"),
                             "report_http": p.js(f"fetch('/api/exports/{ex['id']}/report.json').then(r => r.status)"),
                             "diag_file_http": p.js(f"fetch('/api/exports/{ex['id']}/diagnostics.json').then(r => r.status)")}
    shot("diagnostics_timeline_sites")
    # scrub to a masked frame where the detector fired: overlay + state must follow the scrubber
    fps = d["source"]["fps_float"]
    tl, bf = d["timeline"], d["bin_frames"]
    hits = [b for b, (c, m) in enumerate(zip(tl["max_conf"], tl["mask_fraction"])) if c >= 0.5 and m > 0]
    b = hits[len(hits) // 2] if hits else 0
    st = api(U, f"/api/exports/{ex['id']}/frame-state?t={b * bf / fps:.3f}")
    t_in = round((st["det_frame"] if st["det_frame"] is not None else b * bf) / fps, 3)
    p.set_value("diag-scrub", str(t_in))
    p.wait(f"document.querySelector('[data-testid=diag-state]').textContent.startsWith('frame {round(t_in * fps)}:')", 20, "state follows scrub")
    p.wait("document.querySelector('[data-testid=diag-state]').textContent.includes('mask ON')", 20, "mask on at scrub")
    time.sleep(1.5)
    p.wait("(() => { const i = document.querySelector('[data-testid=diag-frame]'); return i && i.complete && i.naturalWidth > 0; })()", 30, "overlay frame 2")
    checks["diagnostics"]["state_in_mask"] = p.js("document.querySelector('[data-testid=diag-state]').textContent")
    checks["diagnostics"]["detections_at_scrub"] = len(api(U, f"/api/exports/{ex['id']}/frame-state?t={t_in}")["detections"])
    shot_el(p, Path(a.out) / "m2_b_diagnostics_scrubber_overlay.png", "diagnostics")


def _part_b_build(p, U, a, shot, checks, preview_only: bool = False) -> None:
    stamp = time.strftime("%H%M%S")
    # ---- 3. synthetic dataset generation
    p.goto(U + "/datasets", "page-datasets")
    p.click("open-build")
    p.wait("!!document.querySelector('[data-testid=page-build]') && !!document.querySelector('[data-testid=f-count-train]')", 20, "build page")
    for k, v in (("f-count-train", "60"), ("f-count-val", "20"), ("f-count-test", "20"), ("f-opacity-lo", "0.4"),
                 ("f-style-tint", "0.3"), ("f-seed", "7")):
        p.set_value(k, v)
    p.set_value("f-positive_fraction", "0.8")
    before = {j["id"] for j in api(U, "/api/jobs?kind=dataset_preview")}
    p.click("build-preview")
    pj = _new_job(U, "dataset_preview", before)
    p.wait("(() => { const i = document.querySelector('[data-testid=preview-sheet]'); return i && i.complete && i.naturalWidth > 0; })()", 180, "preview sheet")
    checks["build_preview"] = {"job": pj["id"], "stats": p.js("document.querySelector('[data-testid=preview-stats]').textContent")}
    p.js("document.querySelector('[data-testid=build-preview-card]').scrollIntoView()")
    shot("build_preview_sheet")
    if preview_only:
        return
    name = f"m2_smoke_synth_{stamp}"
    p.set_value("build-name", name)
    before = {j["id"] for j in api(U, "/api/jobs?kind=dataset_build")}
    p.click("build-start")
    bj = _new_job(U, "dataset_build", before)
    p.js("document.querySelector('[data-testid=build-card]').scrollIntoView()")
    p.wait("!!document.querySelector('[data-testid=build-progress]')", 30, "build progress")
    p.wait("!!document.querySelector('[data-testid=build-done]')", 600, "build done")
    j = api(U, f"/api/jobs/{bj['id']}")
    checks["build"] = {"job": bj["id"], "status": j["status"], "result": j.get("result"),
                       "text": p.js("document.querySelector('[data-testid=build-done]').textContent")}
    shot("build_done_registered")
    aj = wait_job(U, j["result"]["analyze_job"], 300)
    p.goto(U + f"/datasets?id={j['result']['dataset_id']}", "page-datasets")
    p.click("tab-analytics")
    p.wait("!!document.querySelector('[data-testid=heat-position] rect')", 30, "built dataset analytics")
    checks["build"]["analytics"] = aj["status"]
    shot("build_dataset_analytics")


if __name__ == "__main__":
    sys.exit(main())
