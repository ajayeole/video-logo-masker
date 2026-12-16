#!/usr/bin/env python3
"""Browser smoke test for Video Logo Masking Studio: drives the real UI in headless Chrome (DevTools protocol)
against a running stack (scripts/studio.sh start) and saves screenshots. It clicks the same buttons a user would:

  1. Dashboard / Datasets pages render with live data (dataset gallery, validation of a small dataset)
  2. Datasets -> Import -> Local folder -> Inspect -> Import (optional --import-dir)
  3. Video Processing: add --video, start masking (video worker takes the GPU)
  4. Training: start a short experiment right after; it must show "Waiting for GPU" while the video job runs,
     then start; after the first epoch is reported it is cancelled from the UI
  5. Export & History: open the new export, load before / after / detected-region previews, "Open output location"
  6. Optional: remove a throwaway Studio model from the registry (--remove-model)

Usage: python scripts/studio_ui_smoke.py --video /path/clip.mp4 --train-dataset NAME [--out shots/] [--url http://127.0.0.1:8765]
Needs google-chrome/chromium and the `websockets` package (installed with the studio extra).
"""
from __future__ import annotations

import argparse
import base64
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from websockets.sync.client import connect


class Page:
    def __init__(self, ws_url: str):
        self.ws = connect(ws_url, max_size=64 * 2**20, open_timeout=20)
        self.i = 0

    def send(self, method: str, params: dict | None = None, timeout: float = 60) -> dict:
        self.i += 1
        mid = self.i
        self.ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
        end = time.time() + timeout
        while time.time() < end:
            msg = json.loads(self.ws.recv(timeout=max(0.1, end - time.time())))
            if msg.get("id") == mid:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})
        raise TimeoutError(method)

    def js(self, expr: str):
        r = self.send("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": True})
        if r.get("exceptionDetails"):
            raise RuntimeError(f"JS error in {expr[:80]!r}: {r['exceptionDetails'].get('exception', {}).get('description')}")
        return r.get("result", {}).get("value")

    def wait(self, expr: str, timeout: float = 30, what: str = "") -> object:
        end = time.time() + timeout
        while time.time() < end:
            try:
                v = self.js(expr)
                if v:
                    return v
            except RuntimeError:
                pass
            time.sleep(0.3)
        raise TimeoutError(f"timed out waiting for {what or expr}")

    def goto(self, url: str, testid: str):
        self.send("Page.navigate", {"url": url})
        self.wait(f"!!document.querySelector('[data-testid=\"{testid}\"]')", 30, testid)

    def click(self, testid: str):
        self.wait(f"(() => {{ const e = document.querySelector('[data-testid=\"{testid}\"]'); if (!e || e.disabled) return false; e.click(); return true; }})()",
                  30, f"click {testid}")

    def click_text(self, selector: str, text: str):
        self.wait(f"(() => {{ const e = [...document.querySelectorAll({json.dumps(selector)})].find(x => x.textContent.includes({json.dumps(text)})); if (!e) return false; e.click(); return true; }})()",
                  30, f"click {selector} containing {text}")

    def set_value(self, testid: str, value: str):
        self.wait(f"""(() => {{ const e = document.querySelector('[data-testid="{testid}"]'); if (!e) return false;
            const proto = e.tagName === 'SELECT' ? HTMLSelectElement.prototype : HTMLInputElement.prototype;
            Object.getOwnPropertyDescriptor(proto, 'value').set.call(e, {json.dumps(value)});
            e.dispatchEvent(new Event(e.tagName === 'SELECT' ? 'change' : 'input', {{ bubbles: true }})); return true; }})()""", 20, f"set {testid}")

    def select_option_text(self, testid: str, text: str):
        val = self.wait(f"(() => {{ const e = document.querySelector('[data-testid=\"{testid}\"]'); const o = e && [...e.options].find(o => o.textContent.startsWith({json.dumps(text)})); return o ? o.value : false; }})()",
                        20, f"option {text}")
        self.set_value(testid, str(val))

    def shot(self, path: Path, width: int = 1440):
        h = self.js("Math.min(Math.max(document.documentElement.scrollHeight, document.body.scrollHeight), 4000)") or 1000
        self.send("Emulation.setDeviceMetricsOverride", {"width": width, "height": int(h), "deviceScaleFactor": 1, "mobile": False})
        time.sleep(0.6)
        data = self.send("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": True})["data"]
        path.write_bytes(base64.b64decode(data))
        self.send("Emulation.setDeviceMetricsOverride", {"width": width, "height": 1000, "deviceScaleFactor": 1, "mobile": False})
        print(f"screenshot {path}", flush=True)


def api(url: str, path: str):
    with urllib.request.urlopen(url + path, timeout=30) as r:
        return json.loads(r.read())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--video", required=True)
    ap.add_argument("--output-dir", help="output folder for the masked video (default: Studio default)")
    ap.add_argument("--train-dataset", required=True, help="dataset name used for the short (cancelled) training run")
    ap.add_argument("--validate-dataset", help="small dataset to validate from the UI")
    ap.add_argument("--import-dir", help="YOLO folder to import from the UI (optional)")
    ap.add_argument("--import-name", default="ui_import_smoke")
    ap.add_argument("--base-model", default="yolo11n")
    ap.add_argument("--remove-model", help="Studio-trained throwaway model to remove from the registry via the UI")
    ap.add_argument("--out", default="data/studio/ui_smoke")
    ap.add_argument("--chrome", default=shutil.which("google-chrome") or shutil.which("chromium") or "chromium")
    ap.add_argument("--port", type=int, default=9333)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prof = tempfile.mkdtemp(prefix="studio-chrome-")
    chrome = subprocess.Popen([a.chrome, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
                               f"--user-data-dir={prof}", f"--remote-debugging-port={a.port}", "--window-size=1440,1000",
                               "--remote-allow-origins=*", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    checks: dict[str, object] = {}
    try:
        for _ in range(100):
            try:
                tabs = api(f"http://127.0.0.1:{a.port}", "/json/list")
                pg = next(t for t in tabs if t.get("type") == "page")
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
        n = [0]

        def shot(name):
            n[0] += 1
            p.shot(out / f"{n[0]:02d}_{name}.png")

        # 1. dashboard + datasets
        p.goto(U + "/", "page-dashboard")
        p.wait("document.querySelector('[data-testid=card-gpu]').textContent.includes('VRAM')", 20, "live GPU stats")
        p.wait("document.querySelector('[data-testid=worker-video]').textContent.includes('idle') || document.querySelector('[data-testid=worker-video]').textContent.includes('job')", 20, "workers alive")
        checks["dashboard_live"] = True
        shot("dashboard")
        p.goto(U + "/datasets", "page-datasets")
        p.wait("document.querySelectorAll('[data-testid=dataset-table] tbody tr').length > 0", 20, "dataset rows")
        vds = a.validate_dataset or a.train_dataset
        p.click_text("[data-testid=dataset-table] tbody tr", vds)
        p.click("tab-preview")
        p.wait("[...document.querySelectorAll('[data-testid=gallery] img')].filter(i => i.complete && i.naturalWidth > 0).length >= 4", 30, "gallery images")
        p.click("tab-quality")
        p.click("validate")
        p.wait("!!document.querySelector('[data-testid=validation]')", 300, "validation result")
        checks["dataset_validated"] = p.js("document.querySelector('[data-testid=validation]').textContent.slice(0, 80)")
        shot("datasets_preview_validation")
        if a.import_dir:
            p.click("open-import")
            p.set_value("import-path", a.import_dir)
            p.click("inspect")
            p.wait("!!document.querySelector('[data-testid=inspect-result]')", 30, "inspect result")
            p.set_value("import-name", a.import_name)
            shot("datasets_import_dialog")
            p.click("import-submit")
            p.wait(f"[...document.querySelectorAll('[data-testid=dataset-table] tbody tr')].some(r => r.textContent.includes({json.dumps(a.import_name)}) && r.textContent.includes('Ready'))", 600, "imported dataset ready")
            checks["dataset_imported"] = a.import_name
        # 3. video job
        p.goto(U + "/processing", "page-processing")
        p.set_value("input-path", a.video)
        p.click("add-path")
        p.wait("document.querySelector('[data-testid=inputs]').textContent.includes('fps')", 30, "probe info")
        if a.output_dir:
            p.wait("document.querySelector('[data-testid=output-dir]').value.length > 0", 10, "output dir default")
            p.set_value("output-dir", a.output_dir)
        p.wait("document.querySelector('[data-testid=model-select]').value !== ''", 10, "model selected")
        shot("processing_form")
        before = {j["id"] for j in api(U, "/api/jobs?kind=video")}
        p.click("start-processing")
        vid = None
        for _ in range(50):
            new = [j for j in api(U, "/api/jobs?kind=video") if j["id"] not in before]
            if new:
                vid = new[0]["id"]
                break
            time.sleep(0.2)
        assert vid, "video job was not created"
        end = time.time() + 60
        while api(U, f"/api/jobs/{vid}")["status"] not in ("running", "done", "error") and time.time() < end:
            time.sleep(0.3)
        checks["video_job"] = vid
        # 4. training job queued behind it
        p.goto(U + "/training", "page-training")
        p.set_value("exp-name", f"ui_smoke_{int(time.time())}")
        p.select_option_text("base-model", a.base_model)
        p.click(f"ds-{a.train_dataset}")
        for k, v in {"epochs": "5", "batch": "8", "imgsz": "320"}.items():
            p.set_value(f"hp-{k}", v)
        before_t = {j["id"] for j in api(U, "/api/jobs?kind=train")}
        p.click("start-training")
        tid = None
        for _ in range(50):
            new = [j for j in api(U, "/api/jobs?kind=train") if j["id"] not in before_t]
            if new:
                tid = new[0]["id"]
                break
            time.sleep(0.2)
        assert tid, "training job was not created"
        checks["train_job"] = tid
        seen_wait = False
        end = time.time() + 120
        while time.time() < end:
            st = api(U, f"/api/jobs/{tid}")["status"]
            if st == "waiting_gpu":
                seen_wait = True
                break
            if st in ("running", "done", "error"):
                break
            time.sleep(0.3)
        checks["train_waited_for_gpu"] = seen_wait
        if seen_wait:
            p.wait("!!document.querySelector('[data-testid=gpu-wait]')", 15, "waiting-for-GPU banner")
            shot("training_waiting_for_gpu")
            p.goto(U + "/", "page-dashboard")
            p.wait("document.querySelectorAll('[data-testid=card-active] [data-status]').length >= 2", 15, "two active jobs")
            shot("dashboard_two_jobs")
            p.goto(U + "/processing", "page-processing")
            shot("processing_running")
        vfinal = None
        end = time.time() + 900
        while time.time() < end:
            vj = api(U, f"/api/jobs/{vid}")
            if vj["status"] not in ("queued", "starting", "waiting_gpu", "running"):
                vfinal = vj
                break
            time.sleep(1)
        checks["video_status"] = vfinal and vfinal["status"]
        checks["video_counts"] = vfinal and (vfinal.get("result") or {}).get("counts")
        # training starts after the video job releases the GPU; cancel it after the first reported epoch
        end = time.time() + 600
        while time.time() < end:
            tj = api(U, f"/api/jobs/{tid}")
            if tj["status"] == "running" and (tj["progress"] or {}).get("epoch", 0) >= 1:
                break
            if tj["status"] not in ("queued", "starting", "waiting_gpu", "running"):
                break
            time.sleep(1)
        checks["train_epoch_before_cancel"] = (tj["progress"] or {}).get("epoch")
        p.goto(U + "/training", "page-training")
        p.click_text("[data-testid=train-jobs] button", f"#{tid} ")
        time.sleep(4)
        shot("training_running_metrics")
        if tj["status"] == "running":
            p.click("cancel-job")
            end = time.time() + 120
            while api(U, f"/api/jobs/{tid}")["status"] == "running" and time.time() < end:
                time.sleep(1)
        checks["train_final_status"] = api(U, f"/api/jobs/{tid}")["status"]
        time.sleep(2)
        shot("training_cancelled")
        # 5. exports
        ex_id = None
        for r in (vfinal or {}).get("result", {}).get("results", []):
            ex_id = r.get("export_id")
        if ex_id:
            p.goto(U + f"/exports?id={ex_id}", "page-exports")
            p.wait("[...document.querySelectorAll('[data-testid=previews] img')].filter(i => i.complete && i.naturalWidth > 0).length === 3", 60, "3 previews")
            p.click("open-folder")
            p.wait("!!document.querySelector('[data-testid=open-result]')", 15, "open-location result")
            checks["open_location"] = p.js("document.querySelector('[data-testid=open-result]').textContent")
            shot("export_detail_previews")
        # 6. registry clean-up through the UI
        if a.remove_model:
            p.goto(U + "/models", "page-models")
            p.js("window.confirm = () => true")
            p.click(f"model-{a.remove_model}")
            p.click("delete-model")
            p.wait(f"!document.querySelector('[data-testid=\"model-{a.remove_model}\"]')", 20, "model removed")
            checks["model_removed"] = a.remove_model
        p.goto(U + "/models", "page-models")
        p.wait("!!document.querySelector('[data-testid=model-detail]')", 10, "models")
        shot("models_registry")
        errs = p.js("[...document.querySelectorAll('[data-testid=error]')].map(e => e.textContent)")
        checks["ui_error_banners_on_last_page"] = errs
        ok = (checks.get("video_status") == "done" and checks.get("train_waited_for_gpu") and
              checks.get("train_final_status") in ("cancelled", "done"))
        print(json.dumps({"ok": bool(ok), **checks}, indent=1, default=str))
        return 0 if ok else 1
    finally:
        chrome.terminate()
        try:
            chrome.wait(10)
        except subprocess.TimeoutExpired:
            chrome.kill()
        shutil.rmtree(prof, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
