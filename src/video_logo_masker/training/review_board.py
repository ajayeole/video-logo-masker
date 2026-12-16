"""Offline visual review sheet and explicit decision import."""

import base64
import html
import json
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from video_logo_masker.core.exceptions import ConfigurationError, VideoError
from video_logo_masker.core.models import BoundingBox
from video_logo_masker.training.review_library import ReviewLibrary, _hash
from video_logo_masker.video.decoder import sample_frames
from video_logo_masker.video.metadata import probe_video


def _preview(path: Path, box: BoundingBox, at: Fraction) -> tuple[str, str]:
    import cv2
    import numpy as np

    metadata = probe_video(path)
    frame = next(sample_frames(metadata, iter((at,))), None)
    if frame is None:
        raise VideoError(f"No preview frame at {at}s in {path}")
    pixels = np.frombuffer(frame.pixels, np.uint8).reshape(frame.height, frame.width, 3)
    image = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
    scale = min(1.0, 800 / max(frame.width, frame.height))
    small = cv2.resize(image, (round(frame.width * scale), round(frame.height * scale)))
    cv2.rectangle(small, (round(box.x1 * scale), round(box.y1 * scale)),
                  (round((box.x2 - 1) * scale), round((box.y2 - 1) * scale)), (40, 220, 40), 2)
    padding = max(box.x2 - box.x1, box.y2 - box.y1) // 2
    crop = image[max(0, box.y1 - padding):min(frame.height, box.y2 + padding),
                 max(0, box.x1 - padding):min(frame.width, box.x2 + padding)]
    if crop.size == 0:
        raise ConfigurationError("Review preview box has no visible pixels")
    zoom = min(2.0, 420 / max(crop.shape[:2]))
    crop = cv2.resize(crop, (max(1, round(crop.shape[1] * zoom)),
                             max(1, round(crop.shape[0] * zoom))))
    return tuple(
        base64.b64encode(cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 82])[1]).decode()
        for canvas in (small, crop)
    )


def write_review_board(library: ReviewLibrary, source_id: str, output: Path) -> dict[str, object]:
    """Write a standalone, source-frame contact sheet with local JSON decision export."""
    if output.exists():
        raise ConfigurationError(f"Review board already exists: {output}")
    records = library.list_candidates(source_id)["candidates"]
    if not records:
        raise ConfigurationError(f"No review candidates for {source_id}")
    stored = library.db.execute("SELECT path,sha256 FROM sources WHERE id=?", (source_id,)).fetchone()
    if stored is None or not Path(stored["path"]).is_file() or _hash(Path(stored["path"])) != stored["sha256"]:
        raise VideoError("Reviewed source video is missing or changed")
    panels = []
    for record in records:
        evidence = record["evidence"]
        at = Fraction(evidence.get("seed_time_seconds", "0"))
        box = BoundingBox(**record["box"])
        full, crop = _preview(Path(record["source_path"]), box, at)
        candidate_id = html.escape(record["id"], quote=True)
        safe_status = html.escape(record["status"], quote=True)
        safe_identity = html.escape(record["identity"] or "", quote=True)
        coords = ",".join(str(record["box"][key]) for key in ("x1", "y1", "x2", "y2"))
        intervals = "\n".join(f"{a} {b}" for a, b in record["visible"])
        evidence_text = html.escape(
            f"{evidence.get('supporting_frames', '?')}/{evidence.get('frames_sampled', '?')} samples; "
            f"{', '.join(evidence.get('strategies', [evidence.get('strategy', 'manual')]))}"
        )
        panels.append(f"""<section class="candidate" data-id="{candidate_id}">
<h2>{candidate_id}</h2><p>{evidence_text}</p>
<div class="images"><img alt="Full source frame with candidate box" src="data:image/jpeg;base64,{full}">
<img alt="Source crop near candidate" src="data:image/jpeg;base64,{crop}"></div>
<label>Decision <select class="status" data-stored="{safe_status}"><option value="needs_review">Needs review</option>
<option value="approved">Approve overlay</option><option value="negative">Physical logo or dateline</option>
<option value="rejected">False positive</option></select></label>
<label>Identity <input class="identity" value="{safe_identity}"></label>
<label>Box x1,y1,x2,y2 <input class="box" value="{coords}"></label>
<label>Visible intervals, one start/end pair per line <textarea class="visible">{html.escape(intervals)}</textarea></label>
<p>Stored status: {safe_status}. All coordinates are original-frame pixels.</p></section>""")
    safe_source = html.escape(source_id, quote=True)
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><title>Overlay review</title>
<style>body{font:16px system-ui;margin:2rem auto;max-width:1100px;background:#f5f5f5;color:#222}
.candidate{background:white;padding:1rem;margin:1rem 0;border:1px solid #bbb;border-radius:8px}
.images{display:flex;gap:1rem;align-items:flex-start;flex-wrap:wrap}.images img{max-width:100%;max-height:450px}
label{display:block;margin:.6rem 0}input,textarea,select{font:inherit;padding:.3rem;min-width:16rem}
textarea{display:block;width:95%;height:3rem}button{font:inherit;padding:.7rem}small{display:block}</style>
<h1>Source overlay review</h1><p>Source: <code>""" + safe_source + """</code>. Inspect each source frame and crop.
Decisions are saved only when you download the JSON and import it with <code>review-apply</code>.</p>
<label>Reviewer <input id="reviewer" required></label>
<button id="reject-pending" type="button">Reject all pending candidates</button>
<p>This changes the form only. Review each panel before downloading decisions.</p>
""" + "\n".join(panels) + """
<h2>Missed overlay</h2><label>Original-frame box x1,y1,x2,y2 <input id="manual-box"></label>
<label>Why was it missed? <input id="manual-reason"></label>
<button id="download">Download decisions JSON</button>
<script>
for(const select of document.querySelectorAll('select.status')) select.value=select.dataset.stored;
document.getElementById('reject-pending').onclick=()=>{
 for(const select of document.querySelectorAll('select.status'))
  if(select.value==='needs_review')select.value='rejected';
};
document.getElementById('download').onclick=()=>{
 const reviewer=document.getElementById('reviewer').value.trim();
 if(!reviewer){alert('Enter reviewer name');return}
 const actions=[];
 for(const panel of document.querySelectorAll('.candidate')){
  const decision=panel.querySelector('.status').value;
  if(decision==='needs_review')continue;
  const box=panel.querySelector('.box').value.split(',').map(x=>Number(x.trim()));
  if(box.length!==4||box.some(x=>!Number.isInteger(x))){alert('Invalid box for '+panel.dataset.id);return}
  const visible=panel.querySelector('.visible').value.trim().split('\\n').filter(Boolean).map(line=>line.trim().split(/\\s+/));
  const identity=panel.querySelector('.identity').value.trim();
  if(decision==='approved'&&(!identity||!visible.length)){alert('Approved overlay needs identity and visible intervals');return}
  actions.push({type:'decision',candidate:panel.dataset.id,decision,reviewer,
   identity:decision==='approved'?identity:'',box,visible});
 }
 const manualBox=document.getElementById('manual-box').value.trim();
 if(manualBox){actions.push({type:'manual',source:""" + json.dumps(source_id) + """,
  box:manualBox.split(',').map(x=>Number(x.trim())),reviewer,
  reason:document.getElementById('manual-reason').value.trim()});}
 if(!actions.length){alert('Choose at least one decision or missed overlay');return}
 const blob=new Blob([JSON.stringify({format_version:1,actions},null,2)],{type:'application/json'});
 const link=document.createElement('a');link.href=URL.createObjectURL(blob);link.download='overlay-decisions.json';link.click();
 setTimeout(()=>URL.revokeObjectURL(link.href),1000);
};
</script></html>"""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding="utf-8")
    return {"board": str(output), "source_video": source_id, "candidates": len(records)}


def _apply(library: ReviewLibrary, actions: list[dict]) -> list[dict[str, object]]:
    results = []
    for action in actions:
        values = action["box"]
        if not isinstance(values, list) or len(values) != 4 or any(type(x) is not int for x in values):
            raise ConfigurationError("Review action needs four integer box coordinates")
        try:
            box = BoundingBox(*values)
        except ValueError as exc:
            raise ConfigurationError(str(exc)) from exc
        if action["type"] == "manual":
            results.append(library.add_manual(action["source"], box, action["reviewer"], action["reason"]))
        elif action["type"] == "decision":
            try:
                visible = tuple((Fraction(a), Fraction(b)) for a, b in action["visible"])
            except (ValueError, TypeError, ZeroDivisionError) as exc:
                raise ConfigurationError(f"Invalid visible interval: {exc}") from exc
            results.append(library.decide(action["candidate"], action["decision"], action["reviewer"],
                                          identity=action["identity"] or None, box=box, visible=visible))
        else:
            raise ConfigurationError(f"Unknown review action: {action.get('type')}")
    return results


def apply_review_file(library: ReviewLibrary, path: Path) -> dict[str, object]:
    """Preflight a downloaded decision file on a database copy before applying it."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        if document["format_version"] != 1 or not isinstance(document["actions"], list):
            raise ValueError("expected format_version 1 and an action list")
        actions = document["actions"]
        if not actions:
            raise ValueError("no review actions")
    except (OSError, UnicodeError, ValueError, KeyError, TypeError) as exc:
        raise ConfigurationError(f"Invalid review decision file {path}: {exc}") from exc
    with TemporaryDirectory(prefix="review-preflight-") as directory:
        with ReviewLibrary(Path(directory) / "reviews.sqlite") as dry_run:
            library.db.backup(dry_run.db)
            try:
                _apply(dry_run, actions)
            except (KeyError, TypeError, IndexError) as exc:
                raise ConfigurationError(f"Malformed review action: {exc}") from exc
    applied = _apply(library, actions)
    return {"applied": len(applied), "results": applied}
