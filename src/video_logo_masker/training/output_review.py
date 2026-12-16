"""Render held-out draft videos, measure decoded masks, and prepare human review."""

from __future__ import annotations

import html
import json
import shutil
import uuid
from fractions import Fraction
from pathlib import Path

from video_logo_masker.config.settings import DetectionSettings
from video_logo_masker.core.exceptions import ConfigurationError, VideoError
from video_logo_masker.core.models import BoundingBox
from video_logo_masker.detection.yolo import YoloLogoDetector
from video_logo_masker.pipeline.export_video import (
    ExportItem, _mask_video, _profile, _verified_targets,
)
from video_logo_masker.training.artifacts import sha256_file, write_json
from video_logo_masker.training.candidate_quality import evaluate_heldout_inference
from video_logo_masker.training.mask_quality import evaluate_masks
from video_logo_masker.training.review_library import ReviewLibrary
from video_logo_masker.video.decoder import PyAVVideoReader
from video_logo_masker.video.metadata import probe_video
from video_logo_masker.video.validation import validate_output


def _truth(library: ReviewLibrary, source_id: str, output: Path) -> tuple[Path, set[int]]:
    source = library.db.execute("SELECT path,sha256 FROM sources WHERE id=?", (source_id,)).fetchone()
    if source is None:
        raise ConfigurationError(f"Unknown held-out source: {source_id}")
    path = Path(source["path"])
    if sha256_file(path) != source["sha256"]:
        raise ConfigurationError(f"Held-out source changed: {source_id}")
    rows = library.db.execute(
        "SELECT id,identity,box_json,visible_json,status FROM candidates WHERE source_id=? ORDER BY id",
        (source_id,),
    ).fetchall()
    if any(row["status"] == "needs_review" for row in rows):
        raise ConfigurationError(f"Held-out source is not fully reviewed: {source_id}")
    approved = [(row["id"], row["identity"], BoundingBox(**json.loads(row["box_json"])),
                 tuple((Fraction(a), Fraction(b)) for a, b in json.loads(row["visible_json"])))
                for row in rows if row["status"] == "approved"]
    # Nested wordmarks with the same identity are one overlay instance.
    approved = [item for item in approved if not any(
        other[0] != item[0] and other[1] == item[1]
        and other[2].x1 <= item[2].x1 and other[2].y1 <= item[2].y1
        and other[2].x2 >= item[2].x2 and other[2].y2 >= item[2].y2
        and (other[2] != item[2] or other[0] < item[0])
        for other in approved
    )]
    reader = PyAVVideoReader()
    reader.open(path)
    frames = []
    absent: set[int] = set()
    try:
        origin = reader.get_metadata().start_time or Fraction()
        while (frame := reader.read_next()) is not None:
            relative = frame.timestamp.seconds - origin
            logos = [{"name": candidate_id, "bbox": {
                "x1": box.x1, "y1": box.y1, "x2": box.x2, "y2": box.y2,
            }} for candidate_id, _, box, intervals in approved
                     if any(start <= relative < end for start, end in intervals)]
            if not logos:
                absent.add(frame.index)
            frames.append({"frame_index": frame.index,
                           "timestamp": {"pts": frame.timestamp.pts,
                                         "time_base": str(frame.timestamp.time_base)},
                           "logos": logos})
    finally:
        reader.close()
    if not frames:
        raise VideoError(f"No decoded frames in {path}")
    payload = {"frames": frames}
    if output.exists():
        if json.loads(output.read_text(encoding="utf-8")) != payload:
            raise ConfigurationError("Held-out annotations changed within one training run")
    else:
        write_json(output, payload)
    return path, absent


def _sample_board(path: Path, rows: list[dict]) -> None:
    panels = []
    for row in rows:
        source = html.escape(row["source_video"])
        video = html.escape(Path(row["video"]).relative_to(path.parent).as_posix(), quote=True)
        coverage = html.escape(str(row["per_frame_coverage"]))
        panels.append(
            f'<section data-source="{source}"><h2>{source}</h2>'
            f'<video controls preload="metadata" width="800" src="{video}"></video>'
            f'<p>Decoded frames meeting 98% mask coverage: {coverage}</p>'
            '<label>Decision <select><option value="needs_review">Needs review</option>'
            '<option value="approved">Approve output</option>'
            '<option value="rejected">Reject output</option></select></label></section>'
        )
    payload = json.dumps([{key: row[key] for key in ("source_video", "video", "sha256")}
                          for row in rows]).replace("<", "\\u003c")
    page = (
        '<!doctype html><meta charset="utf-8"><title>Held-out output review</title>'
        '<style>body{font:16px system-ui;max-width:900px;margin:2rem auto}'
        'section{border:1px solid #aaa;padding:1rem;margin:1rem 0}video{max-width:100%}'
        'input,select,button{font:inherit;padding:.4rem}</style>'
        '<h1>Review held-out masked outputs</h1>'
        '<p>Watch each draft and check the mark, absent intervals and physical scene graphics.'
        ' Approving these samples is required before release promotion.</p>'
        '<label>Reviewer <input id="reviewer"></label>' + "".join(panels) +
        '<button id="download">Download output review</button><script>'
        'const rows=' + payload + ';'
        'document.getElementById("download").onclick=()=>{'
        'const reviewer=document.getElementById("reviewer").value.trim();'
        'const decisions=[...document.querySelectorAll("section")].map((s,i)=>'
        '({...rows[i],decision:s.querySelector("select").value}));'
        'if(!reviewer||decisions.some(d=>d.decision==="needs_review"))'
        '{alert("Name the reviewer and decide every output");return;}'
        'const status=decisions.every(d=>d.decision==="approved")?"approved":"rejected";'
        'const blob=new Blob([JSON.stringify({status,reviewer,sources:decisions},null,2)],'
        '{type:"application/json"});const a=document.createElement("a");'
        'a.href=URL.createObjectURL(blob);a.download="sample-review.json";a.click();'
        'setTimeout(()=>URL.revokeObjectURL(a.href),1000);};</script>'
    )
    path.write_text(page, encoding="utf-8")


def evaluate_run_outputs(run: Path, database: Path, library_path: Path,
                         rules_path: Path, profiles_path: Path,
                         *, device: str) -> dict[str, object]:
    """Evaluate all held-out sources and write a local output-review board."""
    candidate_path = run / "heldout-candidates.json"
    if candidate_path.exists():
        candidate_report = json.loads(candidate_path.read_text(encoding="utf-8"))
    else:
        candidate_report = evaluate_heldout_inference(
            run, library_path, database, candidate_path, device=device,
            rules_path=rules_path, profiles_path=profiles_path,
        )
    split = json.loads((run / "split" / "split_manifest.json").read_text(encoding="utf-8"))
    test_sources = sorted(source for source, part in split["groups"].items() if part == "test")
    state = json.loads((run / "run.json").read_text(encoding="utf-8"))
    model = state["best_checkpoint"]
    rules = json.loads(rules_path.read_text(encoding="utf-8"))
    detector = YoloLogoDetector(
        DetectionSettings("yolo", device, Path(model["path"]),
                          rules.get("confidence", 0.25), rules.get("image_size", 960)),
        expected_sha256=model["sha256"],
    )
    previews = run / "previews"
    previews.mkdir(exist_ok=True)
    rows = []
    detector.load()
    try:
        with ReviewLibrary(database) as review:
            for source_id in test_sources:
                annotations = previews / f"{source_id}-annotations.json"
                source, absent = _truth(review, source_id, annotations)
                metadata = probe_video(source)
                allowed, excluded = _profile(profiles_path, "default", metadata.width, metadata.height)
                targets, evidence = _verified_targets(
                    source, detector, library_path, allowed, excluded,
                    rules.get("minimum_sample_hits", 3),
                )
                preview = previews / f"{source_id}-{uuid.uuid4().hex[:8]}{source.suffix.lower()}"
                if targets:
                    metrics = _mask_video(
                        source, preview, detector, targets, library_path,
                        ExportItem(source, "solid", "white", "default"),
                        allowed, excluded, rules.get("padding_pixels", 5),
                        Fraction(rules.get("validation_tolerance_ms", 5), 1000),
                        absent_frame_indices=absent,
                    )
                else:
                    shutil.copyfile(source, preview)
                    checked = validate_output(metadata, preview)
                    if not checked.valid:
                        raise VideoError(f"Held-out logo-free copy invalid: {checked.errors[0]}")
                    metrics = {"absent_masked_frames": 0, "short_internal_gaps": []}
                decoded = evaluate_masks(source, preview, annotations)
                observations = decoded["logo_observations"]
                coverage = (1 - decoded["observations_below_target"] / observations
                            if observations else 1.0)
                rows.append({
                    "source_video": source_id, "video": str(preview), "sha256": sha256_file(preview),
                    "per_frame_coverage": coverage,
                    "absent_masked_frames": metrics["absent_masked_frames"],
                    "short_internal_gaps": metrics["short_internal_gaps"],
                    "candidate_evidence": evidence,
                    "decoded_report": str(previews / f"{source_id}-decoded.json"),
                })
                write_json(previews / f"{source_id}-decoded.json", decoded, replace=True)
    finally:
        detector.close()
    mask_report = {
        "evaluation_status": "decoded_held_out",
        "checkpoint_sha256": model["sha256"],
        "dataset_fingerprint": split["dataset_fingerprint"],
        "sources": rows,
        "per_frame_coverage": min(row["per_frame_coverage"] for row in rows),
        "absent_masked_frames": sum(row["absent_masked_frames"] for row in rows),
    }
    write_json(run / "heldout-masks.json", mask_report, replace=True)
    board = run / "sample-output-review.html"
    _sample_board(board, rows)
    return {"candidate_report": str(candidate_path), "mask_report": str(run / "heldout-masks.json"),
            "sample_board": str(board), "candidate_precision": candidate_report["precision"],
            "candidate_recall": candidate_report["recall"],
            "minimum_per_frame_coverage": mask_report["per_frame_coverage"],
            "absent_masked_frames": mask_report["absent_masked_frames"]}
