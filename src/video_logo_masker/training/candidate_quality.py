"""Measure pre-review overlay proposals against completed human source reviews."""

import json
from dataclasses import asdict
from pathlib import Path

from video_logo_masker.core.exceptions import ConfigurationError, VideoError
from video_logo_masker.core.models import BoundingBox
from video_logo_masker.tracking.geometry import iou
from video_logo_masker.training.review_library import ReviewLibrary


def _matches(predictions: list[tuple[str, BoundingBox]], truth: list[tuple[str, BoundingBox]],
             threshold: float) -> tuple[set[str], set[str]]:
    """Maximum cardinality one-to-one IoU matching, including ambiguous overlaps."""
    edges = [
        sorted((j for j, (_, box) in enumerate(truth) if iou(prediction, box) >= threshold),
               key=lambda j: iou(prediction, truth[j][1]), reverse=True)
        for _, prediction in predictions
    ]
    owner: dict[int, int] = {}

    def assign(prediction: int, visited: set[int]) -> bool:
        for target in edges[prediction]:
            if target in visited:
                continue
            visited.add(target)
            if target not in owner or assign(owner[target], visited):
                owner[target] = prediction
                return True
        return False

    for index in range(len(predictions)):
        assign(index, set())
    matched_predictions = {predictions[index][0] for index in owner.values()}
    matched_truth = {truth[index][0] for index in owner}
    return matched_predictions, matched_truth


def evaluate_candidates(
    library: ReviewLibrary, sources: tuple[str, ...], *, iou_threshold: float = 0.5,
) -> dict[str, object]:
    """Score stored original proposals; never score a reviewer-corrected box as a prediction."""
    if not sources or len(set(sources)) != len(sources):
        raise ConfigurationError("Choose unique, completed source videos for candidate evaluation")
    if not 0 < iou_threshold <= 1:
        raise ConfigurationError("IoU threshold must be in (0, 1]")
    results = []
    tp = fp = fn = 0
    for source_id in sources:
        source = library.db.execute("""SELECT s.sha256,r.reviewer FROM sources s
            JOIN source_reviews r ON s.id=r.source_id WHERE s.id=?""", (source_id,)).fetchone()
        if source is None:
            raise ConfigurationError(f"Source {source_id} is missing or not fully reviewed")
        rows = library.db.execute("SELECT * FROM candidates WHERE source_id=? ORDER BY id",
                                  (source_id,)).fetchall()
        predictions: list[tuple[str, BoundingBox]] = []
        truth: list[tuple[str, BoundingBox]] = []
        for row in rows:
            evidence = json.loads(row["evidence_json"])
            if row["status"] == "needs_review":
                raise ConfigurationError(f"Source {source_id} has an unresolved candidate")
            if row["status"] == "approved":
                truth.append((row["id"], BoundingBox(**json.loads(row["box_json"]))))
            if row["proposal_id"].startswith("manual-") or evidence.get("status") == "excluded":
                continue
            if "box" in evidence:
                predictions.append((row["id"], BoundingBox(**evidence["box"])))
        matched_p, matched_t = _matches(predictions, truth, iou_threshold)
        false_positives = [name for name, _ in predictions if name not in matched_p]
        misses = [name for name, _ in truth if name not in matched_t]
        source_tp = len(matched_p)
        tp += source_tp
        fp += len(false_positives)
        fn += len(misses)
        results.append({"source_video": source_id, "source_sha256": source["sha256"],
                        "reviewed_by": source["reviewer"], "true_positives": source_tp,
                        "false_positives": len(false_positives), "false_negatives": len(misses),
                        "false_positive_ids": false_positives, "missed_ids": misses})
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"iou_threshold": iou_threshold, "sources": results,
            "true_positives": tp, "false_positives": fp, "false_negatives": fn,
            "precision": precision, "recall": recall,
            "meets_precision_95_recall_90": precision >= 0.95 and recall >= 0.90,
            "evaluation_status": "diagnostic_only",
            "release_eligible": False,
            "scope": "stored pre-review overlay proposals; no model inference or held-out check was run"}


def write_candidate_report(path: Path, report: dict[str, object]) -> None:
    if path.exists() or path.is_symlink():
        raise ConfigurationError(f"Candidate quality report already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def evaluate_heldout_inference(
    run: Path, library_path: Path, database: Path, output: Path, *, device: str = "cpu",
    rules_path: Path | None = None, profiles_path: Path | None = None,
) -> dict[str, object]:
    """Score regions the runtime verifier would accept on unseen source videos."""
    from video_logo_masker.config.settings import DetectionSettings
    from video_logo_masker.detection.overlay_candidates import analyze_overlays
    from video_logo_masker.detection.yolo import YoloLogoDetector
    from video_logo_masker.pipeline.export_video import _profile, _verified_targets
    from video_logo_masker.training.artifacts import sha256_file
    from video_logo_masker.video.metadata import probe_video

    state = json.loads((run / "run.json").read_text(encoding="utf-8"))
    split = json.loads((run / "split" / "split_manifest.json").read_text(encoding="utf-8"))
    library = json.loads((library_path / "manifest.json").read_text(encoding="utf-8"))
    sources = sorted(source for source, group in split["groups"].items() if group == "test")
    if state.get("status") != "EVALUATION_REQUIRED" or not sources:
        raise ConfigurationError("A completed fit and held-out test sources are required")
    if any(item["source_video"] in sources for item in library["references"]):
        raise ConfigurationError("Held-out sources cannot supply reference crops")
    model_info = state.get("best_checkpoint")
    if not isinstance(model_info, dict) or not isinstance(model_info.get("path"), str):
        raise ConfigurationError("Training run lacks a best checkpoint")
    checkpoint = Path(model_info["path"])
    digest = sha256_file(checkpoint)
    if digest != model_info.get("sha256"):
        raise ConfigurationError("Trained checkpoint changed since fit")
    rules = json.loads((rules_path or run / "rules.json").read_text(encoding="utf-8"))
    profiles = profiles_path or run / "profiles.json"
    detector = YoloLogoDetector(DetectionSettings(
        "yolo", device, checkpoint, rules.get("confidence", 0.25),
        rules.get("image_size", 960)),
                                expected_sha256=digest)
    results = []
    tp = fp = fn = 0
    with ReviewLibrary(database) as reviews:
        detector.load()
        try:
            for source_id in sources:
                source = reviews.db.execute("""SELECT s.path,s.sha256,r.reviewer FROM sources s
                    JOIN source_reviews r ON r.source_id=s.id WHERE s.id=?""",
                    (source_id,)).fetchone()
                if source is None:
                    raise ConfigurationError(f"Held-out source is not signed off: {source_id}")
                path = Path(source["path"])
                if sha256_file(path) != source["sha256"]:
                    raise ConfigurationError(f"Held-out source changed: {source_id}")
                report = analyze_overlays(path, detector=detector, reference_library=library_path)
                proposals = [(item["id"], BoundingBox(**item["box"]))
                             for item in report["candidates"] if item["status"] != "excluded"]
                metadata = probe_video(path)
                allowed, excluded = _profile(profiles, "default", metadata.width, metadata.height)
                try:
                    targets, evidence = _verified_targets(
                        path, detector, library_path, allowed, excluded,
                        rules.get("minimum_sample_hits", 3), report=report,
                    )
                    held_reason = None
                except VideoError as exc:
                    if not str(exc).startswith(("Too many overlapping review candidates",
                                                "Uncertain candidate evidence")):
                        raise
                    targets, evidence, held_reason = [], {}, str(exc)
                verified = [(item["candidate_id"], item["box"]) for item in targets]
                rows = reviews.db.execute(
                    "SELECT * FROM candidates WHERE source_id=? ORDER BY id", (source_id,)
                ).fetchall()
                approved = [(row["id"], row["identity"], BoundingBox(**json.loads(row["box_json"])))
                            for row in rows if row["status"] == "approved"]
                truth = [(name, box) for name, identity, box in approved if not any(
                    other_name != name and other_identity == identity
                    and other_box.x1 <= box.x1 and other_box.y1 <= box.y1
                    and other_box.x2 >= box.x2 and other_box.y2 >= box.y2
                    and (other_box != box or other_name < name)
                    for other_name, other_identity, other_box in approved
                )]
                if any(row["status"] == "needs_review" for row in rows):
                    raise ConfigurationError(f"Held-out review is incomplete: {source_id}")
                matched_p, matched_t = _matches(verified, truth, 0.5)
                raw_matched, _ = _matches(proposals, truth, 0.5)
                source_tp, source_fp, source_fn = len(matched_p), len(verified) - len(matched_p), len(truth) - len(matched_t)
                tp += source_tp
                fp += source_fp
                fn += source_fn
                results.append({
                    "source_video": source_id, "source_sha256": source["sha256"],
                    "reviewed_by": source["reviewer"], "true_positives": source_tp,
                    "false_positives": source_fp, "false_negatives": source_fn,
                    "false_positive_ids": [name for name, _ in verified if name not in matched_p],
                    "missed_ids": [name for name, _ in truth if name not in matched_t],
                    "verified_candidates": [{"id": name, "box": asdict(box)}
                                            for name, box in verified],
                    "proposal_diagnostic": {"count": len(proposals),
                                            "matched": len(raw_matched),
                                            "false_positive_ids": [name for name, _ in proposals
                                                                   if name not in raw_matched]},
                    "verification_evidence": evidence, "held_reason": held_reason,
                })
        finally:
            detector.close()
    outcome = {
        "evaluation_status": "held_out_inference", "candidate_stage": "verified_for_export",
        "checkpoint_sha256": digest,
        "reference_version": library["version"], "dataset_fingerprint": split["dataset_fingerprint"],
        "iou_threshold": 0.5, "sources": results,
        "true_positives": tp, "false_positives": fp, "false_negatives": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
    }
    write_candidate_report(output, outcome)
    return outcome
