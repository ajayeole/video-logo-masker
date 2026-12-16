"""Unattended, release-gated multi-region export with per-video isolation."""

from __future__ import annotations

import json
import shutil
import sqlite3
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from video_logo_masker.config.settings import DetectionSettings
from video_logo_masker.core.exceptions import ConfigurationError, LogoMaskerError, VideoError
from video_logo_masker.core.models import BoundingBox, VideoFrame
from video_logo_masker.detection.overlay_candidates import analyze_overlays
from video_logo_masker.detection.validation import validate_detections
from video_logo_masker.detection.yolo import YoloLogoDetector
from video_logo_masker.masking.rectangle import RectangleMasker
from video_logo_masker.tracking.geometry import iou
from video_logo_masker.storage.release_catalog import load_release
from video_logo_masker.video.decoder import sample_frames
from video_logo_masker.video.formats import CONTAINERS
from video_logo_masker.video.metadata import probe_video
from video_logo_masker.video.output import publish_new, require_new_video
from video_logo_masker.video.roundtrip import round_trip
from video_logo_masker.video.validation import validate_output


@dataclass(frozen=True)
class ExportItem:
    source: Path
    mask_type: str
    color: str
    area_profile: str
    allow_unmasked: bool = False


def select_inputs(args) -> list[ExportItem]:
    """Resolve a single input mode in deterministic filename order."""
    defaults = (args.mask_type, args.color, args.area_profile)
    if args.manifest:
        try:
            data = json.loads(args.manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ConfigurationError(f"Cannot read export manifest: {exc}") from exc
        if not isinstance(data, dict) or data.get("version") != 1 or (
            not isinstance(data.get("videos"), list)
        ):
            raise ConfigurationError("Export manifest requires version 1 and videos array")
        items = []
        for row in data["videos"]:
            if not isinstance(row, dict) or set(row) - {
                "input", "mask_type", "color", "area_profile", "allow_unmasked"
            } or type(row.get("allow_unmasked", False)) is not bool or (
                not isinstance(row.get("input"), str) or not row["input"].strip()
            ) or any(not isinstance(row.get(key, default), str) or not row.get(key, default)
                     for key, default in zip(("mask_type", "color", "area_profile"),
                                             defaults, strict=True)):
                raise ConfigurationError("Invalid export manifest video entry")
            source = (args.manifest.parent / row["input"]).resolve()
            items.append(ExportItem(source, row.get("mask_type", defaults[0]),
                                    row.get("color", defaults[1]), row.get("area_profile", defaults[2]),
                                    row.get("allow_unmasked", False)))
    elif args.input:
        items = [ExportItem(args.input.resolve(), *defaults)]
    else:
        if not args.input_dir.is_dir():
            raise ConfigurationError(f"Export input directory does not exist: {args.input_dir}")
        sources = sorted((p for p in args.input_dir.iterdir() if p.suffix.lower() in CONTAINERS),
                         key=lambda p: p.name)
        if args.first is not None:
            sources = sources[:args.first]
        items = [ExportItem(p.resolve(), *defaults) for p in sources]
    if not items or len({item.source for item in items}) != len(items):
        raise ConfigurationError("Export needs distinct input videos")
    return items


def _box(value: object, width: int, height: int) -> BoundingBox:
    if not isinstance(value, list) or len(value) != 4 or any(
        type(part) is not int for part in value
    ):
        raise ConfigurationError("Area profile box must contain four original-frame integers")
    box = BoundingBox(*value)
    if box.clipped(width, height) != box:
        raise ConfigurationError("Area profile box lies outside the video frame")
    return box


def _profile(path: Path, name: str, width: int, height: int):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("version") != 1 or (
        not isinstance(data.get("profiles"), dict)
    ) or (
        name not in data["profiles"]
    ):
        raise ConfigurationError(f"Area profile is not approved in this release: {name}")
    profile = data["profiles"][name]
    if not isinstance(profile, dict) or set(profile) - {"allowed", "excluded"} or any(
        not isinstance(profile.get(key, []), list) for key in ("allowed", "excluded")
    ):
        raise ConfigurationError("Area profile has unknown fields")
    allowed = tuple(_box(value, width, height) for value in profile.get("allowed", []))
    excluded = tuple(_box(value, width, height) for value in profile.get("excluded", []))
    return allowed, excluded


def _eligible(box: BoundingBox, allowed: tuple[BoundingBox, ...],
              excluded: tuple[BoundingBox, ...]) -> bool:
    area = (box.x2 - box.x1) * (box.y2 - box.y1)
    def covered(region: BoundingBox) -> float:
        left, top = max(box.x1, region.x1), max(box.y1, region.y1)
        right, bottom = min(box.x2, region.x2), min(box.y2, region.y2)
        return max(0, right - left) * max(0, bottom - top) / area
    return (not allowed or any(covered(region) >= 0.8 for region in allowed)) and (
        not any(covered(region) > 0.1 for region in excluded)
    )


def _matchers(library: Path, identities: set[str] | None = None):
    from video_logo_masker.detection.reference import ReferenceMatcher

    rows = json.loads((library / "manifest.json").read_text(encoding="utf-8"))["references"]
    result = {}
    for row in rows:
        if identities is not None and row["identity"] not in identities:
            continue
        matcher = ReferenceMatcher(library / row["path"], minimum_scale=0.5,
                                   maximum_scale=2.0, scale_steps=9, ambiguity_margin=0.04)
        result.setdefault(row["identity"], []).append(matcher)
    return result


def _reference_identity(strategies: list[str]) -> str | None:
    return next((name.split(":", 1)[1] for name in strategies
                 if name.startswith("approved-reference:")), None)


def _verified_targets(source: Path, detector, library: Path, allowed, excluded,
                      minimum_hits: int, *, report: dict | None = None) -> tuple[list[dict], dict]:
    from video_logo_masker.tracking.optical_flow import grayscale

    if report is None:
        report = analyze_overlays(source, detector=detector, reference_library=library)
    candidates = [row for row in report["candidates"] if row["status"] != "excluded"
                  and _eligible(BoundingBox(**row["box"]), allowed, excluded)]
    if len(candidates) > 64:
        raise VideoError("Too many overlapping review candidates; hold this video")
    identities = {_reference_identity(row["strategies"]) for row in candidates}
    matchers = _matchers(library, {identity for identity in identities if identity is not None})
    source_meta = probe_video(source)
    if source_meta.duration is None or source_meta.duration <= 0:
        raise VideoError(f"Cannot establish a positive video duration for {source}")
    start = source_meta.start_time or Fraction()
    times = (start + source_meta.duration * Fraction(index, 16) for index in range(16))
    hits = [set() for _ in candidates]
    for frame in sample_frames(source_meta, times):
        detections = validate_detections(frame, detector.detect(frame))
        gray = grayscale(frame)
        reference_hits = {identity: [matcher.global_search(gray, 0.88)
                                      for matcher in methods]
                          for identity, methods in matchers.items()}
        for index, row in enumerate(candidates):
            anchor = BoundingBox(**row["box"])
            detected = any(iou(anchor, item.bbox) >= 0.5 for item in detections)
            identity = _reference_identity(row["strategies"])
            matched = identity is not None and any(
                match is not None and iou(anchor, match.bbox) >= 0.5
                for match in reference_hits.get(identity, [])
            )
            if detected or matched:
                hits[index].add(frame.index)
    selected = []
    uncertain = []
    for row, supported in zip(candidates, hits, strict=True):
        if len(supported) >= minimum_hits:
            selected.append({"candidate_id": row["id"], "box": BoundingBox(**row["box"]),
                             "identity": _reference_identity(row["strategies"]),
                             "hits": len(supported)})
        elif any(strategy == "generic-detector" or strategy.startswith("approved-reference:")
                 for strategy in row["strategies"]):
            uncertain.append(row["id"])
    if uncertain:
        raise VideoError(f"Uncertain candidate evidence requires review: {', '.join(uncertain)}")
    return selected, {"candidates": len(candidates), "verified": len(selected),
                      "evidence_frames": 16}


def _mask_video(source: Path, staged: Path, detector, targets: list[dict], library: Path,
                item: ExportItem, allowed, excluded, padding: int, tolerance: Fraction,
                absent_frame_indices: set[int] | None = None) -> dict:
    from video_logo_masker.tracking.optical_flow import grayscale

    masker = RectangleMasker(padding, color=item.color, mask_type=item.mask_type)
    matchers = _matchers(library, {target["identity"] for target in targets
                                   if target["identity"] is not None})
    masked_frames = 0
    absent_masked_frames = 0
    regions = 0
    last_boxes = [target["box"] for target in targets]
    last_seen: list[Fraction | None] = [None for _ in targets]
    target_hits = [0 for _ in targets]
    previous_masked: list[int | None] = [None for _ in targets]
    short_gaps: list[dict[str, int]] = []

    def transform(frames: Iterator[VideoFrame]) -> Iterator[VideoFrame]:
        nonlocal masked_frames, absent_masked_frames, regions
        for frame in frames:
            detections = validate_detections(frame, detector.detect(frame))
            gray = grayscale(frame)
            selected = []
            for index, target in enumerate(targets):
                prior = last_boxes[index]
                nearby = [item for item in detections
                          if iou(item.bbox, prior) >= 0.2 and _eligible(item.bbox, allowed, excluded)]
                matches = []
                if target["identity"] is not None:
                    for matcher in matchers.get(target["identity"], []):
                        match = matcher.local(gray, prior, 0.84, wide=True)
                        if match is not None and _eligible(match.bbox, allowed, excluded):
                            matches.append(match)
                if nearby:
                    box = max(nearby, key=lambda item: item.confidence).bbox
                elif matches:
                    box = max(matches, key=lambda item: item.confidence).bbox
                else:
                    box = None
                    seen = last_seen[index]
                    if seen is not None and frame.timestamp.seconds - seen <= Fraction(5, 4):
                        from video_logo_masker.detection.visibility import Visibility

                        for matcher in matchers.get(target["identity"], []):
                            edges = matcher.visibility_edges(prior.x2 - prior.x1, prior.y2 - prior.y1)
                            if edges is not None and edges.visibility(
                                gray[prior.y1:prior.y2, prior.x1:prior.x2]
                            ) in {Visibility.PRESENT, Visibility.FAINT}:
                                box = prior
                                break
                    if box is None:
                        continue
                if iou(prior, box) >= 0.85:
                    box = prior
                last_boxes[index] = box
                if nearby or matches:
                    last_seen[index] = frame.timestamp.seconds
                selected.append(box)
                prior_frame = previous_masked[index]
                if prior_frame is not None and 0 < frame.index - prior_frame - 1 <= 2:
                    short_gaps.append({"target": index, "start_frame": prior_frame + 1,
                                       "end_frame": frame.index - 1})
                previous_masked[index] = frame.index
                target_hits[index] += 1
            if selected:
                masked_frames += 1
                regions += len(selected)
                if absent_frame_indices is not None and frame.index in absent_frame_indices:
                    absent_masked_frames += 1
            masked = masker.apply_many(frame, selected)
            if selected and (allowed or excluded):
                import numpy as np

                original = np.frombuffer(frame.pixels, np.uint8).reshape(frame.height, frame.width, 3)
                pixels = np.frombuffer(masked.pixels, np.uint8).reshape(frame.height, frame.width, 3).copy()
                permitted = np.zeros((frame.height, frame.width), dtype=bool) if allowed else np.ones(
                    (frame.height, frame.width), dtype=bool,
                )
                for region in allowed:
                    permitted[region.y1:region.y2, region.x1:region.x2] = True
                for region in excluded:
                    permitted[region.y1:region.y2, region.x1:region.x2] = False
                pixels[~permitted] = original[~permitted]
                masked = replace(masked, pixels=pixels.tobytes())
            yield masked

    round_trip(source, staged, tolerance=tolerance, transform_frames=transform)
    return {"masked_frames": masked_frames, "masked_regions": regions,
            "absent_masked_frames": absent_masked_frames,
            "targets_without_masks": [index for index, count in enumerate(target_hits) if not count],
            "short_internal_gaps": short_gaps}


def _unmasked_copy(source: Path, staged: Path, tolerance: Fraction) -> None:
    shutil.copyfile(source, staged)
    check = validate_output(probe_video(source), staged, tolerance=tolerance)
    if not check.valid:
        raise VideoError(f"Logo-free copy failed validation: {check.errors[0]}")


def export_videos(args, *, database: Path) -> tuple[dict[str, object], int]:
    """Publish only automatically validated videos from an approved release."""
    release_path, release = load_release(args.releases, args.release)
    rules = json.loads((release_path / "evidence" / "rules.json").read_text(encoding="utf-8"))
    if rules.get("version") != 1:
        raise ConfigurationError("Release detection rules are invalid")
    minimum_hits = rules.get("minimum_sample_hits", 3)
    if type(minimum_hits) is not int or not 1 <= minimum_hits <= 16:
        raise ConfigurationError("Release minimum_sample_hits must be 1–16")
    items = select_inputs(args)
    if args.output_dir.resolve() in {item.source.parent for item in items}:
        raise ConfigurationError("Export output directory must differ from source directories")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    database.parent.mkdir(parents=True, exist_ok=True)
    batch_id = uuid.uuid4().hex
    outcomes = []
    detector = YoloLogoDetector(
        DetectionSettings("yolo", args.device, release_path / "model.pt",
                          rules.get("confidence", 0.25), rules.get("image_size", 960)),
        expected_sha256=release["model_sha256"],
    )
    with sqlite3.connect(database) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS export_attempts (
            batch_id TEXT, source TEXT, release_id TEXT, status TEXT, output TEXT, reason TEXT,
            PRIMARY KEY(batch_id, source))""")
        detector.load()
        try:
            for item in items:
                destination = args.output_dir / f"{item.source.stem}_masked{item.source.suffix.lower()}"
                outcome = {"source": str(item.source), "output": str(destination)}
                try:
                    if item.source.suffix.lower() not in CONTAINERS:
                        raise VideoError("Unsupported input extension")
                    if item.mask_type not in {"solid", "blur", "pixelize"}:
                        raise ConfigurationError("Mask type must be solid, blur or pixelize")
                    if item.mask_type != "solid" and item.color != "white":
                        raise ConfigurationError("A solid color is only valid with solid masking")
                    require_new_video(destination)
                    source_meta = probe_video(item.source)
                    allowed, excluded = _profile(release_path / "evidence" / "profiles.json",
                                                 item.area_profile, source_meta.width, source_meta.height)
                    tolerance = Fraction(rules.get("validation_tolerance_ms", 5), 1000)
                    targets, evidence = _verified_targets(
                        item.source, detector, release_path / "library",
                        allowed, excluded, minimum_hits,
                    )
                    outcome["evidence"] = evidence
                    with TemporaryDirectory(prefix=".logo-export-", dir=args.output_dir) as temporary:
                        staged = Path(temporary) / destination.name
                        if not targets:
                            if not item.allow_unmasked:
                                raise VideoError("No verified overlay; video held for review")
                            _unmasked_copy(item.source, staged, tolerance)
                            outcome["mode"] = "approved_unmasked_copy"
                        else:
                            metrics = _mask_video(item.source, staged, detector, targets,
                                                  release_path / "library", item, allowed, excluded,
                                                  rules.get("padding_pixels", 5), tolerance)
                            if metrics["masked_frames"] == 0:
                                raise VideoError("Verified candidates did not appear during export")
                            if metrics["targets_without_masks"]:
                                raise VideoError("A verified target was never masked during export")
                            if metrics["short_internal_gaps"]:
                                raise VideoError("Short internal mask gaps require review")
                            outcome["metrics"] = metrics
                        publish_new(staged, destination)
                    outcome["status"] = "PUBLISHED"
                except (OSError, ValueError, LogoMaskerError) as exc:
                    outcome["status"] = "HELD"
                    outcome["reason"] = str(exc)
                db.execute("INSERT INTO export_attempts VALUES (?,?,?,?,?,?)",
                           (batch_id, str(item.source), release["release_id"], outcome["status"],
                            str(destination) if outcome["status"] == "PUBLISHED" else None,
                            outcome.get("reason")))
                db.commit()
                outcomes.append(outcome)
        finally:
            detector.close()
    report = {"batch_id": batch_id, "release_id": release["release_id"],
              "published": sum(row["status"] == "PUBLISHED" for row in outcomes),
              "held": sum(row["status"] == "HELD" for row in outcomes), "videos": outcomes}
    report_path = args.output_dir / f"export-{batch_id}.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return {**report, "report": str(report_path)}, int(report["held"] > 0)
