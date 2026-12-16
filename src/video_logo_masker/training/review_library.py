"""Human-reviewed overlay decisions and immutable reference-library snapshots."""

import hashlib
import json
import os
import shutil
import sqlite3
import uuid
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from video_logo_masker.core.exceptions import ConfigurationError, VideoError
from video_logo_masker.core.models import BoundingBox
from video_logo_masker.video.decoder import sample_frames
from video_logo_masker.video.metadata import probe_video


def _hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _box(value: dict[str, int], width: int, height: int) -> BoundingBox:
    try:
        box = BoundingBox(*(value[key] for key in ("x1", "y1", "x2", "y2")))
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigurationError(f"Invalid review box: {value}") from exc
    if box.clipped(width, height) != box:
        raise ConfigurationError(f"Review box lies outside {width}x{height} frame: {value}")
    return box


class ReviewLibrary:
    """SQLite review ledger; only approved source crops can enter snapshots."""

    def __init__(self, database: Path) -> None:
        database = database.absolute()
        self.database = database
        database.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(database)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS sources (
                id TEXT PRIMARY KEY, path TEXT NOT NULL, sha256 TEXT NOT NULL,
                width INTEGER NOT NULL, height INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS candidates (
                id TEXT PRIMARY KEY, source_id TEXT NOT NULL REFERENCES sources(id),
                proposal_id TEXT NOT NULL, box_json TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('needs_review','approved','rejected','negative')),
                identity TEXT, visible_json TEXT NOT NULL, evidence_json TEXT NOT NULL,
                reviewed_by TEXT, UNIQUE(source_id, proposal_id)
            );
            CREATE TABLE IF NOT EXISTS reference_crops (
                id TEXT PRIMARY KEY, candidate_id TEXT NOT NULL REFERENCES candidates(id),
                identity TEXT NOT NULL, source_pts TEXT NOT NULL, path TEXT NOT NULL,
                sha256 TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY, candidate_id TEXT NOT NULL REFERENCES candidates(id),
                reviewer TEXT NOT NULL, action TEXT NOT NULL, details_json TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS source_reviews (
                source_id TEXT PRIMARY KEY REFERENCES sources(id),
                reviewer TEXT NOT NULL, reviewed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS source_events (
                id INTEGER PRIMARY KEY, source_id TEXT NOT NULL REFERENCES sources(id),
                reviewer TEXT NOT NULL, action TEXT NOT NULL, details_json TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
        """)

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> "ReviewLibrary":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def import_report(self, report_path: Path) -> dict[str, object]:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        source = Path(report["input"]).resolve(strict=True)
        metadata = probe_video(source)
        digest = _hash(source)
        source_id = f"source-{digest[:16]}"
        if (report["width"], report["height"]) != (metadata.width, metadata.height):
            raise ConfigurationError("Candidate report dimensions do not match the source video")
        rows = []
        for proposal in report["candidates"]:
            if proposal["status"] not in ("needs_review", "excluded"):
                raise ConfigurationError("Candidate report contains an invalid review status")
            box = _box(proposal["box"], metadata.width, metadata.height)
            proposal_id = str(proposal["id"])
            rows.append((f"{source_id}:{proposal_id}", source_id, proposal_id,
                         json.dumps(asdict(box), sort_keys=True), "needs_review", "[]",
                         json.dumps(proposal, sort_keys=True)))
        if len({row[0] for row in rows}) != len(rows):
            raise ConfigurationError("Candidate report contains duplicate IDs")
        with self.db:
            stored = self.db.execute("SELECT sha256 FROM sources WHERE id=?", (source_id,)).fetchone()
            if stored is not None and stored["sha256"] != digest:
                raise ConfigurationError("Source ID collision")
            self.db.execute("INSERT OR IGNORE INTO sources VALUES (?,?,?,?,?)",
                            (source_id, str(source), digest, metadata.width, metadata.height))
            self.db.executemany("""INSERT OR IGNORE INTO candidates
                (id,source_id,proposal_id,box_json,status,visible_json,evidence_json)
                VALUES (?,?,?,?,?,?,?)""", rows)
            self.db.execute("DELETE FROM source_reviews WHERE source_id=? AND EXISTS ("
                            "SELECT 1 FROM candidates WHERE source_id=? AND status='needs_review')",
                            (source_id, source_id))
        return {"source_video": source_id, "candidate_ids": [row[0] for row in rows]}

    def list_candidates(self, source_id: str | None = None) -> dict[str, object]:
        query = """SELECT c.*,s.path AS source_path FROM candidates c
            JOIN sources s ON s.id=c.source_id"""
        arguments: tuple[str, ...] = ()
        if source_id:
            query += " WHERE c.source_id=?"
            arguments = (source_id,)
        query += " ORDER BY c.source_id,c.id"
        return {"candidates": [
            {"id": row["id"], "source_video": row["source_id"],
             "source_path": row["source_path"], "box": json.loads(row["box_json"]),
             "status": row["status"], "identity": row["identity"],
             "visible": json.loads(row["visible_json"]), "evidence": json.loads(row["evidence_json"])}
            for row in self.db.execute(query, arguments)
        ]}

    def relocate_source(self, source_id: str, path: Path, reviewer: str) -> dict[str, str]:
        """Rebind a moved source only when its bytes and dimensions still match review provenance."""
        if not reviewer.strip():
            raise ConfigurationError("A reviewer is required to rebind a source path")
        row = self.db.execute("SELECT * FROM sources WHERE id=?", (source_id,)).fetchone()
        if row is None:
            raise ConfigurationError(f"Unknown source video: {source_id}")
        try:
            source = path.resolve(strict=True)
        except OSError as exc:
            raise VideoError(f"Cannot locate moved source {path}: {exc}") from exc
        if not source.is_file() or _hash(source) != row["sha256"]:
            raise VideoError("Moved source does not match the reviewed source hash")
        metadata = probe_video(source)
        if (metadata.width, metadata.height) != (row["width"], row["height"]):
            raise VideoError("Moved source dimensions differ from the reviewed source")
        with self.db:
            self.db.execute("UPDATE sources SET path=? WHERE id=?", (str(source), source_id))
            self.db.execute("INSERT INTO source_events(source_id,reviewer,action,details_json) VALUES (?,?,?,?)",
                            (source_id, reviewer.strip(), "source_relocated",
                             json.dumps({"from": row["path"], "to": str(source)})))
        return {"source_video": source_id, "path": str(source), "sha256": row["sha256"]}

    def add_manual(self, source_id: str, box: BoundingBox, reviewer: str, reason: str) -> dict[str, object]:
        if not reviewer.strip() or not reason.strip():
            raise ConfigurationError("Reviewer and reason are required for a missed overlay")
        source = self.db.execute("SELECT width,height FROM sources WHERE id=?", (source_id,)).fetchone()
        if source is None:
            raise ConfigurationError(f"Unknown source video: {source_id}")
        _box(asdict(box), source["width"], source["height"])
        proposal_id = f"manual-{uuid.uuid4().hex[:16]}"
        candidate_id = f"{source_id}:{proposal_id}"
        evidence = {"id": proposal_id, "strategy": "reviewer-added", "reason": reason.strip()}
        with self.db:
            self.db.execute("""INSERT INTO candidates
                (id,source_id,proposal_id,box_json,status,visible_json,evidence_json,reviewed_by)
                VALUES (?,?,?,?,'needs_review','[]',?,?)""",
                (candidate_id, source_id, proposal_id, json.dumps(asdict(box), sort_keys=True),
                 json.dumps(evidence), reviewer.strip()))
            self.db.execute("INSERT INTO events(candidate_id,reviewer,action,details_json) VALUES (?,?,?,?)",
                            (candidate_id, reviewer.strip(), "manual_add", json.dumps(evidence)))
            self.db.execute("DELETE FROM source_reviews WHERE source_id=?", (source_id,))
        return {"candidate_id": candidate_id, "source_video": source_id, "box": asdict(box)}

    def decide(
        self, candidate_id: str, decision: str, reviewer: str, *,
        identity: str | None = None, box: BoundingBox | None = None,
        visible: tuple[tuple[Fraction, Fraction], ...] = (),
    ) -> dict[str, object]:
        if decision not in {"approved", "rejected", "negative"} or not reviewer.strip():
            raise ConfigurationError("Decision and reviewer are required")
        if decision == "approved" and (not identity or not identity.strip()):
            raise ConfigurationError("Approved candidates need an identity")
        if decision != "approved" and identity is not None:
            raise ConfigurationError("Only approved candidates can have a logo identity")
        if any(start < 0 or end <= start for start, end in visible):
            raise ConfigurationError("Visible intervals must have nonnegative, increasing endpoints")
        with self.db:
            row = self.db.execute("""SELECT c.*,s.width,s.height FROM candidates c
                JOIN sources s ON s.id=c.source_id WHERE c.id=?""", (candidate_id,)).fetchone()
            if row is None:
                raise ConfigurationError(f"Unknown candidate: {candidate_id}")
            if box is not None:
                _box(asdict(box), row["width"], row["height"])
            else:
                box = BoundingBox(**json.loads(row["box_json"]))
            count = self.db.execute("SELECT COUNT(*) FROM reference_crops WHERE candidate_id=?",
                                    (candidate_id,)).fetchone()[0]
            if count:
                raise ConfigurationError("A candidate with stored references cannot be changed")
            intervals = [[str(a), str(b)] for a, b in visible]
            self.db.execute("""UPDATE candidates SET status=?,identity=?,box_json=?,visible_json=?,
                reviewed_by=? WHERE id=?""", (decision, identity.strip() if identity else None,
                                                 json.dumps(asdict(box), sort_keys=True),
                                                 json.dumps(intervals), reviewer.strip(), candidate_id))
            self.db.execute("INSERT INTO events(candidate_id,reviewer,action,details_json) VALUES (?,?,?,?)",
                            (candidate_id, reviewer.strip(), decision,
                             json.dumps({"box": asdict(box), "visible": intervals, "identity": identity})))
            self.db.execute("DELETE FROM source_reviews WHERE source_id=?", (row["source_id"],))
        return {"candidate_id": candidate_id, "decision": decision, "box": asdict(box),
                "visible": intervals, "identity": identity}

    def complete_source(self, source_id: str, reviewer: str) -> dict[str, object]:
        if not reviewer.strip():
            raise ConfigurationError("A reviewer is required to complete source review")
        source = self.db.execute("SELECT id FROM sources WHERE id=?", (source_id,)).fetchone()
        if source is None:
            raise ConfigurationError(f"Unknown source video: {source_id}")
        candidates = self.db.execute("SELECT id,status FROM candidates WHERE source_id=?", (source_id,)).fetchall()
        if not candidates or any(row["status"] == "needs_review" for row in candidates):
            raise ConfigurationError("Resolve every candidate before completing source review")
        pending_intervals = self.db.execute("""SELECT id FROM candidates WHERE source_id=?
            AND status='approved' AND visible_json='[]'""", (source_id,)).fetchone()
        if pending_intervals is not None:
            raise ConfigurationError(f"Approved candidate {pending_intervals['id']} needs visible intervals")
        with self.db:
            self.db.execute("""INSERT INTO source_reviews(source_id,reviewer) VALUES (?,?)
                ON CONFLICT(source_id) DO UPDATE SET reviewer=excluded.reviewer,
                reviewed_at=CURRENT_TIMESTAMP""", (source_id, reviewer.strip()))
        return {"source_video": source_id, "review_complete": True,
                "reviewer": reviewer.strip(), "candidates": len(candidates)}

    def add_reference(
        self, candidate_id: str, at: Fraction, reviewer: str, *, confirm_merge: bool = False,
    ) -> dict[str, object]:
        row = self.db.execute("""SELECT c.*,s.path AS source_path,s.sha256 AS source_sha,
            s.width,s.height FROM candidates c JOIN sources s ON c.source_id=s.id WHERE c.id=?""",
                              (candidate_id,)).fetchone()
        if row is None or row["status"] != "approved" or not row["reviewed_by"]:
            raise ConfigurationError("Reference crop requires an explicitly approved candidate")
        if not reviewer.strip() or at < 0:
            raise ConfigurationError("Reviewer and nonnegative source time are required")
        intervals = [(Fraction(a), Fraction(b)) for a, b in json.loads(row["visible_json"])]
        if intervals and not any(start <= at < end for start, end in intervals):
            raise ConfigurationError("Reference time falls outside approved visible intervals")
        source = Path(row["source_path"])
        if not source.is_file() or _hash(source) != row["source_sha"]:
            raise VideoError("Reviewed source video is missing or changed")
        metadata = probe_video(source)
        origin = metadata.start_time or Fraction()
        if metadata.duration is None or at >= metadata.duration:
            raise ConfigurationError("Reference time falls outside source duration")
        frame = next(sample_frames(metadata, iter((origin + at,))), None)
        if frame is None:
            raise VideoError("No decoded source frame at reference time")
        decoded_at = frame.timestamp.seconds - origin
        if intervals and not any(start <= decoded_at < end for start, end in intervals):
            raise ConfigurationError("Decoded reference frame falls outside approved visible intervals")
        box = BoundingBox(**json.loads(row["box_json"]))
        import cv2
        import numpy as np

        pixels = np.frombuffer(frame.pixels, np.uint8).reshape(frame.height, frame.width, 3)
        crop = cv2.cvtColor(pixels[box.y1:box.y2, box.x1:box.x2], cv2.COLOR_RGB2BGR)
        success, encoded = cv2.imencode(".png", crop)
        if not success:
            raise VideoError("Could not encode reviewed source crop")
        data = encoded.tobytes()
        digest = hashlib.sha256(data).hexdigest()
        reference_id = digest[:24]
        path = self.database.parent / "references" / f"{reference_id}.png"
        existing = self.db.execute("SELECT identity,candidate_id FROM reference_crops WHERE id=?",
                                   (reference_id,)).fetchone()
        if existing is not None and existing["identity"] != row["identity"]:
            raise ConfigurationError("Identical crop has a different identity; review the proposed merge")
        if existing is not None and existing["candidate_id"] != candidate_id:
            if not confirm_merge:
                raise ConfigurationError(
                    f"Identical crop already belongs to {existing['candidate_id']}; reviewer must confirm merge"
                )
            with self.db:
                self.db.execute("INSERT INTO events(candidate_id,reviewer,action,details_json) VALUES (?,?,?,?)",
                                (candidate_id, reviewer.strip(), "merge_confirmed",
                                 json.dumps({"reference_id": reference_id,
                                             "existing_candidate": existing["candidate_id"]})))
            return {"reference_id": reference_id, "identity": row["identity"],
                    "source_video": row["source_id"], "source_pts": str(frame.timestamp.seconds),
                    "path": str(path), "sha256": digest, "merged": True}
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            temporary.write_bytes(data)
            os.replace(temporary, path)
        elif _hash(path) != digest:
            raise VideoError("Stored reference image content changed")
        with self.db:
            self.db.execute("""INSERT OR IGNORE INTO reference_crops
                (id,candidate_id,identity,source_pts,path,sha256) VALUES (?,?,?,?,?,?)""",
                            (reference_id, candidate_id, row["identity"],
                             str(frame.timestamp.seconds), str(path), digest))
            self.db.execute("INSERT INTO events(candidate_id,reviewer,action,details_json) VALUES (?,?,?,?)",
                            (candidate_id, reviewer.strip(), "reference_add",
                             json.dumps({"reference_id": reference_id, "source_pts": str(frame.timestamp.seconds)})))
        return {"reference_id": reference_id, "identity": row["identity"],
                "source_video": row["source_id"], "source_pts": str(frame.timestamp.seconds),
                "path": str(path), "sha256": digest}

    def freeze(self, output: Path, *, exclude_sources: tuple[str, ...] = ()) -> dict[str, object]:
        if output.exists() or output.is_symlink():
            raise ConfigurationError(f"Library snapshot already exists: {output}")
        rows = self.db.execute("""SELECT r.*,c.source_id,c.status,s.sha256 AS source_sha
            FROM reference_crops r JOIN candidates c ON r.candidate_id=c.id
            JOIN sources s ON c.source_id=s.id ORDER BY r.id""").fetchall()
        records = []
        for row in rows:
            if row["status"] != "approved" or row["source_id"] in exclude_sources:
                continue
            path = self.database.parent / "references" / f"{row['id']}.png"
            if not path.is_file() or _hash(path) != row["sha256"]:
                raise VideoError(f"Approved reference image missing or changed: {path}")
            records.append({"id": row["id"], "identity": row["identity"],
                            "source_video": row["source_id"], "source_sha256": row["source_sha"],
                            "source_pts": row["source_pts"], "candidate_id": row["candidate_id"],
                            "path": f"references/{row['id']}.png", "sha256": row["sha256"]})
        payload = {"format_version": 1, "references": records, "excluded_sources": sorted(exclude_sources)}
        version = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        payload["version"] = version
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".library-", dir=output.parent) as temporary:
            stage = Path(temporary)
            (stage / "references").mkdir()
            for record in records:
                row = next(item for item in rows if item["id"] == record["id"])
                source_crop = self.database.parent / "references" / f"{row['id']}.png"
                shutil.copyfile(source_crop, stage / record["path"])
            (stage / "manifest.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            os.rename(stage, output)
        return {"output": str(output), "version": version, "references": len(records)}
