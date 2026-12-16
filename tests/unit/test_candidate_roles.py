"""Test conservative contextual-text exclusions for automatic logo discovery."""

from fractions import Fraction

import pytest

pytest.importorskip("av")
pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from video_logo_masker.core.models import (
    BoundingBox,
    VideoFrame,
    VideoMetadata,
    VideoTimestamp,
)
from video_logo_masker.detection import candidate_roles
from video_logo_masker.detection.candidate_roles import CandidateRoles, classify_text
from video_logo_masker.detection.corner_discovery import CornerTarget, _unique_target
from video_logo_masker.detection.visibility import LogoEdges


@pytest.mark.parametrize(("lines", "role"), [
    (("Mosul, Iraq", "July 3, 2017"), "dateline"),
    (("| Mosul, Iraq", "-July 3, 2017 |"), "dateline"),
    (("Mosul, Iraq — July 3, 2017",), "dateline"),
    (("Date: 2020-02-29",), "dateline"),
    (("03 December 2026",), "dateline"),
    (("Reporter: Jane Doe",), "personal_information"),
    (("Jane Doe", "Reporting. Logan, W.Va."), "personal_information"),
    (("Phone: +1 (202) 555-0199",), "personal_information"),
    (("jane@example.test",), "personal_information"),
    (("Home address: 12 Example Street",), "personal_information"),
    (("CBC SPORTS",), None),
    (("Channel 24",), None),
    (("CBC SPORTS", "July 3, 2017"), None),
    (("VOA NEWS", "voanews.com"), None),
    (("July 32, 2017",), None),
    (("2 - 3",), None),
    (("NORTH COURTS",), None),
])
def test_classify_text(lines, role):
    assert classify_text(lines) == role


def test_exclusion_requires_repeat_evidence_and_report_omits_text(tmp_path, monkeypatch):
    media = VideoMetadata(tmp_path / "input.mp4", 40, 30, 0, Fraction(1, 25))
    box = BoundingBox(0, 0, 24, 18)

    def frames(source, times):
        for pts in times:
            yield VideoFrame(int(pts), source.width, source.height,
                             VideoTimestamp(int(pts), Fraction(1)), b"\0" * 3600)

    monkeypatch.setattr(candidate_roles, "_find_tesseract", lambda: "mock-tesseract")
    monkeypatch.setattr(candidate_roles, "sample_frames", frames)
    outputs = iter([None, "personal_information", None, "personal_information", "personal_information"])
    monkeypatch.setattr(candidate_roles, "_read_role", lambda *args: next(outputs))
    assert not CandidateRoles(media).excludes(box, (Fraction(0), Fraction(1), Fraction(2)))
    roles = CandidateRoles(media)
    assert roles.excludes(box, (Fraction(0), Fraction(1)))
    assert roles.report() == {
        "candidate_ocr_available": True,
        "excluded_candidates": [{
            "box": {"x1": 0, "y1": 0, "x2": 24, "y2": 18},
            "role": "personal_information",
        }],
    }


def test_dateline_exclusion_precedes_border_candidate_ranking(tmp_path, monkeypatch):
    media = VideoMetadata(tmp_path / "input.mp4", 200, 100, 0, Fraction(1, 25))
    edges = LogoEdges(np.ones(1, np.float32), np.zeros(1, np.float32), np.ones((1, 1), bool))
    location = BoundingBox(10, 10, 50, 20)
    watermark = BoundingBox(160, 75, 190, 92)
    candidates = [
        CornerTarget(location, location, edges, Fraction(), 12, 12, 100, (Fraction(),)),
        CornerTarget(watermark, watermark, edges, Fraction(), 12, 10, 90, (Fraction(),)),
    ]
    roles = CandidateRoles(media)
    monkeypatch.setattr(roles, "excludes", lambda box, times: box == location)
    assert _unique_target(candidates, "along the frame border", roles).box == watermark
