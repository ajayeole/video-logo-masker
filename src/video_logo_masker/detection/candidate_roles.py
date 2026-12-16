"""Exclude confidently recognized contextual text from automatic logo selection."""

import csv
import io
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import date
from fractions import Fraction
from pathlib import Path
from typing import cast

import cv2

from video_logo_masker.core.models import BoundingBox, VideoMetadata
from video_logo_masker.tracking.geometry import iou
from video_logo_masker.tracking.optical_flow import Gray, grayscale
from video_logo_masker.video.decoder import sample_frames

_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
_MONTH = r"(?:" + "|".join(name + "|" + name[:3] for name in _MONTHS) + r")\.?"
_DATE_PREFIX = re.compile(r"^date\s*:\s*", re.IGNORECASE)
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_PERSON_FIELD = re.compile(
    r"\b(?:phone|tel(?:ephone)?|mobile|passport|(?:personal|national|government) id)\s*[:#]\s*"
    r"\+?[\w(][\w. ()/-]{5,}", re.IGNORECASE,
)
_NAME = r"[^\W\d_]+(?:[-’'][^\W\d_]+)*(?:\s+[^\W\d_]+(?:[-’'][^\W\d_]+)*){1,3}"
_NAME_FIELD = re.compile(r"^(?:reporter|correspondent|name)\s*:\s*" + _NAME + r"$", re.IGNORECASE)
_NAME_LINE = re.compile(_NAME)
_ADDRESS = re.compile(r"\b(?:home |street )?address\s*:\s*\d{1,6}\s+\S+", re.IGNORECASE)
_PLACE = re.compile(r"^(?:location\s*:\s*[^\d]+|[^\W\d_][^\d,:]{0,35},\s*[^\W\d_][^\d,:]{0,35})$",
                    re.IGNORECASE)


def _is_date(line: str) -> bool:
    line = _DATE_PREFIX.sub("", line).casefold()
    iso = re.fullmatch(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", line)
    numeric = re.fullmatch(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})", line)
    separator = r"(?:\s*,\s*|\s+)"
    mdy = re.fullmatch(rf"({_MONTH})\s+(\d{{1,2}})(?:st|nd|rd|th)?{separator}(\d{{4}})", line)
    dmy = re.fullmatch(rf"(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH}){separator}(\d{{4}})", line)
    choices: list[tuple[int, int, int]] = []
    if iso:
        year, month, day = map(int, iso.groups())
        choices.append((year, month, day))
    if numeric:
        first, second, year = map(int, numeric.groups())
        choices.extend(((year, first, second), (year, second, first)))
    if mdy is not None or dmy is not None:
        if mdy is not None:
            month_text, day_text, year_text = mdy.groups()
        else:
            assert dmy is not None
            day_text, month_text, year_text = dmy.groups()
        month = next(index for index, name in enumerate(_MONTHS, 1) if name.startswith(month_text[:3]))
        choices.append((int(year_text), month, int(day_text)))
    for year, month, day in choices:
        if 1900 <= year <= 2199:
            try:
                date(year, month, day)
            except ValueError:
                continue
            return True
    return False


def classify_text(lines: tuple[str, ...]) -> str | None:
    """Return a narrow exclusion role. Unrecognized text remains a candidate."""
    fragments = [part for line in lines for part in re.split(r"\s+[|•—]\s+", line)]
    lines = tuple(label for part in fragments if (label := part.strip(" |[]{}_-—,:.")))
    for index, line in enumerate(lines):
        if _EMAIL.search(line) or _NAME_FIELD.fullmatch(line) or _ADDRESS.search(line):
            return "personal_information"
        field = _PERSON_FIELD.search(line)
        if field is not None and sum(char.isdigit() for char in field[0]) >= 5:
            return "personal_information"
        if index and re.match(r"^reporting\b", line, re.IGNORECASE) and _NAME_LINE.fullmatch(lines[index - 1]):
            return "personal_information"
    dates = [_is_date(line) for line in lines]
    if any(dates) and all(is_date or _PLACE.fullmatch(line) for line, is_date in zip(lines, dates, strict=True)):
        return "dateline"
    return None


def _find_tesseract() -> str | None:
    return shutil.which("tesseract") or shutil.which(str(Path(sys.executable).with_name("tesseract")))


def _read_text(executable: str, image: Gray) -> tuple[str, ...]:
    height, width = image.shape
    scale = min(3.0, 1000 / width, 240 / height)
    if round(min(width, height) * scale) < 1:
        return ()
    resized = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    success, encoded = cv2.imencode(".png", resized)
    if not success:
        return ()
    try:
        result = subprocess.run(
            [executable, "stdin", "stdout", "-l", "eng", "--psm", "6", "tsv"],
            input=encoded.tobytes(), capture_output=True, timeout=4, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ()
    if result.returncode:
        return ()
    lines: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for row in csv.DictReader(io.StringIO(result.stdout.decode(errors="replace")),
                              delimiter="\t", quoting=csv.QUOTE_NONE):
        if row.get("level") != "5":
            continue
        try:
            confidence = float(row["conf"])
        except (KeyError, ValueError, TypeError):
            continue
        if confidence >= 50 and (word := (row.get("text") or "").strip()):
            key = (row.get("block_num", ""), row.get("par_num", ""), row.get("line_num", ""))
            lines[key].append(word)
    return tuple(" ".join(words) for words in lines.values())


def _read_role(executable: str, image: Gray) -> str | None:
    role = classify_text(_read_text(executable, image))
    if role is not None:
        return role
    # A local threshold can separate white caption text from a changing scene behind it.
    high_contrast = cv2.adaptiveThreshold(
        image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, -8,
    )
    padded = cv2.copyMakeBorder(high_contrast, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=255)
    return classify_text(_read_text(executable, cast(Gray, padded)))


class CandidateRoles:
    """Review only discovered crops. Keep recognized text out of reports."""

    def __init__(self, source: VideoMetadata) -> None:
        self.source = source
        self.executable = _find_tesseract()
        self.excluded: list[tuple[BoundingBox, str]] = []
        self._checked: set[tuple[BoundingBox, tuple[Fraction, ...]]] = set()

    def excludes(self, box: BoundingBox, times: tuple[Fraction, ...]) -> bool:
        if not self.executable:
            return False
        if any(iou(box, known) >= 0.75 for known, _ in self.excluded):
            return True
        selected = tuple(sorted(set(times[:3])))
        key = (box, selected)
        if key in self._checked:
            return False
        self._checked.add(key)
        crop = BoundingBox(box.x1 - 4, box.y1 - 4, box.x2 + 4, box.y2 + 4).clipped(
            self.source.width, self.source.height,
        )
        assert crop is not None
        votes: Counter[str] = Counter()
        frames = sample_frames(self.source, iter(selected))
        try:
            for frame in frames:
                image = grayscale(frame)[crop.y1:crop.y2, crop.x1:crop.x2]
                role = _read_role(self.executable, image)
                if role is not None:
                    votes[role] += 1
                    if votes[role] == 2:
                        self.excluded.append((box, role))
                        return True
        finally:
            frames.close()
        return False

    def report(self) -> dict[str, object]:
        return {
            "candidate_ocr_available": self.executable is not None,
            "excluded_candidates": [{"box": asdict(box), "role": role} for box, role in self.excluded],
        }
