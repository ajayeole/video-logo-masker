"""Check target ambiguity and feature geometry using deterministic reference images."""

import pytest

cv2 = pytest.importorskip("cv2", reason="Install OpenCV for reference matching")
np = pytest.importorskip("numpy")

from video_logo_masker.core.models import BoundingBox
from video_logo_masker.detection.reference import ReferenceMatcher
from video_logo_masker.tracking.geometry import iou


def _matcher(tmp_path, logo):
    reference = tmp_path / "reference.png"
    assert cv2.imwrite(str(reference), logo)
    return ReferenceMatcher(reference, minimum_scale=0.8, maximum_scale=1.3,
                            scale_steps=7, ambiguity_margin=0.04)


def test_multiple_equally_plausible_global_matches_are_rejected(tmp_path):
    values = np.random.default_rng(17).integers(20, 230, (8, 10), dtype=np.uint8)
    logo = cv2.resize(values, (40, 32), interpolation=cv2.INTER_NEAREST)
    image = np.full((192, 240), 40, dtype=np.uint8)
    image[16:48, 12:52] = logo
    image[112:144, 148:188] = logo
    assert _matcher(tmp_path, logo).global_search(image, 0.8) is None


def test_feature_recovery_verifies_a_small_rotation_and_rejects_a_decoy(tmp_path):
    rng = np.random.default_rng(18)
    logo = np.full((104, 112), 50, dtype=np.uint8)
    for x, y, size, color in rng.integers([9, 9, 2, 100], [104, 96, 8, 230], size=(52, 4)):
        cv2.circle(logo, (int(x), int(y)), int(size), int(color), thickness=-1)
    matcher = _matcher(tmp_path, logo)
    matrix = cv2.getRotationMatrix2D((56, 52), 8, 1.1)
    matrix[:, 2] += (78, 64)
    image = cv2.warpAffine(logo, matrix, (320, 240), borderValue=50)
    match = matcher.feature_search(image)
    assert match is not None and match.feature_based
    assert iou(match.bbox, BoundingBox(65, 51, 204, 182)) >= 0.9
    noise = rng.integers(20, 225, (240, 320), dtype=np.uint8)
    assert matcher.feature_search(noise) is None
