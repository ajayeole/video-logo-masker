"""CPU unit tests for MVP temporal verification, tracking/reacquisition and smoothing (synthetic detections)."""
import numpy as np
import pytest

from video_logo_masker.mvp.temporal import (OnlineTracker, TemporalConfig, build_timeline, iou, select_target)

FPS = 25.0
W, H = 1280, 720
LOGO = (1100.0, 40.0, 1220.0, 100.0)


def run(det_fn, n=250, stride=1, cfg=None, frames=None):
    cfg = cfg or TemporalConfig(template_tracking=False)
    tr = OnlineTracker(cfg, FPS)
    for f in range(0, n, stride):
        tr.update(f, det_fn(f), frames(f) if frames else None)
    target = select_target(tr.tracks, FPS, cfg)
    boxes, segs = build_timeline(target.obs, n, FPS, (W, H), cfg) if target else ([None] * n, [])
    return target, boxes, segs


def jitter(box, f, amp=2.0):
    r = np.random.default_rng(f)
    return tuple(float(v + r.uniform(-amp, amp)) for v in box)


def test_static_logo_bridges_single_misses():
    def det(f):
        return [] if f % 7 == 3 else [(*LOGO, 0.8)]  # periodic single-frame misses
    target, boxes, segs = run(det)
    assert target is not None
    assert all(b is not None for b in boxes), "a single missed detection must not drop the mask"
    assert segs == [(0, 249)]


def test_disappearance_beyond_gap_is_unmasked_then_reacquired_same_place():
    def det(f):
        return [(*LOGO, 0.8)] if (f < 80 or f >= 160) else []
    cfg = TemporalConfig(template_tracking=False, max_gap_s=1.0, pre_pad_s=0.2, post_pad_s=0.2)
    target, boxes, segs = run(det, cfg=cfg)
    assert len(segs) == 2
    assert boxes[120] is None                      # logo gone for 3.2 s -> no mask in the middle
    assert boxes[79] is not None and boxes[170] is not None
    assert boxes[84] is not None                   # exit padding (0.2 s = 5 frames)


def test_reappearance_at_new_position_is_merged():
    moved = (60.0, 600.0, 180.0, 660.0)
    def det(f):
        if f < 100:
            return [(*LOGO, 0.8)]
        if f >= 150:
            return [(*moved, 0.7)]
        return []
    target, boxes, segs = run(det)
    assert target.merged_reappearances == 1
    assert iou(boxes[50], LOGO) > 0.5 and iou(boxes[200], moved) > 0.5


def test_position_change_disabled_keeps_only_first():
    moved = (60.0, 600.0, 180.0, 660.0)
    def det(f):
        return [(*LOGO, 0.8)] if f < 100 else ([(*moved, 0.7)] if f >= 150 else [])
    cfg = TemporalConfig(template_tracking=False, allow_position_change=False)
    target, boxes, _ = run(det, cfg=cfg)
    assert boxes[200] is None and boxes[50] is not None


def test_spurious_short_false_positive_not_masked():
    def det(f):
        d = [(*LOGO, 0.8)]
        if f in (30, 31):  # 2-frame flicker elsewhere (e.g. subtitle text)
            d.append((500.0, 600.0, 800.0, 650.0, 0.6))
        return d
    target, boxes, _ = run(det)
    assert all(iou(b, LOGO) > 0.5 for b in boxes if b)


def test_no_verified_target_when_only_flicker():
    def det(f):
        return [(400.0, 300.0, 500.0, 350.0, 0.5)] if f in (10, 11) else []
    target, boxes, segs = run(det)
    assert target is None and segs == [] and all(b is None for b in boxes)


def test_one_target_picks_strongest_concurrent_logo():
    other = (40.0, 40.0, 140.0, 90.0)
    def det(f):
        return [(*LOGO, 0.9), (*other, 0.4)]
    target, boxes, _ = run(det)
    assert all(iou(b, LOGO) > 0.5 for b in boxes if b)
    assert len(target.track_ids) == 1  # concurrent other logo never merged


def test_smoothing_removes_jitter_on_static_logo():
    def det(f):
        return [(*jitter(LOGO, f, 2.0), 0.8)]
    _, boxes, _ = run(det)
    distinct = {b for b in boxes if b}
    assert len(distinct) <= 3, f"static logo box should be stable, got {len(distinct)} variants"


def test_moving_logo_followed_with_interpolation_and_stride():
    def det(f):
        x = 100 + 3 * f
        return [(x, 300.0, x + 100.0, 350.0, 0.8)]
    target, boxes, _ = run(det, n=200, stride=2)
    assert all(b is not None for b in boxes[:199])
    b = boxes[101]  # odd frame never sampled -> interpolated
    assert abs((b[0] + b[2]) / 2 - (100 + 3 * 101 + 50)) < 12


def test_entry_padding_and_padding_clip_to_frame():
    edge = (1200.0, 0.0, 1280.0, 30.0)
    def det(f):
        return [(*edge, 0.8)] if f >= 50 else []
    cfg = TemporalConfig(template_tracking=False, pre_pad_s=0.4)
    _, boxes, segs = run(det, cfg=cfg)
    assert segs[0][0] == 40
    x1, y1, x2, y2 = boxes[60]
    assert x2 <= W and y1 >= 0


def test_template_tracking_covers_detector_dropout():
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(0)
    bg = rng.integers(0, 60, (H, W), dtype=np.uint8)
    logo = np.zeros((60, 120), np.uint8)
    cv2.putText(logo, "TV9", (5, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.8, 255, 4)

    def frame(f):
        g = bg.copy()
        g[40:100, 1100:1220] = np.maximum(g[40:100, 1100:1220], logo)
        return g

    def det(f):  # detector loses the logo for 1.6 s (longer than max_gap) mid-video
        return [] if 60 <= f < 100 else [(*LOGO, 0.8)]

    cfg = TemporalConfig(template_tracking=True, max_gap_s=0.5, template_max_s=2.0)
    target, boxes, segs = run(det, n=160, cfg=cfg, frames=frame)
    assert all(b is not None for b in boxes), "template tracking should bridge the detector dropout"
    assert segs == [(0, 159)]


def test_unknown_config_key_rejected():
    with pytest.raises(ValueError):
        TemporalConfig.from_dict({"min_hitz": 3})


def _tracks_from(det_fn, n=100, fps=FPS):
    tr = OnlineTracker(TemporalConfig(template_tracking=False), fps)
    for f in range(n):
        tr.update(f, det_fn(f))
    return tr.tracks


def test_icon_and_wordmark_fragments_form_one_static_site():
    from video_logo_masker.mvp.temporal import group_sites
    icon, word = (1600.0, 40.0, 1640.0, 80.0), (1600.0, 40.0, 1850.0, 80.0)
    tracks = _tracks_from(lambda f: [(*icon, 0.6)] if f % 3 == 0 else ([(*word, 0.7)] if f % 3 == 1 else []))
    sites = group_sites(tracks, FPS, TemporalConfig(), (1920, 1080))
    assert len(sites) == 1 and sites[0].static and sites[0].box == word
    assert sites[0].prior > 2.0  # static + edge


def test_corner_watermark_beats_stronger_central_false_track():
    centre, corner = (900.0, 480.0, 1020.0, 600.0), (1700.0, 40.0, 1860.0, 110.0)
    tracks = _tracks_from(lambda f: [(*centre, 0.9), (*corner, 0.5)])
    target = select_target(tracks, FPS, TemporalConfig(), frame_size=(1920, 1080), n_frames=100)
    assert all(iou(o.box, corner) > 0.9 for o in target.obs.values())
    assert [s for s in target.sites if s["is_target"]][0]["box"] == list(corner)


def test_static_target_extended_by_presence_and_snapped_to_site_box():
    from video_logo_masker.mvp.temporal import group_sites
    box = (1700.0, 40.0, 1860.0, 110.0)
    tracks = _tracks_from(lambda f: [(box[0] + f % 2, box[1], box[2] + f % 2, box[3], 0.8)] if f < 30 else [], n=200)
    cfg = TemporalConfig()
    sites = group_sites(tracks, FPS, cfg, (1920, 1080))
    sites[0].presence = np.array([f < 150 for f in range(200)])
    sites[0].coverage = 0.75
    target = select_target(tracks, FPS, cfg, (1920, 1080), sites, 200)
    boxes, segs = build_timeline(target.obs, 200, FPS, (1920, 1080), cfg)
    assert segs and segs[0][0] == 0 and 149 <= segs[0][1] <= 149 + int(cfg.post_pad_s * FPS)
    assert len({b for b in boxes if b}) == 1  # one static mask box


def test_segment_veto_drops_detector_fp_cluster_rejected_by_template():
    from video_logo_masker.mvp.temporal import group_sites
    box = (1700.0, 40.0, 1860.0, 110.0)
    # true logo frames 100-199; a detector FP burst at the same place in frames 10-30
    tracks = _tracks_from(lambda f: [(*box, 0.8)] if (10 <= f <= 30 or 100 <= f < 200) else [], n=220)
    cfg = TemporalConfig()
    sites = group_sites(tracks, FPS, cfg, (1920, 1080))
    s = sites[0]
    s.presence = np.array([100 <= f < 200 for f in range(220)])
    s.scores = np.where(s.presence, 0.8, 0.05)
    s.coverage, s.template_quality = float(s.presence.mean()), 0.8
    target = select_target(tracks, FPS, cfg, (1920, 1080), sites, 220)
    assert min(target.obs) >= 100 and s.vetoed > 0


def test_weak_site_elsewhere_not_merged_as_position_change():
    a, b = (1700.0, 40.0, 1860.0, 110.0), (60.0, 40.0, 220.0, 110.0)
    tracks = _tracks_from(lambda f: [(*a, 0.8)] if f < 150 else ([(*b, 0.5)] if f < 160 else []), n=200)
    target = select_target(tracks, FPS, TemporalConfig(), (1920, 1080), n_frames=200)
    assert all(iou(o.box, a) > 0.9 for o in target.obs.values())
