"""Temporal verification, tracking/reacquisition and box smoothing for one target logo per video.

Pure NumPy logic (OpenCV only for optional template tracking) so it is unit-testable on CPU:

  OnlineTracker.update()  per sampled frame: associate detections to tracks, template-track through
                          detector misses, start/expire tracks.
  select_target()         temporal verification: keep tracks seen on >= min_hits frames over >= min_duration,
                          pick the strongest one, merge later/earlier tracks that are the same logo
                          reappearing (same place, or moved when allow_position_change).
  build_timeline()        per-frame boxes: bridge short gaps, robust smoothing + static snapping,
                          entry/exit padding, box padding and clipping.
Boxes are (x1, y1, x2, y2) in original-frame pixels; right/bottom edges exclusive after build_timeline.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

Detection = tuple[float, float, float, float, float]  # x1, y1, x2, y2, confidence


@dataclass
class TemporalConfig:
    det_conf: float = 0.25            # detections below this are ignored entirely
    new_track_conf: float = 0.35      # an unmatched detection must reach this to start a track
    assoc_iou: float = 0.3            # IoU to associate a detection with a track
    assoc_center_frac: float = 0.6    # ...or center distance <= frac * track box size (moving logos)
    max_size_ratio: float = 2.0       # area ratio limit for association
    lost_timeout_s: float = 1.5       # expire a track after this long without any support
    template_tracking: bool = True    # OpenCV template matching through detector misses
    template_score: float = 0.75
    template_search_scale: float = 2.5
    template_max_s: float = 2.0       # max continuous template-only tracking (avoid drift / stale masks)
    min_hits: int = 3                 # temporal verification: detector hits needed to accept a track
    min_duration_s: float = 0.5       # ...spanning at least this long
    min_target_score: float = 1.2     # ...and summed confidence at least this
    reacquire: bool = True
    reacquire_same_place_iou: float = 0.3
    reacquire_min_hits: int = 6       # hits needed to merge a reappearance at a NEW position
    reacquire_min_evidence_frac: float = 0.2  # ...and evidence >= this * target evidence; site must be static
    reacquire_size_ratio: float = 2.0
    allow_position_change: bool = True
    max_overlap_frames: int = 2       # tolerated temporal overlap when merging tracks
    max_gap_s: float = 1.0            # bridge observation gaps up to this (missed detections)
    smooth_window: int = 5            # rolling-median window over observations (odd)
    static_iou: float = 0.85          # snap to the segment median box when this close (kills jitter)
    pre_pad_s: float = 0.25           # extend each visible segment backwards (animated entry)
    post_pad_s: float = 0.25          # ...and forwards (animated exit)
    box_pad_frac: float = 0.08        # grow boxes by this fraction of width/height per side
    box_pad_px: int = 4               # ...plus this many pixels
    # -- sites: fragments / reappearances of one logo at one place are scored together ------------
    site_merge_iou: float = 0.3       # tracks whose median boxes overlap this much form one site
    site_merge_containment: float = 0.7  # ...or one box lies this much inside the other (icon + wordmark)
    site_merge_max_grow: float = 1.6  # ...and the container is at most this much larger on one axis (logo+text
                                      # extends along one axis; a box larger in both is a different object)
    static_motion_frac: float = 0.08  # site is static if det-box centre std <= frac * box diagonal
    static_bonus: float = 1.5         # watermarks are overlays: prefer static sites
    edge_band: float = 0.2            # centre within this fraction of a frame edge => edge site
    edge_bonus: float = 1.5           # watermarks sit near edges/corners
    center_penalty: float = 0.35      # centre in the middle half of both axes => unlikely watermark
    # -- presence verification (OpenCV): extend a static site over detector misses -----------------
    verify_presence: bool = True
    verify_top_k: int = 3             # verify this many best static sites
    verify_min_site_hits: int = 4     # detector hits needed before a site may be extended by verification
    verify_min_score: float = 0.3     # absolute gradient-NCC floor for "logo present"
    verify_rel_score: float = 0.6     # ...and >= this * median score on detector-hit frames
    verify_max_threshold: float = 0.40  # cap: a template overfit to one scene must not set the bar too high
    verify_refine_iters: int = 2      # rebuild the template from verified frames this many times
    verify_template_bin_s: float = 1.0  # template uses at most one frame per this many seconds
    verify_template_percentile: float = 30.0  # per-pixel statistic over template frames; low => only persistent edges
    verify_veto: bool = True          # drop target segments the template clearly rejects (detector FPs)
    verify_veto_presence: float = 0.1 # ...segment (obs cluster) with verified presence below this fraction
    verify_veto_min_quality: float = 0.5  # ...only if the template matches the detector frames this well
    verify_veto_max_frac: float = 0.5     # ...and never veto more than this fraction of the target's detections
    verify_window_s: float = 0.5      # majority filter over per-frame presence
    verify_slack_frac: float = 0.15   # search margin around the site box (small jitter)
    verify_max_px: int = 4000         # crops downscaled to at most this many pixels (memory/speed)
    verify_memory_mb: int = 512       # crop buffer budget; stride grows for very long videos
    verify_coverage_weight: float = 4.0  # final site score *= 1 + weight * verified coverage

    @classmethod
    def from_dict(cls, d: dict | None) -> "TemporalConfig":
        d = d or {}
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown temporal settings: {sorted(unknown)}")
        return cls(**d)


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def _area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _size_ok(a, b, ratio) -> bool:
    aa, ab = _area(a), _area(b)
    return aa > 0 and ab > 0 and max(aa, ab) / min(aa, ab) <= ratio


def _center_dist(a, b) -> float:
    return math.hypot((a[0] + a[2]) / 2 - (b[0] + b[2]) / 2, (a[1] + a[3]) / 2 - (b[1] + b[3]) / 2)


@dataclass
class Observation:
    box: tuple[float, float, float, float]
    conf: float
    source: str  # "det" | "tpl" | "verify"


@dataclass
class Track:
    track_id: int
    obs: dict[int, Observation] = field(default_factory=dict)
    last_frame: int = -1
    last_det_frame: int = -1
    active: bool = True
    template: np.ndarray | None = None

    @property
    def last_box(self):
        return self.obs[self.last_frame].box

    @property
    def det_frames(self) -> list[int]:
        return sorted(f for f, o in self.obs.items() if o.source == "det")

    def median_box(self, det_only: bool = True):
        boxes = [o.box for o in self.obs.values() if o.source == "det" or not det_only] or [o.box for o in self.obs.values()]
        return tuple(np.median(np.array(boxes), axis=0).tolist())

    def add(self, frame: int, box, conf: float, source: str) -> None:
        self.obs[frame] = Observation(tuple(float(v) for v in box), float(conf), source)
        self.last_frame = frame
        if source == "det":
            self.last_det_frame = frame


class OnlineTracker:
    """Multi-track association over sampled frames; the target is chosen afterwards."""

    def __init__(self, cfg: TemporalConfig, fps: float):
        self.cfg, self.fps = cfg, max(fps, 1e-6)
        self.tracks: list[Track] = []
        self._next = 0
        self.stats = {"detections": 0, "template_updates": 0, "tracks_started": 0, "tracks_expired": 0}

    def _frames(self, seconds: float) -> int:
        return max(1, int(round(seconds * self.fps)))

    def _match(self, t: Track, d) -> float:
        tb = t.last_box
        if not _size_ok(tb, d, self.cfg.max_size_ratio):
            return -1.0
        o = iou(tb, d)
        if o >= self.cfg.assoc_iou:
            return 1.0 + o
        size = max(tb[2] - tb[0], tb[3] - tb[1])
        dist = _center_dist(tb, d)
        if dist <= self.cfg.assoc_center_frac * size:
            return 1.0 - dist / (size * self.cfg.assoc_center_frac + 1e-9)
        return -1.0

    def update(self, frame: int, detections: list[Detection], gray: np.ndarray | None = None) -> None:
        cfg = self.cfg
        dets = [d for d in detections if d[4] >= cfg.det_conf]
        self.stats["detections"] += len(dets)
        active = [t for t in self.tracks if t.active]
        pairs = sorted(((self._match(t, d), ti, di) for ti, t in enumerate(active) for di, d in enumerate(dets)),
                       reverse=True)
        used_t, used_d = set(), set()
        for score, ti, di in pairs:
            if score < 0 or ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            t = active[ti]
            t.add(frame, dets[di][:4], dets[di][4], "det")
            self._refresh_template(t, gray)
        for ti, t in enumerate(active):
            if ti in used_t:
                continue
            if (cfg.template_tracking and gray is not None and t.template is not None
                    and frame - t.last_det_frame <= self._frames(cfg.template_max_s)):
                hit = self._template_search(t, gray)
                if hit is not None:
                    t.add(frame, hit[0], hit[1], "tpl")
                    self.stats["template_updates"] += 1
                    continue
            if frame - t.last_frame > self._frames(cfg.lost_timeout_s):
                t.active = False
                self.stats["tracks_expired"] += 1
        for di, d in enumerate(dets):
            if di not in used_d and d[4] >= cfg.new_track_conf:
                t = Track(self._next)
                self._next += 1
                t.add(frame, d[:4], d[4], "det")
                self._refresh_template(t, gray)
                self.tracks.append(t)
                self.stats["tracks_started"] += 1

    # -- OpenCV template tracking -------------------------------------------------------------
    def _refresh_template(self, t: Track, gray) -> None:
        if gray is None or not self.cfg.template_tracking:
            return
        x1, y1, x2, y2 = (int(round(v)) for v in t.last_box)
        h, w = gray.shape[:2]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 - x1 >= 8 and y2 - y1 >= 8:
            patch = gray[y1:y2, x1:x2]
            if float(patch.std()) > 4.0:  # flat patches match anything
                t.template = patch.copy()

    def _template_search(self, t: Track, gray):
        import cv2

        tpl = t.template
        th, tw = tpl.shape[:2]
        bx = t.last_box
        cx, cy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
        sw, sh = tw * self.cfg.template_search_scale, th * self.cfg.template_search_scale
        h, w = gray.shape[:2]
        x1, y1 = int(max(0, cx - sw / 2)), int(max(0, cy - sh / 2))
        x2, y2 = int(min(w, cx + sw / 2)), int(min(h, cy + sh / 2))
        if x2 - x1 < tw or y2 - y1 < th:
            return None
        res = cv2.matchTemplate(gray[y1:y2, x1:x2], tpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        if not np.isfinite(score) or score < self.cfg.template_score:
            return None
        nx, ny = x1 + loc[0], y1 + loc[1]
        return (nx, ny, nx + tw, ny + th), float(score)


@dataclass
class TargetResult:
    track_ids: list[int]
    obs: dict[int, Observation]
    score: float
    hits: int
    merged_reappearances: int
    candidates: list[dict]
    sites: list[dict] = field(default_factory=list)


def track_summary(t: Track, fps: float) -> dict:
    df = t.det_frames
    return {"track_id": t.track_id, "hits": len(df), "template_frames": len(t.obs) - len(df),
            "first_frame": min(t.obs), "last_frame": max(t.obs),
            "span_s": round((df[-1] - df[0]) / fps, 3) if df else 0.0,
            "score": round(sum(t.obs[f].conf for f in df), 3),
            "median_box": [round(v, 1) for v in t.median_box()]}


def _containment(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    m = min(_area(a), _area(b))
    return ix * iy / m if m > 0 else 0.0


def _min_axis_growth(a, b) -> float:
    """How much bigger the larger box is along its least-grown axis (1.0 = same size on one axis)."""
    wa, ha, wb, hb = a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1]
    if min(wa, ha, wb, hb) <= 0:
        return float("inf")
    return min(max(wa, wb) / min(wa, wb), max(ha, hb) / min(ha, hb))


@dataclass
class Site:
    """One place in the frame where (fragments of) one logo were tracked."""
    site_id: int
    track_ids: list[int]
    box: tuple[float, float, float, float]      # union of member median boxes
    hits: int
    evidence: float                             # summed detector confidence
    first_frame: int
    last_frame: int
    span_s: float
    motion: float                               # det-centre std / box diagonal
    static: bool
    prior: float
    verified: bool
    det_frames: list[int]
    coverage: float | None = None               # filled by presence verification
    presence: object = None                     # np.ndarray[bool] per frame, when verified
    scores: object = None                       # np.ndarray[float] per frame template score
    template_quality: float | None = None       # median template score on detector frames
    vetoed: int = 0

    @property
    def rank_score(self) -> float:
        return self.evidence * self.prior

    def final_score(self, cfg: "TemporalConfig", n_frames: int) -> float:
        cov = self.coverage if self.coverage is not None else (
            (self.last_frame - self.first_frame + 1) / max(1, n_frames))
        return self.rank_score * (1.0 + cfg.verify_coverage_weight * cov)

    def summary(self) -> dict:
        return {"site_id": self.site_id, "track_ids": self.track_ids, "box": [round(v, 1) for v in self.box],
                "hits": self.hits, "evidence": round(self.evidence, 3), "span_s": self.span_s,
                "first_frame": self.first_frame, "last_frame": self.last_frame, "motion": round(self.motion, 4),
                "static": self.static, "prior": round(self.prior, 3), "verified": self.verified,
                "coverage": None if self.coverage is None else round(self.coverage, 4),
                "template_quality": None if self.template_quality is None else round(self.template_quality, 3),
                "vetoed_frames": self.vetoed}


def site_prior(box, frame_size, static: bool, cfg: TemporalConfig) -> float:
    p = cfg.static_bonus if static else 1.0
    if not frame_size:
        return p
    w, h = frame_size
    cx, cy = (box[0] + box[2]) / 2 / w, (box[1] + box[3]) / 2 / h
    if min(cx, 1 - cx, cy, 1 - cy) <= cfg.edge_band:
        p *= cfg.edge_bonus
    elif 0.25 < cx < 0.75 and 0.25 < cy < 0.75:
        p *= cfg.center_penalty
    return p


def group_sites(tracks: list[Track], fps: float, cfg: TemporalConfig,
                frame_size: tuple[int, int] | None = None) -> list[Site]:
    """Union tracks that are the same logo at the same place (fragments, reappearances); rank by evidence x prior."""
    tr = [t for t in tracks if t.det_frames]
    parent = list(range(len(tr)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    meds = [t.median_box() for t in tr]
    for i in range(len(tr)):
        for j in range(i + 1, len(tr)):
            if iou(meds[i], meds[j]) >= cfg.site_merge_iou or (
                    _containment(meds[i], meds[j]) >= cfg.site_merge_containment
                    and _min_axis_growth(meds[i], meds[j]) <= cfg.site_merge_max_grow):
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(tr)):
        groups.setdefault(find(i), []).append(i)
    sites = []
    for members in groups.values():
        mt = [tr[i] for i in members]
        boxes = np.array([meds[i] for i in members])
        box = (float(boxes[:, 0].min()), float(boxes[:, 1].min()), float(boxes[:, 2].max()), float(boxes[:, 3].max()))
        det = sorted({f for t in mt for f in t.det_frames})
        # motion is measured within each track (fragments of one logo have different centres), hit-weighted
        mots, wts = [], []
        for t in mt:
            d = np.array([t.obs[f].box for f in t.det_frames], dtype=np.float64)
            if len(d) < 2:
                continue
            c = np.stack([(d[:, 0] + d[:, 2]) / 2, (d[:, 1] + d[:, 3]) / 2], axis=1)
            mb = np.median(d, axis=0)
            dg = math.hypot(mb[2] - mb[0], mb[3] - mb[1]) or 1.0
            mots.append(float(np.sqrt(c.var(axis=0).sum())) / dg)
            wts.append(len(d))
        motion = float(np.average(mots, weights=wts)) if mots else 0.0
        static = motion <= cfg.static_motion_frac
        evidence = float(sum(t.obs[f].conf for t in mt for f in t.det_frames))
        span = round((det[-1] - det[0]) / fps, 3) if det else 0.0
        verified = len(det) >= cfg.min_hits and span >= cfg.min_duration_s and evidence >= cfg.min_target_score
        sites.append(Site(0, sorted(t.track_id for t in mt), box, len(det), evidence,
                          min(min(t.obs) for t in mt), max(max(t.obs) for t in mt), span, motion, static,
                          site_prior(box, frame_size, static, cfg), verified, det))
    sites.sort(key=lambda s: (s.rank_score, s.hits), reverse=True)
    for k, s in enumerate(sites):
        s.site_id = k
    return sites


def sites_to_verify(sites: list[Site], cfg: TemporalConfig) -> list[Site]:
    if not cfg.verify_presence:
        return []
    return [s for s in sites if s.verified and s.static and s.hits >= cfg.verify_min_site_hits][:cfg.verify_top_k]


def select_target(tracks: list[Track], fps: float, cfg: TemporalConfig, frame_size: tuple[int, int] | None = None,
                  sites: list[Site] | None = None, n_frames: int | None = None) -> TargetResult | None:
    """Temporal verification + one-target selection + reappearance merging.

    Tracks are grouped into sites (same logo, same place); verified sites are ranked by detector evidence x
    static/edge prior x (1 + w * presence coverage). The best site's tracks form the target; a static target's
    boxes are snapped to the site box and extended over frames where presence verification saw the logo.
    Later tracks at a NEW position (no temporal overlap) are merged when allow_position_change is on.
    """
    cands = [track_summary(t, fps) for t in tracks]
    by_id = {t.track_id: t for t in tracks}
    if sites is None:
        sites = group_sites(tracks, fps, cfg, frame_size)
    n_frames = n_frames or (max((max(t.obs) for t in tracks if t.obs), default=0) + 1)
    confirmed = [s for s in sites if s.verified]
    site_of = {tid: s for s in sites for tid in s.track_ids}
    for c in cands:
        s = site_of.get(c["track_id"])
        c["site_id"] = s.site_id if s else None
        c["verified"] = bool(s and s.verified)
    if not confirmed:
        return None
    best_site = max(confirmed, key=lambda s: (s.final_score(cfg, n_frames), s.hits))
    chosen = [by_id[t] for t in best_site.track_ids]
    merged = len(chosen) - 1
    obs: dict[int, Observation] = {}
    for t in chosen:
        for f, o in t.obs.items():
            if f not in obs or (o.source == "det" and obs[f].source != "det"):
                obs[f] = o
    if (cfg.verify_veto and best_site.presence is not None and best_site.template_quality is not None
            and best_site.template_quality >= cfg.verify_veto_min_quality and obs):
        pres = best_site.presence
        gap = max(1, int(round(cfg.max_gap_s * fps)))
        frames = sorted(obs)
        clusters, cur = [], [frames[0]]
        for f in frames[1:]:
            if f - cur[-1] > gap:
                clusters.append(cur)
                cur = [f]
            else:
                cur.append(f)
        clusters.append(cur)
        bad = [c for c in clusters if float(np.mean([bool(pres[f]) if f < len(pres) else False
                                                     for f in range(c[0], c[-1] + 1)])) < cfg.verify_veto_presence]
        n_det = sum(1 for o in obs.values() if o.source == "det")
        bad_frames = {f for c in bad for f in c}
        bad_det = sum(1 for f in bad_frames if obs[f].source == "det")
        if n_det and bad_det <= cfg.verify_veto_max_frac * n_det:
            obs = {f: o for f, o in obs.items() if f not in bad_frames}
            best_site.vetoed = len(bad_frames)
    if best_site.static:
        obs = {f: Observation(best_site.box, o.conf, o.source) for f, o in obs.items()}
        if best_site.presence is not None:
            for f in np.flatnonzero(best_site.presence):
                obs.setdefault(int(f), Observation(best_site.box, 1.0, "verify"))
    if cfg.reacquire and cfg.allow_position_change:
        ref_box = best_site.box
        for s in sorted(confirmed, key=lambda s: s.first_frame):
            if (s is best_site or s.hits < cfg.reacquire_min_hits or not s.static
                    or s.evidence < cfg.reacquire_min_evidence_frac * best_site.evidence):
                continue
            frames = {f for tid in s.track_ids for f in by_id[tid].obs}
            if len(frames & set(obs)) > cfg.max_overlap_frames:
                continue  # visible at the same time as the target => a different object
            if not _size_ok(s.box, ref_box, cfg.reacquire_size_ratio):
                continue
            for tid in s.track_ids:
                t = by_id[tid]
                chosen.append(t)
                for f, o in t.obs.items():
                    obs.setdefault(f, Observation(s.box, o.conf, o.source) if s.static else o)
            merged += 1
            for c in cands:
                if c["track_id"] in s.track_ids:
                    c["merged_into_target"] = True
    target_ids = {t.track_id for t in chosen}
    for c in cands:
        c["is_target"] = c["track_id"] in best_site.track_ids
    res = TargetResult(sorted(target_ids), obs, round(best_site.final_score(cfg, n_frames), 3),
                       sum(1 for o in obs.values() if o.source == "det"), merged, cands)
    res.sites = [s.summary() | {"final_score": round(s.final_score(cfg, n_frames), 3),
                                "is_target": s is best_site} for s in sites[:20]]
    return res


def _rolling_median(arr: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(arr) < 3:
        return arr
    k = window // 2
    out = np.empty_like(arr)
    for i in range(len(arr)):
        out[i] = np.median(arr[max(0, i - k): i + k + 1], axis=0)
    return out


def build_timeline(obs: dict[int, Observation], n_frames: int, fps: float, frame_size: tuple[int, int],
                   cfg: TemporalConfig) -> tuple[list[tuple[int, int, int, int] | None], list[tuple[int, int]]]:
    """Per-frame mask boxes (or None) and the visible segments [(start, end_inclusive)]."""
    width, height = frame_size
    boxes: list[tuple[int, int, int, int] | None] = [None] * n_frames
    if not obs:
        return boxes, []
    frames = sorted(f for f in obs if 0 <= f < n_frames)
    max_gap = max(1, int(round(cfg.max_gap_s * fps)))
    segments, cur = [], [frames[0]]
    for f in frames[1:]:
        if f - cur[-1] > max_gap:
            segments.append(cur)
            cur = [f]
        else:
            cur.append(f)
    segments.append(cur)
    pre, post = int(round(cfg.pre_pad_s * fps)), int(round(cfg.post_pad_s * fps))
    spans = []
    for seg in segments:
        arr = np.array([obs[f].box for f in seg], dtype=np.float64)
        arr = _rolling_median(arr, cfg.smooth_window)
        med = np.median(arr, axis=0)
        for i in range(len(arr)):
            if iou(arr[i], med) >= cfg.static_iou:
                arr[i] = med
        start, end = max(0, seg[0] - pre), min(n_frames - 1, seg[-1] + post)
        fidx = np.arange(start, end + 1)
        interp = np.stack([np.interp(fidx, seg, arr[:, k]) for k in range(4)], axis=1)  # holds edges outside
        for f, b in zip(fidx, interp):
            w, h = b[2] - b[0], b[3] - b[1]
            px, py = w * cfg.box_pad_frac + cfg.box_pad_px, h * cfg.box_pad_frac + cfg.box_pad_px
            x1, y1 = max(0, int(math.floor(b[0] - px))), max(0, int(math.floor(b[1] - py)))
            x2, y2 = min(width, int(math.ceil(b[2] + px))), min(height, int(math.ceil(b[3] + py)))
            if x2 > x1 and y2 > y1:
                boxes[f] = (x1, y1, x2, y2)
        spans.append((int(start), int(end)))
    # merge overlapping spans for reporting
    merged: list[tuple[int, int]] = []
    for s in sorted(spans):
        if merged and s[0] <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], s[1]))
        else:
            merged.append(s)
    return boxes, merged
