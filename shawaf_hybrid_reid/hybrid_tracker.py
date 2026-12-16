"""
hybrid_tracker.py - ShawafHybrid: a motion-only multi-object tracker for crowded pedestrian scenes.

Design (see DESIGN.md for the reasoning):
  * Core = CAT (Crowd-Aware Tracker), re-implemented as a fully vectorised "struct of arrays":
      - constant-velocity Kalman filter on (cx, cy, w, h) with diagonal noise and adaptive Q/R  (CAT)
      - crowd-aware process / measurement noise (CAKF)                                          (CAT)
      - expanded IoU (EIoU), boxes grown by the track's own uncertainty                         (CAT)
      - similarity = EIoU + conf*EIoU + Mahalanobis-softmax, one Hungarian pass                 (CAT)
      - detection-confidence-based gating (DCBA) and crowd-aware track creation (CATC)          (CAT)
      - KF-uncertainty tracklet confidence and long track memory (max_age 75)                   (CAT)
    With every option below switched off, the output equals the official CAT code frame for frame
    (verified by test_equivalence.py).
  * Optional parts, each one switch, each to be accepted only if it raises first-half HOTA:
      - hmiou        height-modulated IoU                                       (TrackTrack)
      - conf_cost    confidence-projection cost                                 (TrackTrack)
      - recover_del  second chance for just-missed tracks on boxes that NMS 0.7 removed
                     but NMS 0.95 kept ("deleted detections")                   (TrackTrack)
      - cmc_full     camera motion also applied to velocity and covariance      (BoT-SORT / TrackTrack)
      - gate_first   gate before the Hungarian step instead of after            (ByteTrack / BoT-SORT)
  * FastCMC: a lighter sparse-optical-flow camera-motion estimator (points tracked across frames,
    people masked out, 1/4 resolution) to replace BoT-SORT's per-frame re-detection.
  * Appearance (ReID) parts, all off by default, aimed at ID switches (features: reid_embedder.py):
      - app_w        appearance similarity added to the motion similarity of ambiguous pairs
      - app_veto     a (detection, track) pair whose appearance similarity is below this value cannot be matched:
                     two different-looking people cannot swap IDs at a crossing, and a new person appearing where
                     a lost one was predicted cannot inherit its ID
      - relink       a detection that would start a new track is first compared with lost tracks (appearance +
                     a distance gate that widens with the time lost), so people keep their ID after an occlusion
      - lazy         features are requested only for detections whose matching is in doubt (two or more plausible
                     tracks, a track with two or more plausible detections, a track lost for >= 1 frame, a would-be
                     new track) plus a periodic refresh of each track's appearance, instead of every box
      - stitch_tracks  offline: joins tracklets of the same person across longer gaps after the run

Inputs per frame:  dets (N, 5) float [x1, y1, x2, y2, score] after score filter + NMS,
                   H (2, 3) warp previous->current frame (or None), optional deleted detections,
                   optional emb: callable idx -> (len(idx), D) L2-normalised features of dets[idx]
                   (NaN rows = not available), or a (N, D) array.
Output per frame:  (M, 6) [id, x1, y1, w, h, tracklet_confidence].
Dependencies: numpy, scipy (lap is used when installed, as in CAT). OpenCV only for FastCMC.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

F32 = np.float32
_MHD_LIMIT = 13.2767  # chi2 99% quantile, 4 dof (CAT)


# ----------------------------------------------------------------------------------------------------------------------
# small vectorised helpers
# ----------------------------------------------------------------------------------------------------------------------
def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between x1y1x2y2 boxes (same formula as CAT/SORT iou_batch, +1e-5 in the denominator)."""
    a = a[:, None, :]
    b = b[None, :, :]
    w = np.maximum(0.0, np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]))
    h = np.maximum(0.0, np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]))
    inter = w * h
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / (area_a + area_b - inter + 1e-5)


def max_offdiag_iou(boxes: np.ndarray) -> np.ndarray:
    """For each box, the highest IoU with any *other* box in the same set (crowding measure)."""
    if len(boxes) == 0:
        return np.zeros(0)
    return (iou_matrix(boxes, boxes) - np.eye(len(boxes))).max(axis=1)


def eiou_matrix(d: np.ndarray, t: np.ndarray, sw: np.ndarray, sh: np.ndarray) -> np.ndarray:
    """Expanded IoU (CAT): both boxes grow by the track's uncertainty factor (sw, sh) before the IoU."""
    d = d[:, None, :]
    t = t[None, :, :]
    dw1 = (d[..., 2] - d[..., 0]) * (sw - 1) * 0.5
    dh1 = (d[..., 3] - d[..., 1]) * (sh - 1) * 0.5
    dw2 = (t[..., 2] - t[..., 0]) * (sw - 1) * 0.5
    dh2 = (t[..., 3] - t[..., 1]) * (sh - 1) * 0.5
    ax1, ay1, ax2, ay2 = d[..., 0] - dw1, d[..., 1] - dh1, d[..., 2] + dw1, d[..., 3] + dh1
    bx1, by1, bx2, by2 = t[..., 0] - dw2, t[..., 1] - dh2, t[..., 2] + dw2, t[..., 3] + dh2
    w = np.maximum(0.0, np.minimum(ax2, bx2) - np.maximum(ax1, bx1))
    h = np.maximum(0.0, np.minimum(ay2, by2) - np.maximum(ay1, by1))
    inter = w * h
    return inter / ((ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter)


def height_overlap(d: np.ndarray, t: np.ndarray) -> np.ndarray:
    """TrackTrack's height-IoU factor: vertical overlap / vertical union, clipped to [0, 1].
    People at different depths overlap in x but rarely in their full vertical extent."""
    num = np.minimum(d[:, None, 3], t[None, :, 3]) - np.maximum(d[:, None, 1], t[None, :, 1])
    den = np.maximum(d[:, None, 3], t[None, :, 3]) - np.minimum(d[:, None, 1], t[None, :, 1])
    return np.clip(num / np.maximum(den, 1e-6), 0.0, 1.0)


def xyxy_to_xywh(b: np.ndarray) -> np.ndarray:
    w = b[:, 2] - b[:, 0]
    h = b[:, 3] - b[:, 1]
    return np.stack((b[:, 0] + 0.5 * w, b[:, 1] + 0.5 * h, w, h), axis=1)


def xywh_to_xyxy(b: np.ndarray) -> np.ndarray:
    return np.stack((b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2), axis=1)


def mahalanobis_softmax(d2: np.ndarray) -> np.ndarray:
    """CAT's Mahalanobis similarity: clip at the 99% chi2 limit, softmax over detections per track."""
    mask = d2 > _MHD_LIMIT
    m = _MHD_LIMIT - np.minimum(d2, _MHD_LIMIT)
    e = np.exp(m)
    s = e / e.sum(0, keepdims=True)
    s[mask] = 0
    return s


def hungarian_max(S: np.ndarray) -> np.ndarray:
    """Maximum-similarity assignment, returns (K, 2) [row, col]. Uses lap (as CAT does) when available."""
    if S.size == 0:
        return np.empty((0, 2), dtype=int)
    try:
        import lap
        _, x, _ = lap.lapjv(-S, extend_cost=True)
        r = np.nonzero(x >= 0)[0]
        return np.stack([r, x[r]], axis=1).astype(int)
    except ImportError:
        from scipy.optimize import linear_sum_assignment
        r, c = linear_sum_assignment(-S)
        return np.stack([r, c], axis=1).astype(int)


# ----------------------------------------------------------------------------------------------------------------------
# tracker
# ----------------------------------------------------------------------------------------------------------------------
class HybridTracker:
    """All tracks live in parallel arrays (no per-track Python objects), so every step is a few numpy calls."""

    _next_id = 0  # global id counter (reset with HybridTracker.reset_ids())

    def __init__(self, img_w: int, img_h: int,
                 # ---- CAT core (paper MOT17 defaults; dataset values come from the adapter) ----
                 tc_threshold: float = 0.25, match_scale: float = 0.55, iou_threshold: float = 0.2,
                 max_age: int = 75, max_out_frames: int = 10, lambda_iou: float = 0.5, lambda_mhd: float = 0.5,
                 alpha: float = 0.3, out_gate: float = 0.25,
                 # ---- optional parts (all off = official CAT behaviour) ----
                 hmiou: bool = False, conf_cost: float = 0.0, cmc_full: bool = False, gate_first: bool = False,
                 recover_del: bool = False, recover_iou: float = 0.5, recover_score: float = 0.3,
                 # ---- appearance parts (all off = motion-only ShawafHybrid) ----
                 reid: bool = False, app_w: float = 0.0, app_center: float = 0.5, app_veto: float = -1.0,
                 relink: bool = False, relink_sim: float = 0.6, relink_radius: float = 2.0,
                 relink_growth: float = 0.05, emb_alpha: float = 0.9, emb_min_score: float = 0.6,
                 emb_max_crowd: float = 0.4, emb_every: int = 1, lazy: bool = True, ambig_margin: float = 0.15,
                 emb_dim: int = 512, prefetch: bool = True,
                 strict: bool = False, **_ignored):
        # strict=True repeats one IoU in float64 exactly as CAT does (bit-level equivalence tests only)
        self.strict = strict
        self.W, self.H = img_w, img_h
        self.tc, self.ms, self.thr = tc_threshold, match_scale, iou_threshold
        self.max_age, self.max_out = max_age, max_out_frames
        self.l_iou, self.l_mhd, self.alpha, self.out_gate = lambda_iou, lambda_mhd, alpha, out_gate
        self.hmiou, self.conf_cost, self.cmc_full, self.gate_first = hmiou, conf_cost, cmc_full, gate_first
        self.recover_del, self.recover_iou, self.recover_score = recover_del, recover_iou, recover_score
        self.frame = 0
        # state: X (n,8) [cx,cy,w,h,vcx,vcy,vw,vh], P (n,8) diagonal covariance, PXV (n,4) position-velocity
        # cross covariance, Q (n,8) / R (n,4) adaptive noise, tsu = frames since update, scores for conf_cost
        self.X = np.zeros((0, 8), F32)
        self.P = np.zeros((0, 8), F32)
        self.PXV = np.zeros((0, 4), F32)
        self.Q = np.zeros((0, 8), F32)
        self.R = np.zeros((0, 4), F32)
        self.ids = np.zeros(0, np.int64)
        self.tsu = np.zeros(0, np.int64)
        self.s_last = np.zeros(0, F32)
        self.s_prev = np.zeros(0, F32)
        # appearance state: EMA feature per track, whether it exists, frame of its last refresh,
        # and an identity gallery (sum of clean features per id) for offline stitching
        self.reid = bool(reid)
        self.app_w, self.app_center, self.app_veto = app_w, app_center, app_veto
        self.relink, self.relink_sim, self.relink_radius, self.relink_growth = relink, relink_sim, relink_radius, relink_growth
        self.emb_alpha, self.emb_min_score, self.emb_max_crowd = emb_alpha, emb_min_score, emb_max_crowd
        self.emb_every, self.lazy, self.ambig_margin, self.D = max(1, int(emb_every)), lazy, ambig_margin, emb_dim
        self.prefetch = prefetch
        self.E = np.zeros((0, emb_dim), F32)
        self.has_e = np.zeros(0, bool)
        self.e_frame = np.zeros(0, np.int64)
        self.gallery = {}                     # id -> [feature sum (D,), count]
        self.stats = dict(frames=0, dets=0, emb_requested=0, emb_used=0, relinked=0, vetoed=0, emb_calls=0)
        self._emb_fn = None

    @classmethod
    def reset_ids(cls):
        cls._next_id = 0

    # ---------------------------------------------------------------- camera motion
    def _apply_cmc(self, H: np.ndarray):
        """CAT: warp the two box corners with the 2x3 affine H. cmc_full also rotates/scales velocity + covariance."""
        b = xywh_to_xyxy(self.X[:, :4].astype(np.float64))
        T = np.vstack((H, [0, 0, 1])).T
        one = np.ones((len(b), 1))
        p1 = np.dot(np.hstack((b[:, :2], one)), T)[:, :2]
        p2 = np.dot(np.hstack((b[:, 2:4], one)), T)[:, :2]
        self.X[:, :4] = xyxy_to_xywh(np.hstack((p1, p2)))
        if self.cmc_full:
            A = H[:, :2]
            s = float(np.sqrt(abs(np.linalg.det(A))))
            self.X[:, 4:6] = self.X[:, 4:6] @ A.T
            self.X[:, 6:8] *= s
            self.P *= s * s
            self.PXV *= s * s

    # ---------------------------------------------------------------- main step
    def update(self, dets: np.ndarray, H: Optional[np.ndarray] = None,
               dets_del: Optional[np.ndarray] = None, emb=None) -> np.ndarray:
        dets = np.asarray(dets, F32).reshape(-1, 5)
        valid = dets[:, 4] > 0.0
        if not valid.all():
            dets = dets[valid]
            if emb is not None:                      # keep feature rows aligned with the surviving detections
                vi = np.nonzero(valid)[0]
                emb = (lambda f: (lambda idx: f(vi[idx])))(emb) if callable(emb) else np.asarray(emb)[vi]
        self.frame += 1
        n, m = len(self.ids), len(dets)
        use_app = self.reid and emb is not None and m > 0
        if use_app:
            self._begin_frame_features(emb, m)
        self.stats['frames'] += 1
        self.stats['dets'] += m

        if n and H is not None:
            self._apply_cmc(np.asarray(H, np.float64))

        # ---- 1. predict (CAT batch_predict, diagonal-noise form) ----
        if n:
            self.P[:, :4] += self.P[:, 4:] + 2 * self.PXV
            self.PXV += self.P[:, 4:]
            self.X[:, :4] += self.X[:, 4:]
            trk_box = xywh_to_xyxy(self.X[:, :4])
            trk_crowd = max_offdiag_iou(trk_box)                          # crowding of each track
            crowd_q = max_offdiag_iou(xywh_to_xyxy(self.X[:, :4].astype(np.float64))) if self.strict else trk_crowd
            self.P += (1 + crowd_q)[:, None] * self.Q                    # CAKF: more process noise in crowds
            sq = np.sqrt(self.P[:, :4])
            sw = np.minimum(1 + 2 * (sq[:, 0] + sq[:, 2]) / self.X[:, 2], 4)  # EIoU expansion from uncertainty
            sh = np.minimum(1 + 2 * (sq[:, 1] + sq[:, 3]) / self.X[:, 3], 4)
            sdx, sdy = sq[:, 0] / self.X[:, 2], sq[:, 1] / self.X[:, 3]
            trk_conf = np.clip(1 - np.maximum(sdx, sdy), 0, 1)            # KF-based tracklet confidence
            self.tsu += 1
        else:
            trk_box = np.zeros((0, 4), F32)
            trk_crowd = np.zeros(0)

        det_crowd = max_offdiag_iou(dets[:, :4]) if m else np.zeros(0)
        matched = np.empty((0, 2), dtype=int)
        if use_app and self.prefetch and not n:
            self._prefetch(dets, det_crowd, None, None)
        iou_max = np.zeros(m)

        # ---- 2. similarity + one Hungarian pass ----
        if n and m:
            iou_max = iou_matrix(dets[:, :4], trk_box).max(axis=1)
            e = eiou_matrix(dets[:, :4], trk_box, sw, sh)
            if self.hmiou:
                e = e * height_overlap(dets[:, :4], trk_box).astype(F32)
            z = xyxy_to_xywh(dets[:, :4])
            d2 = (((z[:, None, :] - self.X[None, :, :4]) ** 2) * np.reciprocal(self.P[None, :, :4] * 5)).sum(axis=2)
            conf = dets[:, 4:5] * trk_conf[None, :]
            wi, wm = F32(self.l_iou), F32(self.l_mhd)
            S = e * F32(1)
            S += wi * (conf * e)
            S += wm * mahalanobis_softmax(d2)
            S /= F32(1) + wi + wm
            if self.conf_cost > 0:
                proj = np.clip(2 * self.s_last - self.s_prev, 0, 1)
                S = S - self.conf_cost * np.abs(proj[None, :] - dets[:, 4:5])
            gate = self.thr + self.ms * (1 - dets[:, 4:5])                # DCBA: weak boxes need more similarity
            if use_app and self.prefetch:
                self._prefetch(dets, det_crowd, S, gate)
            if use_app and (self.app_w > 0 or self.app_veto > -1) and self.has_e.any():
                S = self._appearance_term(S, gate)
            if self.gate_first:
                S = np.where(S >= gate, S, -1e3).astype(F32)
            pairs = hungarian_max(S)
            if len(pairs):
                ok = S[pairs[:, 0], pairs[:, 1]] >= gate[pairs[:, 0], 0]
                matched = pairs[ok]

        # ---- 3. Kalman update of matched tracks (CAKF measurement noise) ----
        if len(matched):
            self._kf_update(matched[:, 1], xyxy_to_xywh(dets[matched[:, 0], :4]), dets[matched[:, 0], 4],
                            np.maximum(det_crowd[matched[:, 0]], trk_crowd[matched[:, 1]]))
            if use_app:
                self._refresh_appearance(matched[:, 0], matched[:, 1], dets, det_crowd)

        # ---- 3b. (optional) second chance on NMS-deleted boxes for tracks that were matched last frame ----
        if self.recover_del and n and dets_del is not None and len(dets_del):
            self._recover(np.asarray(dets_del, F32).reshape(-1, 5), matched, trk_box, trk_crowd, sw, sh)

        # ---- 4. new tracks (CATC: crowded boxes need a higher score) ----
        if m:
            new = np.ones(m, bool)
            new[matched[:, 0]] = False
            new &= dets[:, 4] >= self.tc
            new &= dets[:, 4] >= self.tc + (iou_max + det_crowd) / 2
            if use_app and self.relink and new.any() and n:
                new = self._relink(np.nonzero(new)[0], dets, det_crowd, matched, n)
            if new.any():
                k0 = len(self.ids)
                self._spawn(dets[new])
                if use_app:                                               # first appearance of the new tracks
                    di = np.nonzero(new)[0]
                    self._refresh_appearance(di, np.arange(k0, k0 + len(di)), dets, det_crowd)

        # ---- 5. delete lost / out-of-scene / degenerate tracks ----
        if len(self.ids):
            cx, cy = self.X[:, 0], self.X[:, 1]
            out = (cx > self.W) | (cx < 0) | (cy > self.H) | (cy < 0)
            dead = (self.tsu > self.max_age) | ((self.tsu >= self.max_out) & out) | (self.X[:, 2] * self.X[:, 3] <= 0)
            if dead.any():
                self._keep(~dead)

        # ---- 6. output tracks whose confidence passes the gate ----
        if not len(self.ids):
            return np.zeros((0, 6))
        conf = np.clip(1 - np.maximum(np.sqrt(self.P[:, 0]) / self.X[:, 2], np.sqrt(self.P[:, 1]) / self.X[:, 3]), 0, 1)
        show = conf >= self.out_gate * (self.tsu + 1)
        b = xywh_to_xyxy(self.X[show, :4])
        return np.column_stack([self.ids[show], b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1], conf[show]])

    # ---------------------------------------------------------------- pieces
    def _kf_update(self, ti, z, score, crowd):
        """CAT batch_trk_update (diagonal form) + adaptive R/Q, vectorised over the matched tracks."""
        x, P, pxv = self.X[ti].copy(), self.P[ti].copy(), self.PXV[ti].copy()
        R, Q = self.R[ti], self.Q[ti]
        z = z.astype(F32)
        cR = (1 - score.astype(F32)) + crowd                              # weak or crowded boxes are trusted less
        Pp = P[:, :4].copy()
        innov = z - x[:, :4]
        inv = np.reciprocal(cR[:, None] * R + Pp)
        kg1, kg2 = Pp * inv, pxv * inv
        K = np.hstack((kg1, kg2))
        x += K * np.tile(innov, 2)
        pxv_upd = -kg2 * Pp
        P[:, :4] -= kg1 * P[:, :4]
        P[:, 4:] -= kg2 * pxv
        pxv += pxv_upd
        residual = z - x[:, :4]
        a = self.alpha
        self.R[ti] = a * R + (1 - a) * (residual ** 2 + Pp)
        self.Q[ti] = a * Q + (1 - a) * (K * np.tile(innov, 2)) ** 2
        self.X[ti], self.P[ti], self.PXV[ti] = x, P, pxv
        self.tsu[ti] = 0
        self.s_prev[ti] = self.s_last[ti]
        self.s_last[ti] = score

    def _recover(self, dd, matched, trk_box, trk_crowd, sw, sh):
        cand = np.where(self.tsu[:len(trk_box)] == 1)[0]               # missed only this frame
        cand = np.setdiff1d(cand, matched[:, 1])
        dd = dd[dd[:, 4] >= self.recover_score]
        if not len(cand) or not len(dd):
            return
        S = eiou_matrix(dd[:, :4], trk_box[cand], sw[cand], sh[cand])
        pairs = hungarian_max(S)
        if not len(pairs):
            return
        pairs = pairs[S[pairs[:, 0], pairs[:, 1]] >= self.recover_iou]
        if len(pairs):
            ti = cand[pairs[:, 1]]
            dc = max_offdiag_iou(dd[:, :4])[pairs[:, 0]]
            self._kf_update(ti, xyxy_to_xywh(dd[pairs[:, 0], :4]), dd[pairs[:, 0], 4],
                            np.maximum(dc, trk_crowd[ti]))

    def _spawn(self, d):
        k = len(d)
        z = xyxy_to_xywh(d[:, :4]).astype(F32)
        h = z[:, 3:4]                                                      # CAT HeightRelativeNoise
        h64 = h.astype(np.float64)
        P = np.hstack((np.repeat(np.square(F32(5 * (1. / 20)) * h), 4, 1),
                       np.repeat(np.square(F32(50 * (1. / 80)) * h), 4, 1))).astype(F32)
        sp, sv = np.square((1. / 20 * h64).astype(F32)), np.square((1. / 80 * h64).astype(F32))
        Q = np.hstack((np.repeat(sp, 4, 1), np.repeat(sv, 4, 1)))
        R = np.repeat(sp, 4, 1)
        X = np.hstack((z, np.zeros((k, 4), F32)))
        ids = np.arange(HybridTracker._next_id + 1, HybridTracker._next_id + 1 + k)
        HybridTracker._next_id += k
        self.X = np.vstack((self.X, X)); self.P = np.vstack((self.P, P)); self.Q = np.vstack((self.Q, Q))
        self.R = np.vstack((self.R, R)); self.PXV = np.vstack((self.PXV, np.zeros((k, 4), F32)))
        self.ids = np.concatenate((self.ids, ids)); self.tsu = np.concatenate((self.tsu, np.zeros(k, np.int64)))
        self.s_last = np.concatenate((self.s_last, d[:, 4])); self.s_prev = np.concatenate((self.s_prev, d[:, 4]))
        self.E = np.vstack((self.E, np.zeros((k, self.D), F32)))
        self.has_e = np.concatenate((self.has_e, np.zeros(k, bool)))
        self.e_frame = np.concatenate((self.e_frame, np.zeros(k, np.int64)))

    def _keep(self, k):
        for a in ('X', 'P', 'PXV', 'Q', 'R', 'ids', 'tsu', 's_last', 's_prev', 'E', 'has_e', 'e_frame'):
            setattr(self, a, getattr(self, a)[k])

    # ---------------------------------------------------------------- appearance
    def _begin_frame_features(self, emb, m):
        """Per-frame feature memo: each detection's feature is requested at most once per frame."""
        self._fe = np.full((m, self.D), np.nan, F32)
        self._fe_done = np.zeros(m, bool)
        self._emb_fn = emb if callable(emb) else (lambda idx, a=np.asarray(emb, F32): a[idx])

    def _feat(self, idx):
        """Features of dets[idx] (rows of NaN where the provider has none)."""
        idx = np.asarray(idx, int)
        todo = idx[~self._fe_done[idx]]
        if len(todo):
            todo = np.unique(todo)
            f = np.asarray(self._emb_fn(todo), F32).reshape(len(todo), -1)
            self.stats['emb_calls'] += 1
            if f.shape[1] != self.D:                        # feature size fixed by the first features seen
                if self.has_e.any() or self._fe_done.any():
                    raise ValueError(f'feature size changed from {self.D} to {f.shape[1]}')
                self.D = f.shape[1]
                self.E = np.zeros((len(self.ids), self.D), F32)
                self._fe = np.full((len(self._fe), self.D), np.nan, F32)
            self._fe[todo] = f
            self._fe_done[todo] = True
            self.stats['emb_requested'] += len(todo)
        return self._fe[idx]

    def _prefetch(self, dets, det_crowd, S, gate):
        """One feature request per frame: the union of every detection this frame may need (ambiguous pairs,
        appearance refresh of due tracks, relink / new-track candidates). Decisions are unchanged: only the
        timing of the requests moves, so the result equals the per-step requests (a rare miss is fetched later)."""
        m = len(dets)
        clean = (dets[:, 4] >= self.emb_min_score) & (det_crowd <= self.emb_max_crowd)
        newish = dets[:, 4] >= self.tc
        if S is None:                                                        # no tracks: new tracks only
            need = newish & clean
        else:
            margin = max(self.ambig_margin, 0.5 * self.app_w)
            C = S >= gate - margin                                           # pairs that may end up matched
            due = ~self.has_e | (self.frame - self.e_frame >= self.emb_every)
            best = S.argmax(1)                                               # the track each box will most likely get
            need = C[np.arange(m), best] & due[best] & clean                 # refresh of due tracks
            if (self.app_w > 0 or self.app_veto > -1) and self.has_e.any():
                Ca = (S >= gate - self.ambig_margin) & self.has_e[None, :]
                if self.lazy:
                    crowded_trk = Ca.sum(0) >= 2
                    stale_trk = self.tsu >= 2
                    need |= (Ca.sum(1) >= 2) | (Ca & (crowded_trk | stale_trk)[None, :]).any(1)
                else:
                    need |= True
            free = ~C.any(1)                                                 # likely unmatched -> may start a track
            need |= newish & free & (clean | (self.relink and self.has_e.any()))
        idx = np.nonzero(need)[0]
        if len(idx):
            self._feat(idx)

    def _appearance_term(self, S, gate):
        """Adds app_w * (similarity - app_center) and applies the veto, on the pairs that need it."""
        m, n = S.shape
        tr = self.has_e
        if self.lazy:
            C = (S >= gate - self.ambig_margin) & tr[None, :]               # plausible pairs
            if not C.any():
                return S
            crowded_trk = C.sum(0) >= 2
            stale_trk = self.tsu >= 2                                        # lost for >= 1 frame before this one
            need = (C.sum(1) >= 2) | (C & (crowded_trk | stale_trk)[None, :]).any(1)
            di = np.nonzero(need)[0]
        else:
            di = np.arange(m)
        if not len(di):
            return S
        f = self._feat(di)
        ok = ~np.isnan(f[:, 0])
        di, f = di[ok], f[ok]
        ti = np.nonzero(tr)[0]
        if not len(di) or not len(ti):
            return S
        A = f @ self.E[ti].T                                                 # cosine similarity
        self.stats['emb_used'] += len(di)
        sub = S[np.ix_(di, ti)]
        if self.app_w > 0:
            sub = sub + F32(self.app_w) * (A - F32(self.app_center))
        if self.app_veto > -1:
            v = A < self.app_veto
            self.stats['vetoed'] += int((v & (sub >= gate[di])).sum())
            sub = np.where(v, F32(-1e3), sub)
        S = S.copy()
        S[np.ix_(di, ti)] = sub.astype(F32)
        return S

    def _refresh_appearance(self, di, ti, dets, det_crowd):
        """EMA update of track features from clean detections (confident, not overlapped); a track's feature is
        refreshed at most every emb_every frames, but always when it has none yet."""
        di, ti = np.asarray(di, int), np.asarray(ti, int)
        clean = (dets[di, 4] >= self.emb_min_score) & (det_crowd[di] <= self.emb_max_crowd)
        due = ~self.has_e[ti] | (self.frame - self.e_frame[ti] >= self.emb_every)
        sel = clean & due
        if not sel.any():
            return
        di, ti = di[sel], ti[sel]
        f = self._feat(di)
        ok = ~np.isnan(f[:, 0])
        di, ti, f = di[ok], ti[ok], f[ok]
        if not len(ti):
            return
        a = np.where(self.has_e[ti], F32(self.emb_alpha), F32(0))[:, None]
        e = a * self.E[ti] + (1 - a) * f
        e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-6)
        self.E[ti], self.has_e[ti], self.e_frame[ti] = e, True, self.frame
        for tid, v in zip(self.ids[ti], f):
            g = self.gallery.get(int(tid))
            if g is None:
                self.gallery[int(tid)] = [v.astype(np.float64), 1]
            else:
                g[0] += v; g[1] += 1

    def _relink(self, cand, dets, det_crowd, matched, n_old):
        """Before a detection starts a new track, try lost tracks of the same person: appearance similarity >=
        relink_sim and centre distance <= (relink_radius + relink_growth * frames lost) track heights."""
        new = np.zeros(len(dets), bool)
        new[cand] = True
        lost = np.ones(n_old, bool)
        lost[matched[:, 1]] = False
        lost &= self.has_e[:n_old] & (self.tsu[:n_old] >= 1)
        lt = np.nonzero(lost)[0]
        if not len(lt):
            return new
        f = self._feat(cand)
        ok = ~np.isnan(f[:, 0])
        cand, f = cand[ok], f[ok]
        if not len(cand):
            return new
        A = f @ self.E[lt].T
        z = xyxy_to_xywh(dets[cand, :4])
        X = self.X[lt]
        dist = np.hypot(z[:, None, 0] - X[None, :, 0], z[:, None, 1] - X[None, :, 1]) / np.maximum(X[None, :, 3], 1)
        radius = self.relink_radius + self.relink_growth * self.tsu[lt][None, :]
        ratio = z[:, None, 3] / np.maximum(X[None, :, 3], 1)
        okp = (A >= self.relink_sim) & (dist <= radius) & (ratio > 0.5) & (ratio < 2.0)
        if not okp.any():
            return new
        pairs = hungarian_max(np.where(okp, A, F32(-1e3)).astype(F32))
        pairs = pairs[okp[pairs[:, 0], pairs[:, 1]]] if len(pairs) else pairs
        if not len(pairs):
            return new
        di, ti = cand[pairs[:, 0]], lt[pairs[:, 1]]
        long_lost = self.tsu[ti] > 5
        self._kf_update(ti, z[pairs[:, 0]], dets[di, 4], det_crowd[di])
        self.X[ti[long_lost], 4:] = 0                                        # stale velocity after a long gap
        self._refresh_appearance(di, ti, dets, det_crowd)
        new[di] = False
        self.stats['relinked'] += len(di)
        return new


# ----------------------------------------------------------------------------------------------------------------------
# helper for recover_del: boxes that the strict NMS removed but the loose NMS kept (TrackTrack)
# ----------------------------------------------------------------------------------------------------------------------
def deleted_detections(dets: np.ndarray, dets_loose: np.ndarray, same_iou: float = 0.97) -> np.ndarray:
    if len(dets_loose) == 0:
        return dets_loose
    if len(dets) == 0:
        return dets_loose
    return dets_loose[iou_matrix(dets[:, :4], dets_loose[:, :4]).max(axis=0) < same_iou]


# ----------------------------------------------------------------------------------------------------------------------
# offline: join tracklets of the same person (appearance + space-time gate)
# ----------------------------------------------------------------------------------------------------------------------
def stitch_tracks(rows: np.ndarray, gallery: dict, max_gap: int = 60, min_sim: float = 0.7,
                  radius: float = 1.0, growth: float = 0.05, min_feats: int = 3) -> Tuple[np.ndarray, int]:
    """rows: (K, 7) [frame, id, x, y, w, h, score]. A tracklet B is joined to an earlier tracklet A when B starts
    1..max_gap frames after A ends, their mean appearance similarity is >= min_sim, B's first box centre is within
    (radius + growth * gap) of A's last box heights, and both have >= min_feats clean features. Links are chosen
    by one maximum-similarity assignment (each tracklet has at most one successor and one predecessor), then
    chains are relabelled with their first id. Returns (rows, number of links)."""
    if len(rows) == 0 or not gallery:
        return rows, 0
    ids = np.unique(rows[:, 1]).astype(int)
    info = {}
    for tid in ids:
        g = gallery.get(int(tid))
        if g is None or g[1] < min_feats:
            continue
        r = rows[rows[:, 1] == tid]
        r = r[np.argsort(r[:, 0])]
        v = g[0] / max(np.linalg.norm(g[0]), 1e-9)
        info[int(tid)] = (r[0, 0], r[-1, 0], r[0, 2:6], r[-1, 2:6], v)
    keys = list(info)
    if len(keys) < 2:
        return rows, 0
    k = len(keys)
    starts = np.array([info[t][0] for t in keys]); ends = np.array([info[t][1] for t in keys])
    first = np.array([info[t][2] for t in keys]); last = np.array([info[t][3] for t in keys])
    V = np.stack([info[t][4] for t in keys])
    gap = starts[None, :] - ends[:, None]                                   # row = A (earlier), col = B (later)
    ca = last[:, :2] + last[:, 2:4] / 2; cb = first[:, :2] + first[:, 2:4] / 2
    dist = np.hypot(cb[None, :, 0] - ca[:, None, 0], cb[None, :, 1] - ca[:, None, 1]) / np.maximum(last[:, None, 3], 1)
    sim = V @ V.T
    ok = (gap >= 1) & (gap <= max_gap) & (sim >= min_sim) & (dist <= radius + growth * gap)
    if not ok.any():
        return rows, 0
    pairs = hungarian_max(np.where(ok, sim, -1e3))
    pairs = pairs[ok[pairs[:, 0], pairs[:, 1]]] if len(pairs) else pairs
    succ = {keys[a]: keys[b] for a, b in pairs}
    pred = {b: a for a, b in succ.items()}
    relabel = {}
    for t in keys:
        if t in pred:
            continue
        cur, root = t, t
        while cur in succ:
            cur = succ[cur]
            relabel[cur] = root
    out = rows.copy()
    if relabel:
        m = np.array([relabel.get(int(i), int(i)) for i in out[:, 1]])
        out[:, 1] = m
    return out, len(succ)


# ----------------------------------------------------------------------------------------------------------------------
# FastCMC: lighter camera-motion estimate (sparse optical flow)
# ----------------------------------------------------------------------------------------------------------------------
class FastCMC:
    """Differences from BoT-SORT's sparseOptFlow GMC (which re-detects 1000 corners every frame at 1/2 scale):
      * 1/4 resolution by default,
      * corners are tracked frame to frame and re-detected only when too few survive,
      * pixels inside person boxes are masked out, so moving people do not pull the estimate,
      * returns identity when the camera is (almost) still.
    Output: 2x3 affine warp previous -> current frame at full resolution (same convention as the GMC files)."""

    def __init__(self, downscale: int = 4, max_corners: int = 400, min_corners: int = 150, still_px: float = 0.0):
        import cv2
        self.cv2 = cv2
        self.ds, self.maxc, self.minc, self.still = downscale, max_corners, min_corners, still_px
        self.prev, self.pts = None, None

    def _detect(self, g, boxes):
        cv2 = self.cv2
        mask = np.full(g.shape, 255, np.uint8)
        if boxes is not None and len(boxes):
            for x1, y1, x2, y2 in (np.asarray(boxes)[:, :4] / self.ds).astype(int):
                mask[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)] = 0
        return cv2.goodFeaturesToTrack(g, maxCorners=self.maxc, qualityLevel=0.01, minDistance=3, blockSize=3, mask=mask)

    def apply(self, frame_bgr: np.ndarray, boxes: Optional[np.ndarray] = None) -> np.ndarray:
        cv2 = self.cv2
        g = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
        g = cv2.resize(g, (g.shape[1] // self.ds, g.shape[0] // self.ds), interpolation=cv2.INTER_AREA)
        H = np.eye(2, 3)
        if self.prev is None:
            self.prev, self.pts = g, self._detect(g, boxes)
            return H
        if self.pts is not None and len(self.pts) >= 8:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, g, self.pts, None, winSize=(15, 15), maxLevel=2)
            good = st.ravel() == 1
            if good.sum() >= 8:
                M, inl = cv2.estimateAffinePartial2D(self.pts[good], nxt[good], method=cv2.RANSAC,
                                                     ransacReprojThreshold=1.0)
                if M is not None:
                    M[:, 2] *= self.ds
                    if np.abs(M[:, 2]).max() >= self.still or np.abs(M[:, :2] - np.eye(2)).max() > 1e-3:
                        H = M
                keep = nxt[good]
                if inl is not None:
                    keep = keep[inl.ravel() == 1]
                self.pts = keep.reshape(-1, 1, 2)
            else:
                self.pts = None
        if self.pts is None or len(self.pts) < self.minc:
            self.pts = self._detect(g, boxes)
        self.prev = g
        return H


def compute_fastcmc(seq, dets: Optional[dict] = None, frames=None, **kw) -> np.ndarray:
    """(length, 2, 3) array in the same layout as mot_pipeline.load_gmc, for evaluating FastCMC offline.
    dets: {frame: (N,5)} cached detections used for masking (boxes with score > 0.5)."""
    import cv2
    cmc = FastCMC(**kw)
    out = np.tile(np.eye(2, 3), (seq.length, 1, 1))
    rng = frames or range(1, seq.length + 1)
    for f in rng:
        b = None
        if dets is not None and f in dets and len(dets[f]):
            b = dets[f][dets[f][:, 4] > 0.5]
        out[f - 1] = cmc.apply(cv2.imread(seq.frame_path(f)), b)
    return out


def gmc_error_px(H_ref: np.ndarray, H_est: np.ndarray, w: int, h: int) -> np.ndarray:
    """Per-frame mean corner displacement (pixels) between two warp sequences: how far apart a box corner
    would land under the reference vs the estimated camera motion."""
    c = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1], [w / 2, h / 2, 1]], float)
    a = np.einsum('kij,pj->kpi', H_ref, c)
    b = np.einsum('kij,pj->kpi', H_est, c)
    return np.linalg.norm(a - b, axis=2).mean(axis=1)
