"""
tracker.py - Red-object detection and tracking for a STATIONARY camera.

This module has no camera, GUI, or servo code. It takes frames and timestamps
and returns tracking results, so the same code can run the live preview
today and feed the pan/tilt controller later:

    from tracker import RedObjectTracker, TrackerConfig

    tracker = RedObjectTracker(TrackerConfig())
    result = tracker.update(frame_bgr, timestamp_seconds)
    if result.status == "TRACKING":
        use(result.x, result.y, result.vx, result.vy)

Conventions
-----------
* Input frames are BGR uint8 (OpenCV's native order). Picamera2's "RGB888"
  format already delivers B,G,R byte order, so no conversion is needed.
* Coordinates are pixels in the image as given (already rotated 180 deg by
  the camera Transform). Origin top-left, +x right, +y DOWN.
* Velocities are PIXELS PER SECOND, computed from the timestamps you pass
  in (ideally the camera's sensor timestamps), never from an assumed FPS.

Pipeline (each frame)
---------------------
1. Color mask   : HSV threshold on both red hue bands, then open/close.
2. Motion mask  : |frame - background| on a half-resolution, blurred copy.
                  The background is a running average learned at startup
                  that keeps adapting slowly, EXCEPT around the tracked
                  target, so a target that pauses briefly is not absorbed.
                  A target that stays still longer than stationary_timeout_s
                  is released and absorbed into the background immediately
                  (so a newly placed static object can't hold the lock).
3. Candidates   : contours of (color AND motion), filtered by area,
                  roundness (fill ratio) and aspect ratio.
4. Tracking     : constant-velocity Kalman filter. Candidates are
                  associated by Mahalanobis distance to the prediction plus
                  a size-consistency term. New targets must be confirmed
                  over several consecutive frames before reaching TRACKING.
"""

from __future__ import annotations

import json
import math
import time
from collections import deque
from dataclasses import asdict, dataclass, fields
from typing import Optional

import cv2
import numpy as np

# Status values reported in TrackResult.status
LEARNING = "LEARNING"      # building the background model, no detections
SEARCHING = "SEARCHING"    # no target
ACQUIRING = "ACQUIRING"    # candidate seen, waiting for confirmation
TRACKING = "TRACKING"      # confirmed target measured this frame
LOST = "LOST"              # confirmed target missed recently, coasting on prediction


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class TrackerConfig:
    # ---- Color (OpenCV HSV ranges: H 0-179, S 0-255, V 0-255) ----
    # Values measured from a real frame on 2026-11-23 (warm indoor light):
    #   red mug: H 170-175, S 185-252, V 159-194
    #   skin: S 50-153;  orange/tan chairs: S <=171, often V <100;  so S >= 170 separates them.
    hue_low_max: int = 10        # red band 1 is H in [0, hue_low_max]
    hue_high_min: int = 165      # red band 2 is H in [hue_high_min, 179]
    sat_min: int = 170           # raise if skin/wood/leather pass; lower if the ball is missed
    val_min: int = 100           # raise if dark brown/maroon things pass
    color_open_px: int = 3       # removes isolated speckles
    color_close_px: int = 5      # fills small holes (e.g. specular highlight on the ball)

    # ---- Motion / background model ----
    motion_scale: float = 0.5        # background model runs at this fraction of full resolution
    motion_threshold: int = 30       # per-channel |frame - background| counted as "changed"
    motion_open_px: int = 3          # speckle removal on the (low-res) motion mask
    bg_learn_s: float = 1.0          # initial background learning period
    bg_time_constant_s: float = 5.0  # how fast the background absorbs changes afterwards
    bg_freeze_margin: float = 1.5    # don't learn within margin*radius + 10 px of the target
    relearn_fraction: float = 0.40   # if more than this fraction of the frame changes...
    relearn_after_s: float = 0.7     # ...for this long, relearn the background automatically

    # ---- Candidate gates (full-resolution pixels) ----
    min_area: int = 30           # smallest blob accepted (about 6 px diameter)
    max_area: int = 30000        # largest blob accepted (rejects big red regions)
    min_fill: float = 0.40       # contour area / enclosing-circle area (disk ~0.8-0.9)
    max_aspect: float = 3.0      # bounding-box long/short side (allows some motion blur)

    # ---- Tracking (Kalman filter + association) ----
    meas_noise_px: float = 3.0        # std. dev. of centroid measurement noise
    accel_noise: float = 1500.0       # std. dev. of unmodeled acceleration, px/s^2
    init_vel_std: float = 1000.0      # velocity uncertainty for a brand-new target, px/s
    gate_chi2: float = 16.0           # Mahalanobis^2 gate (16 is about a 4-sigma ellipse)
    min_gate_px: float = 25.0         # always accept matches this close to the prediction
    max_gate_px: float = 250.0        # never accept matches farther than this
    max_radius_ratio: float = 2.0     # reject candidates 2x bigger or smaller than the target
    size_weight: float = 4.0          # cost penalty per (log radius ratio)^2
    confirm_hits: int = 3             # consecutive detections needed to confirm a new target
    lost_timeout_s: float = 0.75      # coast this long after the last detection, then give up
    stationary_timeout_s: float = 1.5 # release a target that hasn't moved for this long (0 = never)
    stationary_move_px: float = 10.0  # "hasn't moved" = stayed within this many px
    history_len: int = 10             # frames used for the "detection history" confidence term

    # ---- Persistence helpers ----
    def to_json(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def from_json(cls, path: str) -> "TrackerConfig":
        with open(path) as f:
            data = json.load(f)
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------
@dataclass
class Candidate:
    x: float          # centroid (image moments)
    y: float
    radius: float     # minimum enclosing circle radius
    area: float       # contour area, px^2
    fill: float       # area / (pi * radius^2), where 1.0 is a perfect disk
    aspect: float     # long side / short side of the bounding box


@dataclass
class TrackResult:
    """
    One frame's tracking output. Fields that don't apply are None.

    For anything that moves hardware, require status == "TRACKING".
    x, y   : Kalman-filtered position (px), only when the target was measured this frame.
    raw_x/y: the measured blob centroid this frame (unfiltered).
    vx, vy : estimated image-plane velocity in px/s (+y is DOWN). Also given
             while LOST, as the last estimate.
    predicted_x/y : where the filter expects the target while LOST (may be off-screen).
    confidence    : 0-1 heuristic = shape_quality * prediction_match * detection_history.
                    It is not a calibrated probability. See RedObjectTracker._confidence.
    """
    timestamp: float
    status: str
    detected: bool
    track_id: Optional[int] = None
    x: Optional[float] = None
    y: Optional[float] = None
    vx: Optional[float] = None
    vy: Optional[float] = None
    radius: Optional[float] = None
    confidence: float = 0.0
    raw_x: Optional[float] = None
    raw_y: Optional[float] = None
    predicted_x: Optional[float] = None
    predicted_y: Optional[float] = None
    time_since_seen: Optional[float] = None
    num_candidates: int = 0
    proc_ms: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Constant-velocity Kalman filter, state [x, y, vx, vy]
# ---------------------------------------------------------------------------
class ConstantVelocityKF:
    """
    Models the target as moving at constant velocity, with random
    accelerations of std. dev. `accel_std` (px/s^2) as process noise.
    dt changes every frame, so F and Q are rebuilt on each predict().
    Its main advantage over plain smoothing is the covariance P: it tracks
    how uncertain the position is. That uncertainty grows while the target
    is missing, so the association gate widens automatically during brief
    dropouts and tightens again while tracking is steady.
    """

    def __init__(self, x: float, y: float, meas_std: float, accel_std: float, init_vel_std: float):
        self.s = np.array([x, y, 0.0, 0.0])
        self.P = np.diag([meas_std ** 2, meas_std ** 2, init_vel_std ** 2, init_vel_std ** 2])
        self.R = np.eye(2) * meas_std ** 2
        self.q = accel_std ** 2

    def predict(self, dt: float) -> None:
        if dt <= 0:
            return
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        a, b, c = dt ** 4 / 4.0, dt ** 3 / 2.0, dt ** 2
        Q = self.q * np.array([[a, 0, b, 0],
                               [0, a, 0, b],
                               [b, 0, c, 0],
                               [0, b, 0, c]])
        self.s = F @ self.s
        self.P = F @ self.P @ F.T + Q

    def innovation(self, zx: float, zy: float):
        """Return (residual vector, residual covariance S, Mahalanobis^2)."""
        nu = np.array([zx - self.s[0], zy - self.s[1]])
        S = self.P[:2, :2] + self.R
        d2 = float(nu @ np.linalg.solve(S, nu))
        return nu, S, d2

    def update(self, zx: float, zy: float) -> None:
        nu, S, _ = self.innovation(zx, zy)
        K = self.P[:, :2] @ np.linalg.inv(S)          # 4x2 Kalman gain
        self.s = self.s + K @ nu
        I_KH = np.eye(4)
        I_KH[:, :2] -= K
        self.P = I_KH @ self.P
        self.P = 0.5 * (self.P + self.P.T)            # keep it numerically symmetric


class _Track:
    def __init__(self, track_id: int, cand: Candidate, t: float, cfg: TrackerConfig):
        self.id = track_id
        self.kf = ConstantVelocityKF(cand.x, cand.y, cfg.meas_noise_px, cfg.accel_noise, cfg.init_vel_std)
        self.radius = cand.radius
        self.hits = 1
        self.confirmed = cfg.confirm_hits <= 1
        self.last_seen = t
        self.history = deque([True], maxlen=cfg.history_len)
        # Stationary check: where/when the target last moved more than stationary_move_px.
        self.anchor = (cand.x, cand.y)
        self.anchor_t = t

    @property
    def x(self) -> float:
        return float(self.kf.s[0])

    @property
    def y(self) -> float:
        return float(self.kf.s[1])


# ---------------------------------------------------------------------------
# The tracker
# ---------------------------------------------------------------------------
class RedObjectTracker:
    def __init__(self, config: Optional[TrackerConfig] = None):
        self.cfg = config or TrackerConfig()
        self._kernels: dict = {}
        self._next_id = 1
        self._track: Optional[_Track] = None
        self._last_t: Optional[float] = None
        # Most recent intermediate images, kept for the debug view (references only, no copies).
        self.masks: dict = {}
        self.candidates: list = []
        self.reset_background()

    # ---- public controls -------------------------------------------------
    def reset_background(self) -> None:
        """Forget the background and relearn it from the next frames. Drops the target."""
        self._bg: Optional[np.ndarray] = None
        self._learning = True
        self._learn_n = 0
        self._learn_start = 0.0
        self._big_change_since: Optional[float] = None
        self._learn_mask: Optional[np.ndarray] = None
        self.reset_track()

    def reset_track(self) -> None:
        """Drop the current target (back to SEARCHING). The background is kept."""
        self._track = None

    @property
    def learning(self) -> bool:
        return self._learning

    # ---- main entry point ------------------------------------------------
    def update(self, frame_bgr: np.ndarray, timestamp: float) -> TrackResult:
        t_start = time.perf_counter()
        cfg = self.cfg

        dt = 0.0 if self._last_t is None else timestamp - self._last_t
        dt = min(max(dt, 0.0), 1.0)          # guard against clock jumps
        self._last_t = timestamp

        color = self._color_mask(frame_bgr)
        small = self._motion_input(frame_bgr)

        if self._learning:
            self._learn(small, timestamp)
            self.masks = {"color": color, "motion": np.zeros_like(color), "combined": np.zeros_like(color)}
            self.candidates = []
            return self._result(timestamp, LEARNING, t_start)

        motion_small, changed_fraction = self._motion_mask_small(small)

        # A large part of the frame changing at once means a lighting change or
        # a bumped camera, not a ball. Ignore new acquisitions; relearn if it persists.
        big_change = changed_fraction > cfg.relearn_fraction
        if big_change:
            if self._big_change_since is None:
                self._big_change_since = timestamp
            elif timestamp - self._big_change_since >= cfg.relearn_after_s:
                self.reset_background()
                self._learn(small, timestamp)
                self.masks = {"color": color, "motion": np.zeros_like(color), "combined": np.zeros_like(color)}
                self.candidates = []
                return self._result(timestamp, LEARNING, t_start)
        else:
            self._big_change_since = None

        h, w = color.shape
        motion = cv2.resize(motion_small, (w, h), interpolation=cv2.INTER_NEAREST)
        motion = cv2.dilate(motion, self._kernel(5))
        combined = cv2.bitwise_and(color, motion)
        cands = self._find_candidates(combined)
        self.masks = {"color": color, "motion": motion, "combined": combined}
        self.candidates = cands

        status, match = self._step_tracking(cands, timestamp, dt, allow_new=not big_change, small=small)
        self._update_background(small, dt)
        return self._result(timestamp, status, t_start, match)

    # ---- stage 1: color ---------------------------------------------------
    def _color_mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        c = self.cfg
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        low = cv2.inRange(hsv, (0, c.sat_min, c.val_min), (c.hue_low_max, 255, 255))
        high = cv2.inRange(hsv, (c.hue_high_min, c.sat_min, c.val_min), (179, 255, 255))
        mask = cv2.bitwise_or(low, high)
        if c.color_open_px > 1:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel(c.color_open_px))
        if c.color_close_px > 1:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel(c.color_close_px))
        return mask

    # ---- stage 2: motion (selective running-average background) -----------
    def _motion_input(self, frame_bgr: np.ndarray) -> np.ndarray:
        s = self.cfg.motion_scale
        h, w = frame_bgr.shape[:2]
        if s != 1.0:
            small = cv2.resize(frame_bgr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        else:
            small = frame_bgr
        return cv2.GaussianBlur(small, (3, 3), 0)

    def _learn(self, small: np.ndarray, t: float) -> None:
        if self._bg is None or self._bg.shape != small.shape:
            self._bg = small.astype(np.float32)
            self._learn_n = 1
            self._learn_start = t
        else:
            self._learn_n += 1
            cv2.accumulateWeighted(small, self._bg, 1.0 / self._learn_n)   # true running mean
        if t - self._learn_start >= self.cfg.bg_learn_s and self._learn_n >= 5:
            self._learning = False

    def _motion_mask_small(self, small: np.ndarray):
        diff = cv2.absdiff(small, cv2.convertScaleAbs(self._bg))
        b, g, r = cv2.split(diff)
        diff_max = cv2.max(cv2.max(b, g), r)         # strongest change in any channel
        _, mask = cv2.threshold(diff_max, self.cfg.motion_threshold, 255, cv2.THRESH_BINARY)
        if self.cfg.motion_open_px > 1:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel(self.cfg.motion_open_px))
        changed_fraction = cv2.countNonZero(mask) / mask.size
        return mask, changed_fraction

    def _update_background(self, small: np.ndarray, dt: float) -> None:
        if dt <= 0:
            return
        alpha = 1.0 - math.exp(-dt / max(self.cfg.bg_time_constant_s, 1e-3))  # time-based, not per-frame
        mask = None
        if self._track is not None:
            # Freeze learning around the target so a temporarily stationary
            # ball isn't slowly painted into the background.
            if self._learn_mask is None or self._learn_mask.shape != small.shape[:2]:
                self._learn_mask = np.empty(small.shape[:2], np.uint8)
            self._learn_mask.fill(255)
            s = self.cfg.motion_scale
            r = (self._track.radius * self.cfg.bg_freeze_margin + 10.0) * s
            cv2.circle(self._learn_mask, (int(self._track.x * s), int(self._track.y * s)), int(r) + 1, 0, -1)
            mask = self._learn_mask
        cv2.accumulateWeighted(small, self._bg, alpha, mask=mask)

    def _absorb_into_background(self, small: np.ndarray, trk: "_Track") -> None:
        """Instantly copy the current pixels around the target into the background model."""
        s = self.cfg.motion_scale
        mask = np.zeros(small.shape[:2], np.uint8)
        r = (trk.radius * self.cfg.bg_freeze_margin + 10.0) * s
        cv2.circle(mask, (int(trk.x * s), int(trk.y * s)), int(r) + 1, 255, -1)
        np.copyto(self._bg, small, where=(mask > 0)[..., None])

    # ---- stage 3: candidates ---------------------------------------------
    def _find_candidates(self, mask: np.ndarray) -> list:
        c = self.cfg
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for cnt in contours:
            m = cv2.moments(cnt)
            area = m["m00"]
            if area < c.min_area or area > c.max_area:
                continue
            (_, _), radius = cv2.minEnclosingCircle(cnt)
            fill = area / (math.pi * radius * radius) if radius > 0 else 0.0
            _, _, bw, bh = cv2.boundingRect(cnt)
            aspect = max(bw, bh) / max(1, min(bw, bh))
            if fill < c.min_fill or aspect > c.max_aspect:
                continue
            out.append(Candidate(m["m10"] / area, m["m01"] / area, float(radius), float(area), fill, aspect))
        return out

    # ---- stage 4: tracking -------------------------------------------------
    def _step_tracking(self, cands: list, t: float, dt: float, allow_new: bool, small: np.ndarray):
        """Returns (status, match) where match = (candidate, mahalanobis^2) or None."""
        cfg = self.cfg
        trk = self._track

        if trk is not None:
            trk.kf.predict(dt)
            best = self._associate(trk, cands)
            if best is not None:
                cand, d2 = best
                trk.kf.update(cand.x, cand.y)
                trk.radius = 0.7 * trk.radius + 0.3 * cand.radius
                trk.hits += 1
                trk.last_seen = t
                trk.history.append(True)

                if math.hypot(cand.x - trk.anchor[0], cand.y - trk.anchor[1]) > cfg.stationary_move_px:
                    trk.anchor, trk.anchor_t = (cand.x, cand.y), t
                elif cfg.stationary_timeout_s > 0 and t - trk.anchor_t >= cfg.stationary_timeout_s:
                    # Hasn't moved for too long: probably a new static object in the scene.
                    # Release it and paint it into the background so it isn't re-acquired.
                    self._absorb_into_background(small, trk)
                    self._track = None
                    return SEARCHING, None

                if not trk.confirmed and trk.hits >= cfg.confirm_hits:
                    trk.confirmed = True
                return (TRACKING if trk.confirmed else ACQUIRING), best

            trk.history.append(False)
            if trk.confirmed and (t - trk.last_seen) <= cfg.lost_timeout_s:
                return LOST, None
            # Unconfirmed candidate that vanished, or confirmed target gone too long.
            self._track = None

        if allow_new and cands:
            # Acquisition: prefer round blobs, and discount very small ones.
            cand = max(cands, key=lambda c: c.fill * (1.0 - math.exp(-c.area / 200.0)))
            self._track = _Track(self._next_id, cand, t, cfg)
            self._next_id += 1
            status = TRACKING if self._track.confirmed else ACQUIRING
            return status, (cand, None)

        return SEARCHING, None

    def _associate(self, trk: _Track, cands: list):
        """Pick the candidate that best matches the prediction, or None if none pass the gate."""
        cfg = self.cfg
        best, best_cost = None, float("inf")
        for cand in cands:
            nu, _, d2 = trk.kf.innovation(cand.x, cand.y)
            dist = math.hypot(nu[0], nu[1])
            if dist > cfg.max_gate_px:
                continue
            if d2 > cfg.gate_chi2 and dist > cfg.min_gate_px:
                continue
            ratio = max(cand.radius, 2.0) / max(trk.radius, 2.0)
            if ratio > cfg.max_radius_ratio or ratio < 1.0 / cfg.max_radius_ratio:
                continue
            cost = d2 + cfg.size_weight * math.log(ratio) ** 2
            if cost < best_cost:
                best, best_cost = (cand, d2), cost
        return best

    # ---- output ------------------------------------------------------------
    def _confidence(self, cand: Candidate, d2: Optional[float]) -> float:
        """
        Product of three interpretable 0-1 terms:
          shape   = min(1, fill / 0.7)       how disk-like the blob is
          match   = exp(-d2 / 8)             how well it matched the motion prediction
                                             (1 = exact, ~0.6 at 2 sigma, ~0.14 at the 4-sigma gate);
                                             0.5 for a brand-new target with no prediction yet
          history = fraction of the last `history_len` frames with a detection
        """
        shape = min(1.0, cand.fill / 0.7)
        match = 0.5 if d2 is None else math.exp(-d2 / 8.0)
        hist = sum(self._track.history) / self._track.history.maxlen if self._track else 0.0
        return shape * match * hist

    def _result(self, t: float, status: str, t_start: float, match=None) -> TrackResult:
        res = TrackResult(timestamp=t, status=status, detected=False, num_candidates=len(self.candidates))
        trk = self._track
        if trk is not None:
            res.track_id = trk.id
            res.vx, res.vy = float(trk.kf.s[2]), float(trk.kf.s[3])
            res.radius = trk.radius
            res.time_since_seen = t - trk.last_seen
            if match is not None and status in (TRACKING, ACQUIRING):
                cand, d2 = match
                res.detected = True
                res.x, res.y = trk.x, trk.y
                res.raw_x, res.raw_y = cand.x, cand.y
                res.confidence = self._confidence(cand, d2)
            elif status == LOST:
                res.predicted_x, res.predicted_y = trk.x, trk.y
        res.proc_ms = (time.perf_counter() - t_start) * 1000.0
        return res

    # ---- helpers -------------------------------------------------------------
    def _kernel(self, size: int) -> np.ndarray:
        k = self._kernels.get(size)
        if k is None:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
            self._kernels[size] = k
        return k
