"""Tracking + basic fire control: follow the red target, and (only when ARMED) spray it.

FIRE CONTROL (valve on GPIO27). Starts DISARMED, every time. It fires only if ALL are true:
ARMED (X), tracking (T), target seen this frame, 1-6 m away, and the aim within
FIRE_TOL_CM of the (arc-corrected, lead) aim point for 2 frames in a row. Then:
a CONTINUOUS stream while on target (closes 0.25 s after aim/target is lost),
at most 10 s in one go (then a 1 s pause) and 20 s open per 30 s (coil heat).
Stays ARMED with no target in view (arm first, it fires when the target shows up).
Disarms only on X, SPACE, T (tracking off) or Q. X also switches tracking on. A watchdog thread closes the
valve if the main loop stalls, and the valve closes on exit/crash.
After shooting (disarm by X/SPACE/T, target lost, or quit) the turret returns to a
REST pose, straight ahead and level, so leftover water drains out of the nozzle
instead of running back onto the servos.
Arc: the stream drops with distance^2, so the turret aims higher by
ARC (cm at 3 m) * (distance / 3 m)^2.  , / . = lower/raise the arc by 2 cm.

Pipeline per frame:
    red blobs in both cameras -> match left/right -> disparity -> 3D point (mm)
    -> smoothing -> turret calibration (calibration/turret_calib.json) -> pan/tilt
    -> backlash correction -> servos

Keys (click the window first):
    R      aim ONCE at the target, precisely (two-step approach), laser on, measure miss
    T      tracking on/off (laser on while tracking)
    SPACE  STOP: tracking off, laser off, servos hold where they are
    M      measure the miss now (hold the target still): laser off/on, dot vs target, cm
    K      laser on/off
    B      backlash correction on/off (to compare)
    H      save background (take the target out of view first, laser off), C clears it
    E      re-lock exposure
    G      (optional) add a color sample: hold the target inside the circle in the middle
           of the LEFT view and press G. Each G ADDS a sample (up to 5: e.g. sun, shade,
           indoors); the target counts if it matches ANY sample. Without samples the
           default bright-red detector is used. U = forget samples and size.
    Always on: only ROUND blobs count, and once the real size is learned (automatically
    from ~15 stereo readings) only blobs of the right pixel size for their distance.
    V      start/stop recording the window to tracking/recordings/ (video of exactly
           what's on screen, cropped to the program's view, real-time speed)
    X      ARM / DISARM the water (red ARMED banner). SPACE also disarms.
    9 / 0  stream speed -/+ 1 m/s (when ARMED the lead adds valve delay + flight time =
           distance / stream speed; slower stream = more lead). Shown on screen.
    , / .  arc correction -/+ 2 cm (aim higher for the stream's drop), shown on screen
    N      start a new numbered run (to tell test paths apart in the log)
    L      lead (aim ahead of a moving target) on/off;  [ / ]  lead time -/+ 0.05 s

Motion estimate: a constant-velocity Kalman filter on the 3D position gives the
target's position AND velocity. With lead on, the turret aims at
    position + velocity * lead_time
(lead_time covers camera + processing + servo delay; later, for water, add the
stream's flight time). Below LEAD_MIN_SPEED the lead fades out, so a still target
doesn't jitter. On screen: green circle = target, magenta cross = aim point.
    Q/Esc  quit (laser off, servos stay where they are)

Everything is logged automatically to tracking/logs/:
    track_<time>_events.jsonl  one line per R / M / key event, with the miss, target
                               position, servo commands, backlash on/off, run number
                               and how fast the target was moving at that moment
    track_<time>_trace.csv     every frame: target position, servo commands, mode

Backlash: the calibration learned where the turret points when each servo ARRIVES
FROM BELOW (increasing command). Arriving from above, the gears stop ~0.85 command
deg further along (servo_repeat_test.py, 2026-11-28), so when a servo moves down
the command is lowered by that amount to land in the same place.

Safety: servos move only after R or T. If the target is lost, the turret holds
still (it never searches). Keep the target on a table or a stick, away from faces.

Options: --max-exposure-us N  (default 10000 for fast balls; e.g. 30000 for a slow balloon
         or at night, so the target is bright enough to detect)

Run on the Pi desktop:
    cd ~/projects/water-turret && ~/water-turret-env/bin/python tracking/turret_track.py
"""
import csv
import json
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "calibration"))
sys.path.insert(0, str(ROOT))
import turret_model as tm                                                         # noqa: E402
from stereo_depth_test import (find_blobs, foreground, mask_match,                # noqa: E402
                               template_disparity, to_3d)
from tracker import RedObjectTracker                                              # noqa: E402
from turret_calibrate import (CALIB_OUT, LIMITS, SETTLE_S, Laser, Stereo, Turret,  # noqa: E402
                              lock_exposure, measure_dot)

WINDOW = "Turret tracking (R aim once, T track, SPACE stop, M measure, B backlash, H bg, Q quit)"
BACKLASH_CMD_DEG = (0.85, 0.88)  # (pan, tilt) extra command when arriving from above
MIN_TARGET_AREA = 120            # px^2: ignore tiny red specks (and the laser dot itself)
JUMP_RESET_MM = 300              # bigger jump = new target position, restart the filter
KF_MEAS_SD_MM = (6.0, 6.0, 30.0) # stereo noise per axis (X, Y, Z: depth is noisiest)
KF_ACCEL_SD = 1000.0             # target acceleration allowed, mm/s^2 (tuned in simulation: lower =
                                 # steadier when still, a bit slower to catch a sudden start)
LEAD_S = 0.20                    # default aim-ahead time
LEAD_MIN_SPEED = 100.0           # mm/s: no lead below this, full lead above 2x this
DEADBAND_DEG = 0.3               # ignore command changes smaller than this (no buzzing)
MAX_STEP_DEG = 4.0               # per update, so it never jerks
LOST_HOLD_S = 0.5                # target missing longer than this = "lost", hold still
COAST_S = 0.4                    # for shorter dropouts keep aiming at the predicted position
LOG_DIR = ROOT / "tracking" / "logs"
REC_DIR = ROOT / "tracking" / "recordings"
COLOR_FILE = ROOT / "tracking" / "target_color.json"   # taught color + size (G)
TEACH_R = 14                     # px: radius of the sampling circle for G
SHAPE_MIN_FILL = 0.55            # blob area / enclosing circle area (a ball is ~0.8)
SHAPE_MAX_ASPECT = 1.8           # bounding box long/short side (allows some motion blur)
SIZE_TOL = (0.6, 1.7)            # measured radius / expected radius for its distance
SIZE_SAMPLES = 15                # stereo readings averaged to learn the real size
PREDICT_GATE_PX = 80
RED_SAT_MIN = 110                # default-red saturation cutoff (tracker.py uses 170, which cut
RED_VAL_MIN = 80                 # the balloon in half at night: its median saturation was ~170)
VALVE_PIN = 27                   # GPIO27 = physical pin 13 (MOSFET module TRIG)
FIRE_MIN_MM, FIRE_MAX_MM = 1000, 6000
FIRE_TOL_CM = 10.0               # aim must be this close to the aim point (balloon ~25 cm wide)
FIRE_ON_FRAMES = 2               # ...for this many frames in a row
HOLD_S = 0.25                    # stream stays open this long after the last on-target frame
COOLDOWN_S = 0.2                 # minimum closed time between streams
MAX_STREAM_S = 10.0              # longest continuous stream...
FORCED_PAUSE_S = 1.0             # ...then this pause
DUTY_WINDOW_S, DUTY_MAX_OPEN_S = 30.0, 20.0
WATCHDOG_S = 0.3                 # main loop silent this long while open -> close
ARC_STEP_CM = 2.0
VALVE_DELAY_S = 0.08             # valve opening + water reaching the nozzle (estimate)
STREAM_MPS = 3.0                 # effective stream speed: flight time = distance / speed.
                                 # 8 m/s trailed the balloon (0.57 s lead at 60 cm/s was not
                                 # enough, 2026-11-29); 3 m/s gives ~1 s total lead at 2-3 m
PARK_AFTER_LOST_S = 2.0          # park (drain) only if the target stays gone this long
MATCH_MAX_HALF = 18              # px: template half-size cap for left/right matching (speed)
MAX_EXPOSURE_US = 10000          # 10 ms: a ball at 3 m/s blurs 3 cm instead of 15 cm at 50 ms
                                 # (gain goes up to compensate; noisier in a dim room)
FAST_MM_S = 500                  # above this predicted speed, relax shape/size (blur stretches it)
SIZE_LEARN_MAX_MM_S = 100        # learn the real size only while the target is nearly still             # prefer candidates this close to the predicted position
REC_FPS = 20.0                   # video frame rate; frames are repeated/skipped to keep real time
MIN_SCORE = 0.75
MIN_SCORE_GUIDED = 0.6


def color_mask(frame, samples):
    """Pixels matching ANY taught color sample (hue ranges may wrap around red)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for c in samples:
        lo, hi, s, v = c["h_lo"], c["h_hi"], c["s_min"], c["v_min"]
        if lo <= hi:
            mask |= cv2.inRange(hsv, (lo, s, v), (hi, 255, 255))
        else:
            mask |= cv2.inRange(hsv, (lo, s, v), (179, 255, 255))
            mask |= cv2.inRange(hsv, (0, s, v), (hi, 255, 255))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, _OPEN3)


_OPEN3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def teach_color(frame):
    """Color range of whatever fills the circle in the middle of the view."""
    h, w = frame.shape[:2]
    circ = np.zeros((h, w), np.uint8)
    cv2.circle(circ, (w // 2, h // 2), TEACH_R, 255, -1)
    px = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[circ > 0].astype(float)
    px = px[px[:, 1] >= 60]                                   # colored pixels only
    if len(px) < 0.4 * np.pi * TEACH_R ** 2:
        return None, "not enough colored pixels in the circle (fill it with the target)"
    ang = np.radians(px[:, 0] * 2)                            # hue is 0-179 = 0-358 deg
    mean = np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) / 2 % 180
    dev = (px[:, 0] - mean + 90) % 180 - 90
    half = max(8.0, float(np.percentile(np.abs(dev), 95)) + 4.0)
    return {"h_lo": int((mean - half) % 180), "h_hi": int(np.ceil((mean + half) % 180)),
            "s_min": int(max(50, np.percentile(px[:, 1], 10) * 0.6)),
            "v_min": int(max(30, np.percentile(px[:, 2], 10) * 0.5)),
            "hue_center": round(float(mean), 1)}, ""


def with_arc(P, arc_cm):
    """Raise the aim point to allow for the stream's drop: arc_cm at 3 m, scaling with Z^2."""
    if P is None or arc_cm <= 0:
        return P
    P = np.array(P, float)
    P[1] -= arc_cm * 10 * (P[2] / 3000.0) ** 2           # Y is down: subtract to aim higher
    return P


def target_label(color):
    c = f"{len(color['samples'])} color samples" if color["samples"] else "default red"
    sz = f"{color['size_mm'] / 10:.1f}cm" if color.get("size_mm") else "sizing"
    return f"target: {c}, {sz}"


def find_target(views, trackers, max_disp, background, color=None, f_px=None, predict_px=None,
                fast=False, predict_d=None):
    """3D point (mm) and left-image (x, y, radius, disparity) of the target, or (None, reason).

    Color: the taught samples if any, else the original bright-red detector. Shape:
    only ROUND blobs. Size: once learned, only the right pixel size for the distance.
    Candidates near the predicted position (predict_px) are tried first."""
    blobs, masks = {}, {}
    for s in ("left", "right"):
        bg = background[s] if background else None
        if color and color.get("samples"):
            m = color_mask(views[s], color["samples"])
            if bg is not None:
                m = cv2.bitwise_and(m, foreground(views[s], bg))
            b, masks[s] = trackers[s]._find_candidates(m), m
        else:
            b, masks[s] = find_blobs(trackers[s], views[s], bg)
        if fast:                         # motion blur turns a ball into a streak
            b = [c for c in b if c.fill >= 0.3 and c.aspect <= 4.0]
        else:
            b = [c for c in b if c.fill >= SHAPE_MIN_FILL and c.aspect <= SHAPE_MAX_ASPECT]
        blobs[s] = sorted((c for c in b if c.area >= MIN_TARGET_AREA), key=lambda c: -c.area)
    if not blobs["left"]:
        return None, "no target color/shape in view"
    cands = blobs["left"]
    if predict_px is not None:
        px, py = predict_px
        near = sorted((c for c in cands if np.hypot(c.x - px, c.y - py) < PREDICT_GATE_PX),
                      key=lambda c: np.hypot(c.x - px, c.y - py))
        cands = near + [c for c in cands if c not in near]
    why = "target not matched in both cameras"
    gray = {s: cv2.cvtColor(views[s], cv2.COLOR_BGR2GRAY) for s in ("left", "right")}
    for target in cands[:3]:
        pair = mask_match([target], blobs["right"])
        guess = (pair[0].x - pair[1].x) if pair else None
        search = None
        if guess is None and predict_d is not None:   # no right-mask partner: search around
            guess, search = predict_d, 40              # the predicted disparity instead
        r = template_disparity(gray["left"], gray["right"], masks["left"], target, max_disp,
                               guess, max_half=MATCH_MAX_HALF, search_px=search)
        if search is not None:
            guess = None                               # not a mask agreement: strict score
        if r is not None and r[1] >= (MIN_SCORE_GUIDED if guess is not None else MIN_SCORE):
            d, how = r[0], "template"
        elif guess is not None:          # template failed (blur, glare, hand in the way) but the
            d, how = guess, "mask"       # two masks agree: rougher depth, keeps tracking
        else:
            why = "target seen by the left camera only" if not blobs["right"] else why
            continue
        P = np.array(to_3d(STEREO_Q[0], target.x, target.y, d), float)
        if not fast and color and color.get("size_mm") and f_px and P[2] > 0:
            expect = f_px * color["size_mm"] / 2 / P[2]
            if not SIZE_TOL[0] < target.radius / expect < SIZE_TOL[1]:
                why = "wrong size for its distance"
                continue
        return (P, (target.x, target.y, target.radius, d)), how
    return None, why


STEREO_Q = [None]


class MotionFilter:
    """Constant-velocity Kalman filter, independent per axis: state (position, velocity)."""

    def __init__(self):
        self.x = None                     # (3, 2): per axis [pos, vel]
        self.P = None                     # (3, 2, 2) covariance
        self.t = None

    def reset(self, pos, t):
        self.x = np.stack([np.asarray(pos, float), np.zeros(3)], axis=1)
        self.P = np.array([np.diag([s * s, 500.0 ** 2]) for s in KF_MEAS_SD_MM])
        self.t = t

    def update(self, pos, t):
        if self.x is None or np.linalg.norm(np.asarray(pos) - self.x[:, 0]) > JUMP_RESET_MM:
            self.reset(pos, t)
            return
        dt = max(1e-3, t - self.t)
        self.t = t
        F = np.array([[1.0, dt], [0.0, 1.0]])
        q = KF_ACCEL_SD ** 2
        Q = q * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
        for i in range(3):
            x, P = F @ self.x[i], F @ self.P[i] @ F.T + Q          # predict
            r = KF_MEAS_SD_MM[i] ** 2
            k = P[:, 0] / (P[0, 0] + r)                          # Kalman gain (measure pos only)
            self.x[i] = x + k * (pos[i] - x[0])
            self.P[i] = P - np.outer(k, P[0, :])

    @property
    def pos(self):
        return None if self.x is None else self.x[:, 0].copy()

    @property
    def vel(self):
        return None if self.x is None else self.x[:, 1].copy()

    def lead_point(self, lead_s):
        v = self.vel
        speed = float(np.linalg.norm(v))
        fade = np.clip((speed - LEAD_MIN_SPEED) / LEAD_MIN_SPEED, 0.0, 1.0)
        return self.pos + v * lead_s * fade


class Recorder:
    """Writes video frames on a background thread so encoding never slows tracking."""

    def __init__(self, path, size):
        self.path, self.t0, self.n = path, time.time(), 0
        self.w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), REC_FPS, size)
        self.q = queue.Queue(maxsize=60)
        self.th = threading.Thread(target=self._run, daemon=True)
        self.ok = self.w.isOpened()
        if self.ok:
            self.th.start()

    def _run(self):
        while True:
            f = self.q.get()
            if f is None:
                break
            self.w.write(f)

    def add(self, frame, now):
        due = int((now - self.t0) * REC_FPS) + 1 - self.n      # repeat/skip to keep real time
        for _ in range(max(0, min(due, 10))):
            try:
                self.q.put_nowait(frame)
            except queue.Full:
                pass
            self.n += 1

    def close(self):
        self.q.put(None)
        self.th.join(timeout=10)
        self.w.release()


class Valve:
    """Solenoid valve with burst timing, duty limit and a watchdog. Closed by default."""

    def __init__(self):
        from gpiozero import OutputDevice
        self.dev = OutputDevice(VALVE_PIN, active_high=True, initial_value=False)
        self.lock = threading.Lock()
        self.is_open, self.open_until, self.closed_at, self.opened_at = False, 0.0, 0.0, 0.0
        self.history = deque()                    # (opened, closes) times
        self.heartbeat, self.alive = time.time(), True
        threading.Thread(target=self._watch, daemon=True).start()

    def _close_locked(self):
        self.dev.off()
        if self.is_open:
            self.closed_at = time.time()
            if self.history:                                  # record the real close time
                self.history[-1] = (self.history[-1][0], self.closed_at)
        self.is_open = False

    def hold(self, dur=HOLD_S):
        """Keep the stream on: open (if allowed) or extend, until now + dur.
        Returns (newly_opened, reason_if_refused)."""
        now = time.time()
        with self.lock:
            while self.history and self.history[0][1] < now - DUTY_WINDOW_S:
                self.history.popleft()
            used = sum(min(b, now) - max(a, now - DUTY_WINDOW_S) for a, b in self.history)
            if used >= DUTY_MAX_OPEN_S:
                self._close_locked()
                return False, "duty limit (coil heat)"
            if self.is_open:
                if now - self.opened_at >= MAX_STREAM_S:      # long stream: forced pause
                    self._close_locked()
                    self.closed_at = now + FORCED_PAUSE_S - COOLDOWN_S
                    return False, "max stream length"
                self.open_until = now + dur
                self.history[-1] = (self.history[-1][0], self.open_until)
                return False, ""
            if now - self.closed_at < COOLDOWN_S:
                return False, "cooldown"
            self.dev.on()
            self.is_open, self.opened_at, self.open_until = True, now, now + dur
            self.history.append((now, now + dur))
            return True, ""

    def update(self):
        """Call every frame: heartbeat + close when the burst is over."""
        with self.lock:
            self.heartbeat = time.time()
            if self.is_open and self.heartbeat >= self.open_until:
                self._close_locked()

    def close(self):
        with self.lock:
            self._close_locked()

    def _watch(self):
        while self.alive:
            time.sleep(0.02)
            with self.lock:
                t = time.time()
                if self.is_open and (t >= self.open_until or t - self.heartbeat > WATCHDOG_S):
                    self._close_locked()

    def shutdown(self):
        self.alive = False
        self.close()
        self.dev.close()
        subprocess.run(["pinctrl", "set", str(VALVE_PIN), "op", "dl"], check=False)


def project_left(Q, P):
    """3D point (mm, left rectified frame) -> left image pixel."""
    f, cx, cy = Q[2, 3], -Q[0, 3], -Q[1, 3]
    return f * P[0] / P[2] + cx, f * P[1] / P[2] + cy


class Aimer:
    """Turns 3D targets into servo commands with deadband, speed limit and backlash."""

    def __init__(self, turret, params):
        self.turret, self.params = turret, params
        self.want = None                 # ideal (from-below) command, last applied
        self.down = [False, False]       # last motion direction per axis was downward
        self.backlash = True

    def aim_tracking(self, P):
        pan, tilt, _, clamped = tm.aim(self.params, P)
        if clamped:
            return "target outside the servo range"
        want = np.array([pan, tilt])
        if self.want is None:
            if self.turret.pan is None:  # very first command ever: one precise move
                self.precise(P)
                return ""
            # (re)acquired: start from where the servos are, no blocking approach move
            self.want = np.array([self.turret.pan, self.turret.tilt], float)
        delta = want - self.want
        if np.max(np.abs(delta)) < DEADBAND_DEG:
            return ""
        delta = np.clip(delta, -MAX_STEP_DEG, MAX_STEP_DEG)
        self.want = self.want + delta
        for ax in (0, 1):
            if abs(delta[ax]) >= DEADBAND_DEG / 2:
                self.down[ax] = delta[ax] < 0
        cmd = self.want.copy()
        if self.backlash:
            cmd -= np.where(self.down, BACKLASH_CMD_DEG, 0.0)
        cmd = np.clip(cmd, *LIMITS)
        self.turret._set(float(cmd[0]), float(cmd[1]))
        return ""

    def precise(self, P):
        pan, tilt, _, clamped = tm.aim(self.params, P)
        if clamped:
            return "target outside the servo range"
        self.turret.move(pan, tilt, approach=True)   # stop short below, pause, finish upward
        self.want = np.array([pan, tilt])
        self.down = [False, False]
        return ""


def sideways_miss(dot_P, target_P):
    v = np.asarray(dot_P) - np.asarray(target_P)
    sight = np.asarray(target_P) / np.linalg.norm(target_P)
    return float(np.linalg.norm(v - (v @ sight) * sight))


def main():
    if not CALIB_OUT.exists():
        sys.exit("No turret calibration: run calibration/turret_calibrate.py or auto_sweep.py first.")
    model = tm.load(CALIB_OUT)
    print(f"turret calibration: RMS {model['rms_mm'] / 10:.1f} cm ({model['rms_deg']:.2f} deg)")
    stereo, laser, turret = Stereo(), Laser(), Turret()
    valve = Valve()                                  # closed; opens only when ARMED and on target
    armed, on_frames, arc_cm, last_fire = False, 0, 0.0, None
    fired_since_rest = False
    stream_mps = STREAM_MPS

    def go_rest(reason, keep_tracking=False):
        """Straight ahead and level (from the calibration), so the nozzle drains forward.
        keep_tracking: stay tracking (and armed) so it re-aims when the target comes back."""
        nonlocal fired_since_rest, tracking
        if not fired_since_rest:
            return
        prm = aimer.params
        if not keep_tracking:
            tracking = False                          # otherwise tracking would aim it away again
        turret.move(float(np.clip(prm[6], *LIMITS)), float(np.clip(prm[8], *LIMITS)))
        aimer.want = None                             # next aim starts with a precise move
        fired_since_rest = False
        say(f"done shooting ({reason}): parked straight and level"
            + ("; still armed, waiting for the target" if keep_tracking and armed else ""), 6)
        log_event("rest", why=reason)
    STEREO_Q[0] = stereo.Q
    max_exp = MAX_EXPOSURE_US                      # --max-exposure-us N: longer for slow targets
    if "--max-exposure-us" in sys.argv:            # (balloons) or at night, shorter for fast balls
        max_exp = float(sys.argv[sys.argv.index("--max-exposure-us") + 1])
    lock_exposure(stereo.cams, max_exposure_us=max_exp)
    aimer = Aimer(turret, model["params"])
    trackers = {"left": RedObjectTracker(), "right": RedObjectTracker()}
    for t in trackers.values():                      # looser red: shape/size/background still gate
        t.cfg.sat_min, t.cfg.val_min = RED_SAT_MIN, RED_VAL_MIN
    color = json.loads(COLOR_FILE.read_text()) if COLOR_FILE.exists() else {}
    color = color if "samples" in color else {"samples": [], "size_mm": None}
    size_samples = []
    print(f"target: {len(color['samples'])} color samples (0 = default red), size "
          + (f"{color['size_mm']:.0f} mm" if color.get("size_mm") else "not learned yet"))
    background, bg_request = None, False
    tracking = False
    smooth, last_seen = None, 0.0
    kf = MotionFilter()
    lead_on, lead_s = True, LEAD_S
    aim_P = None
    rec = None                                       # active video recording
    last_px = None                                   # target (x, y, radius, disparity) in pixels
    msg, msg_until = "idle: R = aim once, T = track", time.time() + 6
    fps, t_prev = 0.0, time.time()
    run = 1
    history = deque(maxlen=40)                       # (t, smoothed P) for target speed
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    ev_file = open(LOG_DIR / f"track_{stamp}_events.jsonl", "a", buffering=1)
    tr_file = open(LOG_DIR / f"track_{stamp}_trace.csv", "w", newline="", buffering=1)
    trace = csv.writer(tr_file)
    trace.writerow(["t", "run", "tracking", "backlash", "found", "X", "Y", "Z",
                    "raw_Z", "want_pan", "want_tilt", "cmd_pan", "cmd_tilt", "fps",
                    "raw_X", "raw_Y", "VX", "VY", "VZ", "lead_on", "lead_s",
                    "aimX", "aimY", "aimZ", "how", "ms_grab", "ms_proc", "ms_draw", "ms_find",
                    "armed", "valve_open", "aim_err_cm", "arc_cm"])
    print(f"logging to tracking/logs/track_{stamp}_*")

    def target_speed():
        """Target speed (mm/s) over the last ~0.5 s."""
        pts = [(t, p) for t, p in history if time.time() - t <= 0.5]
        if len(pts) < 2 or pts[-1][0] - pts[0][0] < 0.1:
            return None
        return float(np.linalg.norm(pts[-1][1] - pts[0][1]) / (pts[-1][0] - pts[0][0]))

    def log_event(kind, **kw):
        rec = {"t": round(time.time(), 3), "time": time.strftime("%H:%M:%S"), "event": kind,
               "run": run, "tracking": tracking, "backlash": aimer.backlash,
               "lead_on": lead_on, "lead_s": round(lead_s, 2),
               "cmd": None if turret.pan is None else [round(turret.pan, 2), round(turret.tilt, 2)],
               "want": None if aimer.want is None else [round(float(v), 2) for v in aimer.want]}
        rec.update(kw)
        ev_file.write(json.dumps(rec) + "\n")

    def say(text, secs=4.0):
        nonlocal msg, msg_until
        msg, msg_until = text, time.time() + secs
        print(text)

    def measure(label):
        if smooth is None:
            say(f"{label}: no target to compare with")
            log_event(label, ok=False, why="no target")
            return
        target = smooth.copy()
        speed = target_speed()
        was_on = laser.is_on
        roi = None
        if last_px is not None:                      # look for the dot only around the target
            x, y, r, d = last_px
            half = max(60.0, 3.0 * r)
            roi = {"left": (x - half, y - half, x + half, y + half),
                   "right": (x - d - half, y - half, x - d + half, y + half)}
        got, why, _ = measure_dot(stereo, laser, roi)
        laser.set(was_on or tracking)
        if got is None:
            say(f"{label}: dot not measured ({why})", 6)
            log_event(label, ok=False, why=why, target=[round(float(v), 1) for v in target],
                      speed_mm_s=speed)
            return
        miss = sideways_miss(got["P"], target)
        moving = speed is not None and speed > 50
        say(f"{label}: target at {np.linalg.norm(target) / 1000:.2f} m, dot missed by "
            f"{miss / 10:.1f} cm (backlash corr. {'on' if aimer.backlash else 'off'})"
            + ("  [target was MOVING]" if moving else ""), 8)
        log_event(label, ok=True, miss_cm=round(miss / 10, 2),
                  range_m=round(float(np.linalg.norm(target)) / 1000, 3),
                  target=[round(float(v), 1) for v in target],
                  dot=[round(float(v), 1) for v in got["P"]],
                  dot_left_xy=[round(v, 1) for v in got["left_xy"]],
                  speed_mm_s=None if speed is None else round(speed, 1))

    cv2.namedWindow(WINDOW)
    try:
        ms_draw = 0.0
        while True:
            t_loop = time.perf_counter()
            views = stereo.views()
            ms_grab = (time.perf_counter() - t_loop) * 1000
            now = time.time()
            fps = 0.8 * fps + 0.2 / max(1e-3, now - t_prev)
            t_prev = now
            if bg_request:
                background, bg_request = {s: v.copy() for s, v in views.items()}, False
                say("background saved: only NEW red things count now")

            predict_px, fast, predict_d = None, False, None
            if kf.x is not None and now - last_seen < 0.5:
                fast = float(np.linalg.norm(kf.vel)) > FAST_MM_S
                pp = kf.pos + kf.vel * (now - kf.t)
                if pp[2] > 100:
                    predict_px = project_left(stereo.Q, pp)
                    predict_d = stereo.f_px * stereo.baseline_mm / pp[2]
            t_find = time.perf_counter()
            found, why = find_target(views, trackers, stereo.max_disp, background,
                                     color, stereo.f_px, predict_px, fast, predict_d)
            ms_find = (time.perf_counter() - t_find) * 1000
            if (found and not color.get("size_mm") and why == "template" and kf.x is not None
                    and float(np.linalg.norm(kf.vel)) < SIZE_LEARN_MAX_MM_S):
                size_samples.append(2 * found[1][2] * found[0][2] / stereo.f_px)
                if len(size_samples) >= SIZE_SAMPLES:
                    color["size_mm"] = round(float(np.median(size_samples)), 1)
                    COLOR_FILE.write_text(json.dumps(color, indent=1))
                    say(f"learned target size: {color['size_mm'] / 10:.1f} cm across", 6)
                    log_event("size_learned", color=color)
            status = why
            if found:
                P, (bx, by, br, bd) = found
                last_px = (bx, by, br, bd)
                if now - last_seen > 1.0:                 # lost for a while: start fresh
                    kf.reset(P, now)
                else:
                    kf.update(P, now)
                smooth = kf.pos
                lead_now = lead_s
                if armed:                                  # water takes time to arrive
                    lead_now += VALVE_DELAY_S + float(np.linalg.norm(kf.pos)) / 1000 / stream_mps
                aim_P = kf.lead_point(lead_now) if lead_on else smooth
                aim_P = with_arc(aim_P, arc_cm)
                last_seen = now
                history.append((now, smooth.copy()))
                speed = float(np.linalg.norm(kf.vel))
                status = f"target {np.linalg.norm(smooth) / 1000:.2f} m  speed {speed / 10:.0f} cm/s"
                if tracking:
                    err = aimer.aim_tracking(aim_P)
                    status += f"  {err}" if err else ""
            elif tracking and kf.x is not None and now - last_seen <= COAST_S:
                # brief dropout: keep moving with the predicted path instead of freezing
                ahead = (now - kf.t) + (lead_s if lead_on else 0.0)
                aim_P = with_arc(kf.pos + kf.vel * ahead, arc_cm)
                aimer.aim_tracking(aim_P)
                status = f"coasting ({why})"
            elif tracking and now - last_seen > LOST_HOLD_S:
                status = f"target LOST: holding still ({why})"
                valve.close()
                if now - last_seen > PARK_AFTER_LOST_S:     # gone for a while: drain-park
                    go_rest("target lost", keep_tracking=True)   # stays armed for its return

            # ---- fire control (only when ARMED)
            valve.update()
            on_target, aim_err_cm = False, None
            if found and tracking and aimer.want is not None and aim_P is not None:
                pan_i, tilt_i, _, clamped = tm.aim(aimer.params, aim_P)
                prm = aimer.params
                d_deg = np.hypot((pan_i - aimer.want[0]) * prm[7], (tilt_i - aimer.want[1]) * prm[9])
                z = float(np.linalg.norm(aim_P))
                aim_err_cm = z * np.tan(np.radians(d_deg)) / 10
                on_target = (not clamped and FIRE_MIN_MM <= z <= FIRE_MAX_MM
                             and aim_err_cm <= FIRE_TOL_CM)
            on_frames = on_frames + 1 if on_target else 0
            if armed and on_frames >= FIRE_ON_FRAMES:
                fired, why_not = valve.hold()
                if valve.is_open:
                    last_fire = now
                    fired_since_rest = True
                if fired:
                    log_event("fire", dist_m=round(float(np.linalg.norm(aim_P)) / 1000, 2),
                              stream_mps=stream_mps,
                              aim_err_cm=round(aim_err_cm, 1), arc_cm=arc_cm)

            ms_proc = (time.perf_counter() - t_loop) * 1000 - ms_grab
            w = aimer.want
            trace.writerow([f"{now:.3f}", run, int(tracking), int(aimer.backlash), int(bool(found)),
                            *(f"{v:.1f}" for v in (smooth if smooth is not None else [np.nan] * 3)),
                            f"{found[0][2]:.1f}" if found else "",
                            *(f"{v:.2f}" for v in (w if w is not None else [np.nan] * 2)),
                            *(f"{v:.2f}" for v in ((turret.pan, turret.tilt) if turret.pan is not None
                                                   else (np.nan, np.nan))),
                            f"{fps:.1f}",
                            *((f"{found[0][0]:.1f}", f"{found[0][1]:.1f}") if found else ("", "")),
                            *(f"{v:.1f}" for v in (kf.vel if kf.vel is not None else [np.nan] * 3)),
                            int(lead_on), f"{lead_s:.2f}",
                            *(f"{v:.1f}" for v in (aim_P if aim_P is not None else [np.nan] * 3)),
                            why, f"{ms_grab:.1f}", f"{ms_proc:.1f}", f"{ms_draw:.1f}", f"{ms_find:.1f}",
                            int(armed), int(valve.is_open),
                            "" if aim_err_cm is None else f"{aim_err_cm:.1f}", f"{arc_cm:.0f}"])
            t_draw = time.perf_counter()
            # ---- draw
            L, R = views["left"].copy(), views["right"].copy()
            if found:
                cv2.circle(L, (int(bx), int(by)), int(max(br, 4)), (0, 255, 0), 2)
                cv2.drawMarker(L, (int(bx), int(by)), (0, 255, 0), cv2.MARKER_CROSS, 12, 1)
                if aim_P is not None and aim_P[2] > 100:
                    ax_, ay_ = project_left(stereo.Q, aim_P)
                    if 0 <= ax_ < L.shape[1] and 0 <= ay_ < L.shape[0]:
                        cv2.drawMarker(L, (int(ax_), int(ay_)), (255, 0, 255), cv2.MARKER_CROSS, 22, 2)
            if not tracking and len(color["samples"]) < 5:   # where to hold the target for G
                cv2.circle(L, (L.shape[1] // 2, L.shape[0] // 2), TEACH_R, (255, 255, 255), 1)
            canvas = np.hstack([L, R])
            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 52), (0, 0, 0), -1)
            pos = "idle" if turret.pan is None else f"pan {turret.pan:.1f} tilt {turret.tilt:.1f}"
            mode = ("TRACKING" if tracking else "stopped") + f"  run {run}"
            cv2.putText(canvas, f"{mode}  {pos}  laser {'ON' if laser.is_on else 'off'}  "
                        f"backlash {'on' if aimer.backlash else 'off'}  lead {f'{lead_s:.2f}s' if lead_on else 'off'}"
                        f"  bg {'on' if background else 'off'}"
                        f"  {target_label(color)}"
                        f"  {fps:.0f} fps", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 255, 0) if tracking else (255, 255, 255), 1)
            cv2.putText(canvas, msg if now < msg_until else status, (10, 44),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
            if rec is not None:                           # write BEFORE the REC marker
                rec.add(canvas.copy(), now)
                cv2.circle(canvas, (canvas.shape[1] - 70, 26), 8, (0, 0, 255), -1)
                cv2.putText(canvas, f"REC {now - rec.t0:.0f}s", (canvas.shape[1] - 56, 32),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
            if armed:
                label = "FIRING" if valve.is_open else "ARMED"
                cv2.rectangle(canvas, (canvas.shape[1] - 230, 56), (canvas.shape[1] - 10, 100),
                              (0, 0, 255), -1)
                cv2.putText(canvas, label, (canvas.shape[1] - 215, 90), cv2.FONT_HERSHEY_SIMPLEX,
                            1.1, (255, 255, 255), 3)
            cv2.putText(canvas, f"arc +{arc_cm:.0f} cm @3m   stream {stream_mps:.0f} m/s" + (f"   aim err {aim_err_cm:.0f} cm"
                        if aim_err_cm is not None else ""), (10, canvas.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
            cv2.imshow(WINDOW, canvas)
            key = cv2.waitKey(1) & 0xFF
            ms_draw = (time.perf_counter() - t_draw) * 1000      # logged with the next frame
            if ord("A") <= key <= ord("Z"):          # caps lock / shift: same as lowercase
                key += 32

            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" "):
                tracking, armed = False, False
                valve.close()
                laser.set(False)
                say("STOPPED: disarmed, tracking off, laser off")
                log_event("stop")
                go_rest("stopped")
            elif key == ord("x"):
                armed = not armed
                if armed and not tracking:                    # arming also starts tracking
                    tracking = True
                    laser.set(True)
                    aimer.want = None
                    log_event("tracking_on")
                if not armed:
                    valve.close()
                    go_rest("disarmed")
                say("ARMED: will spray when on target (X or SPACE to disarm)" if armed
                    else "disarmed", 6)
                log_event("arm" if armed else "disarm")
            elif key in (ord("9"), ord("0")):
                stream_mps = float(np.clip(stream_mps + (1 if key == ord("0") else -1), 1, 30))
                say(f"stream speed {stream_mps:.0f} m/s (lead when armed: +{VALVE_DELAY_S:.2f} s"
                    f" + distance/{stream_mps:.0f})")
                log_event("stream_speed", stream_mps=stream_mps)
            elif key in (ord(","), ord(".")):
                arc_cm = max(0.0, arc_cm + (ARC_STEP_CM if key == ord(".") else -ARC_STEP_CM))
                say(f"arc correction +{arc_cm:.0f} cm at 3 m")
                log_event("arc", arc_cm=arc_cm)
            elif key == ord("l"):
                lead_on = not lead_on
                say(f"lead {'ON' if lead_on else 'OFF'} ({lead_s:.2f} s)")
                log_event("lead_toggle")
            elif key in (ord("["), ord("]")):
                lead_s = float(np.clip(lead_s + (0.05 if key == ord("]") else -0.05), 0.0, 2.0))
                say(f"lead time {lead_s:.2f} s")
                log_event("lead_time")
            elif key == ord("n"):
                run += 1
                say(f"run {run} started")
                log_event("new_run")
            elif key == ord("t"):
                tracking = not tracking
                laser.set(tracking)
                if not tracking and armed:
                    armed = False
                    valve.close()
                    log_event("disarm", why="tracking off")
                    go_rest("tracking off")
                aimer.want = None if tracking else aimer.want   # first move is precise
                say("tracking ON" if tracking else "tracking off")
                log_event("tracking_on" if tracking else "tracking_off")
            elif key == ord("r"):
                if not found:
                    say(f"aim once: {why}")
                    log_event("aim once", ok=False, why=why)
                else:
                    tracking = False
                    err = aimer.precise(smooth)
                    if err:
                        say(f"aim once: {err}")
                        log_event("aim once", ok=False, why=err)
                    else:
                        time.sleep(SETTLE_S)
                        laser.set(True)
                        measure("aim once")
            elif key == ord("m"):
                measure("measure")
            elif key == ord("k"):
                laser.set(not laser.is_on)
            elif key == ord("b"):
                aimer.backlash = not aimer.backlash
                say(f"backlash correction {'ON' if aimer.backlash else 'OFF'}")
                log_event("backlash_toggle")
            elif key == ord("h"):
                bg_request = True
            elif key == ord("c"):
                background = None
                say("background cleared")
            elif key == ord("g"):
                c, err = teach_color(views["left"])
                if c is None:
                    say(f"teach: {err}", 6)
                elif len(color["samples"]) >= 5:
                    say("already 5 color samples: U to start over", 6)
                else:
                    color["samples"].append(c)
                    COLOR_FILE.write_text(json.dumps(color, indent=1))
                    say(f"color sample {len(color['samples'])} added (hue {c['h_lo']}-{c['h_hi']})", 6)
                    log_event("color_sample_added", sample=c)
            elif key == ord("u"):
                color, size_samples = {"samples": [], "size_mm": None}, []
                COLOR_FILE.unlink(missing_ok=True)
                say("forgot color samples and size: back to default red")
                log_event("color_forgotten")
            elif key == ord("v"):
                if rec is None:
                    REC_DIR.mkdir(parents=True, exist_ok=True)
                    path = REC_DIR / f"track_{time.strftime('%Y%m%d_%H%M%S')}.avi"
                    rec = Recorder(path, (canvas.shape[1], canvas.shape[0]))
                    if not rec.ok:
                        rec = None
                        say("could not start recording")
                    else:
                        say(f"recording to {path.name} (V again to stop)")
                        log_event("record_start", file=path.name)
                else:
                    rec.close()
                    say(f"saved {rec.path.name} ({time.time() - rec.t0:.0f} s)", 6)
                    log_event("record_stop", file=rec.path.name)
                    rec = None
            elif key == ord("e"):
                lock_exposure(stereo.cams, max_exposure_us=max_exp)
                background = None
                say("exposure re-locked (background cleared: press H again)")
    finally:
        valve.shutdown()                                 # valve closed no matter what
        try:
            go_rest("quit")
        except Exception:                                # noqa: BLE001
            pass
        if rec is not None:
            rec.close()
            print(f"saved {rec.path.name}")
        ev_file.close()
        tr_file.close()
        laser.close()
        stereo.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
