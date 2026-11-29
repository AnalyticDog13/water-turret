"""Tracking mode, step 1: point the laser at the red target, then follow it. DRY: no valve.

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
    Q/Esc  quit (laser off, servos stay where they are)

Backlash: the calibration learned where the turret points when each servo ARRIVES
FROM BELOW (increasing command). Arriving from above, the gears stop ~0.85 command
deg further along (servo_repeat_test.py, 2026-11-28), so when a servo moves down
the command is lowered by that amount to land in the same place.

Safety: servos move only after R or T. If the target is lost, the turret holds
still (it never searches). Keep the target on a table or a stick, away from faces.

Run on the Pi desktop:
    cd ~/projects/water-turret && ~/water-turret-env/bin/python tracking/turret_track.py
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "calibration"))
sys.path.insert(0, str(ROOT))
import turret_model as tm                                                         # noqa: E402
from stereo_depth_test import find_blobs, mask_match, template_disparity, to_3d   # noqa: E402
from tracker import RedObjectTracker                                              # noqa: E402
from turret_calibrate import (CALIB_OUT, LIMITS, SETTLE_S, Laser, Stereo, Turret,  # noqa: E402
                              lock_exposure, measure_dot)

WINDOW = "Turret tracking (R aim once, T track, SPACE stop, M measure, B backlash, H bg, Q quit)"
BACKLASH_CMD_DEG = (0.85, 0.88)  # (pan, tilt) extra command when arriving from above
MIN_TARGET_AREA = 120            # px^2: ignore tiny red specks (and the laser dot itself)
SMOOTH_ALPHA = 0.5               # 3D smoothing per frame (1 = none)
JUMP_RESET_MM = 300              # bigger jump = new position, don't smooth across it
DEADBAND_DEG = 0.3               # ignore command changes smaller than this (no buzzing)
MAX_STEP_DEG = 4.0               # per update, so it never jerks
LOST_HOLD_S = 0.5                # target missing longer than this = "lost", hold still
MIN_SCORE = 0.75
MIN_SCORE_GUIDED = 0.6


def find_target(views, trackers, max_disp, background):
    """3D point (mm) and left-image (x, y, radius) of the red target, or (None, reason)."""
    blobs, masks = {}, {}
    for s in ("left", "right"):
        b, masks[s] = find_blobs(trackers[s], views[s], background[s] if background else None)
        blobs[s] = [c for c in b if c.area >= MIN_TARGET_AREA]
    if not blobs["left"]:
        return None, "no red target"
    pair = mask_match(blobs["left"], blobs["right"])
    target = pair[0] if pair else blobs["left"][0]
    guess = (pair[0].x - pair[1].x) if pair else None
    r = template_disparity(views["left"], views["right"], masks["left"], target, max_disp, guess)
    if r is None or r[1] < (MIN_SCORE_GUIDED if guess is not None else MIN_SCORE):
        return None, "target not matched in both cameras"
    P = to_3d(STEREO_Q[0], target.x, target.y, r[0])
    return (np.array(P, float), (target.x, target.y, target.radius)), ""


STEREO_Q = [None]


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
        if self.want is None:            # first command: come from below, precisely
            self.precise(P)
            return ""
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
    STEREO_Q[0] = stereo.Q
    aimer = Aimer(turret, model["params"])
    trackers = {"left": RedObjectTracker(), "right": RedObjectTracker()}
    background, bg_request = None, False
    tracking = False
    smooth, last_seen = None, 0.0
    msg, msg_until = "idle: R = aim once, T = track", time.time() + 6
    fps, t_prev = 0.0, time.time()

    def say(text, secs=4.0):
        nonlocal msg, msg_until
        msg, msg_until = text, time.time() + secs
        print(text)

    def measure(label):
        if smooth is None:
            say(f"{label}: no target to compare with")
            return
        target = smooth.copy()
        was_on = laser.is_on
        got, why, _ = measure_dot(stereo, laser)
        laser.set(was_on or tracking)
        if got is None:
            say(f"{label}: dot not measured ({why})", 6)
            return
        say(f"{label}: target at {np.linalg.norm(target) / 1000:.2f} m, dot missed by "
            f"{sideways_miss(got['P'], target) / 10:.1f} cm (backlash corr. "
            f"{'on' if aimer.backlash else 'off'})", 8)

    cv2.namedWindow(WINDOW)
    try:
        while True:
            views = stereo.views()
            now = time.time()
            fps = 0.8 * fps + 0.2 / max(1e-3, now - t_prev)
            t_prev = now
            if bg_request:
                background, bg_request = {s: v.copy() for s, v in views.items()}, False
                say("background saved: only NEW red things count now")

            found, why = find_target(views, trackers, stereo.max_disp, background)
            status = why
            if found:
                P, (bx, by, br) = found
                if smooth is None or np.linalg.norm(P - smooth) > JUMP_RESET_MM:
                    smooth = P
                else:
                    smooth = SMOOTH_ALPHA * P + (1 - SMOOTH_ALPHA) * smooth
                last_seen = now
                status = f"target {np.linalg.norm(smooth) / 1000:.2f} m"
                if tracking:
                    err = aimer.aim_tracking(smooth)
                    status += f"  {err}" if err else ""
            elif tracking and now - last_seen > LOST_HOLD_S:
                status = "target LOST: holding still"

            # ---- draw
            L, R = views["left"].copy(), views["right"].copy()
            if found:
                cv2.circle(L, (int(bx), int(by)), int(max(br, 4)), (0, 255, 0), 2)
                cv2.drawMarker(L, (int(bx), int(by)), (0, 255, 0), cv2.MARKER_CROSS, 12, 1)
            canvas = np.hstack([L, R])
            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 52), (0, 0, 0), -1)
            pos = "idle" if turret.pan is None else f"pan {turret.pan:.1f} tilt {turret.tilt:.1f}"
            mode = "TRACKING" if tracking else "stopped"
            cv2.putText(canvas, f"{mode}  {pos}  laser {'ON' if laser.is_on else 'off'}  "
                        f"backlash {'on' if aimer.backlash else 'off'}  bg {'on' if background else 'off'}"
                        f"  {fps:.0f} fps", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 255, 0) if tracking else (255, 255, 255), 1)
            cv2.putText(canvas, msg if now < msg_until else status, (10, 44),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
            cv2.imshow(WINDOW, canvas)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" "):
                tracking = False
                laser.set(False)
                say("STOPPED: tracking off, laser off")
            elif key == ord("t"):
                tracking = not tracking
                laser.set(tracking)
                aimer.want = None if tracking else aimer.want   # first move is precise
                say("tracking ON" if tracking else "tracking off")
            elif key == ord("r"):
                if not found:
                    say(f"aim once: {why}")
                else:
                    tracking = False
                    err = aimer.precise(smooth)
                    if err:
                        say(f"aim once: {err}")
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
            elif key == ord("h"):
                bg_request = True
            elif key == ord("c"):
                background = None
                say("background cleared")
            elif key == ord("e"):
                lock_exposure(stereo.cams)
                background = None
                say("exposure re-locked (background cleared: press H again)")
    finally:
        laser.close()
        stereo.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
