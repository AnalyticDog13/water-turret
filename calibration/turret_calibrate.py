"""Turret calibration: teach the turret where the stereo cameras' 3D points are.

The laser on the tilt stage marks where the turret points. At each aim position the
tool takes a frame with the laser OFF and one with it ON in both cameras. The
difference is the dot, and stereo turns it into a 3D point. Many (pan, tilt) ->
3D-dot samples are then fit with turret_model.py (pivot position, rotation,
servo scale/offset, laser offset). After that the turret can aim at any 3D point.

Workflow:
  1. Jog the turret (WASD) with the laser on (K) to find the region where the dot
     lands on surfaces both cameras can see. Mark two opposite corners with 1 and 2.
  2. G = sweep a grid between the corners (servos move only when you press G).
     [ / ] change the grid size by 1, { / } by 5 (2x2 up to 50x50; the screen shows
     the estimated time). For an unattended run, mark the corners of the whole view,
     pick ~12-20, press G and leave (keep people and pets out of the laser's path).
  3. Repeat with a NEAR surface (cardboard ~3 ft away) using a smaller region.
     Both distances are needed. P adds a single sample at the current pose.
  4. F = fit. Prints the aim error and saves calibration/turret_calib.json.
  5. Check: LEFT-CLICK a spot in the LEFT view, or press R to aim at the red target.
     The turret aims, the laser fires, and the miss is measured in cm. Textured spots
     get their depth from stereo matching; plain ones (white wall, sheet) borrow the
     depth of the nearest laser samples, which measured those surfaces during sweeps.

Keys:  w/s tilt up/down, a/d pan left/right (1 deg; SHIFT = 5 deg)   H home (90/90)
       K laser on/off   1/2 mark sweep corners   G sweep   [ ] { } grid size   P single sample
       X delete last sample   F fit   R aim at red target   E re-lock exposure
       Q / Esc quit (laser off, servos stay where they are)

Run on the Pi desktop:
    cd ~/projects/water-turret && ~/water-turret-env/bin/python calibration/turret_calibrate.py
    (add  --load calibration/captures/turret_XXXX.json  to continue an earlier session)

Safety: servos move ONLY on a key press. Commands are clamped to 5-175 deg. The
laser is off except while capturing or while you have it toggled on.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import turret_model as tm                                              # noqa: E402
from stereo_capture import FRAME_SIZE, LEFT_CAM, RIGHT_CAM, grab, open_camera   # noqa: E402
from stereo_depth_test import (find_blobs, load_calibration, lock_exposure,  # noqa: E402
                               mask_match, template_disparity, to_3d)
from tracker import RedObjectTracker                                   # noqa: E402

PAN_CH, TILT_CH = 0, 1           # same as ~/pan_tilt.py
LASER_PIN = 17                   # GPIO17 = physical pin 11
HOME = (90.0, 90.0)
LIMITS = tm.SERVO_LIMITS         # 5-175, same as ~/pan_tilt.py
GRID_N = 5                       # starting grid size; [ ] { } change it (2-50)
GRID_MAX = 50
SEC_PER_POINT = 1.6              # measured: move + settle + laser off/on capture
SETTLE_S = 0.8                   # wait after a move before capturing
APPROACH_DEG = 3.0               # always approach a target from the same side (backlash)
APPROACH_PAUSE_S = 0.4           # let the servo REACH the approach point before the final
                                 # move; without this, big jumps arrive from the wrong side
                                 # (0.6-0.7 deg backlash/deadband, servo_repeat_test.py)
RAMP_STEP_DEG = 2.0
RAMP_DT = 0.02

MIN_PEAK = 25                    # laser-on minus laser-off, red channel, to count as a dot
MAX_DOT_AREA = 1500
MAX_ROW_DIFF = 4.0               # rectified rows must agree (left vs right dot)
PATCH_SIZES = (12, 24, 40)       # half-sizes tried in turn for click-to-aim matching
                                 # (bigger patches catch faint folds/shading on plain surfaces)
MIN_PATCH_SCORE = 0.8

CALIB_OUT = HERE / "turret_calib.json"
OUT_DIR = HERE / "captures"
WINDOW = "Turret calibration (WASD jog, K laser, 1/2 corners, G sweep, F fit, Q quit)"


# ----------------------------------------------------------------- hardware
class Turret:
    def __init__(self):
        from adafruit_servokit import ServoKit
        self.kit = ServoKit(channels=16)
        self.pan, self.tilt = None, None          # unknown until the first command

    def _set(self, pan, tilt):
        self.kit.servo[PAN_CH].angle = pan
        self.kit.servo[TILT_CH].angle = tilt
        self.pan, self.tilt = pan, tilt

    def move(self, pan, tilt, approach=False):
        """Move with a gentle ramp. approach=True first stops 3 deg short (lower
        pan and tilt), then finishes in the same direction every time, so servo
        backlash is the same for every sample and every aim."""
        pan = float(np.clip(pan, *LIMITS))
        tilt = float(np.clip(tilt, *LIMITS))
        if approach:
            self._ramp(max(LIMITS[0], pan - APPROACH_DEG), max(LIMITS[0], tilt - APPROACH_DEG))
            time.sleep(APPROACH_PAUSE_S)
        self._ramp(pan, tilt)

    def _ramp(self, pan, tilt):
        if self.pan is None:
            self._set(pan, tilt)
            return
        n = int(max(abs(pan - self.pan), abs(tilt - self.tilt)) / RAMP_STEP_DEG)
        p0, t0 = self.pan, self.tilt
        for i in range(1, n + 1):
            self._set(p0 + (pan - p0) * i / (n + 1), t0 + (tilt - t0) * i / (n + 1))
            time.sleep(RAMP_DT)
        self._set(pan, tilt)


class Laser:
    def __init__(self):
        from gpiozero import OutputDevice
        self.dev = OutputDevice(LASER_PIN, active_high=True, initial_value=False)
        self.is_on = False

    def set(self, on):
        self.dev.on() if on else self.dev.off()
        self.is_on = on

    def close(self):
        self.dev.off()
        self.dev.close()
        subprocess.run(["pinctrl", "set", str(LASER_PIN), "op", "dl"], check=False)


# ----------------------------------------------------------------- vision
class Stereo:
    def __init__(self):
        self.maps, self.Q, self.f_px, self.baseline_mm = load_calibration()
        self.max_disp = self.f_px * self.baseline_mm / 300.0          # nearest 0.3 m
        self.cams = {"left": open_camera(LEFT_CAM)}
        try:
            self.cams["right"] = open_camera(RIGHT_CAM)
        except Exception:
            self.cams["left"].close()
            raise
        lock_exposure(self.cams)

    def rectify(self, side, frame):
        m1, m2 = self.maps[side]
        return cv2.remap(frame, m1, m2, cv2.INTER_LINEAR)

    def views(self, fresh=False):
        out = {}
        for s, cam in self.cams.items():
            if fresh:                                  # drop any frame begun before now
                cam.capture_request(flush=True).release()
            out[s] = self.rectify(s, grab(cam)[0])
        return out

    def close(self):
        for c in self.cams.values():
            c.stop()
            c.close()


def find_dot(off, on):
    """Laser dot from an off/on pair (rectified BGR). Returns (x, y, peak) or (None, reason)."""
    diff = cv2.subtract(on[:, :, 2], off[:, :, 2])                 # red channel, clipped at 0
    diff = cv2.GaussianBlur(diff, (5, 5), 0)
    _, peak, _, loc = cv2.minMaxLoc(diff)
    if peak < MIN_PEAK:
        return None, f"no dot (brightest change {peak:.0f} < {MIN_PEAK})"
    mask = (diff >= peak * 0.5).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n > 40:
        return None, "too many changes (lighting flicker or movement?)"
    lab = labels[loc[1], loc[0]]
    if stats[lab, cv2.CC_STAT_AREA] > MAX_DOT_AREA:
        return None, "change too large (something moved?)"
    others = [cv2.minMaxLoc(diff, mask=(labels == i).astype(np.uint8))[1]
              for i in range(1, n) if i != lab]
    if others and max(others) > 0.7 * peak:
        return None, "two bright spots (reflection?)"
    ys, xs = np.nonzero(labels == lab)
    w = diff[ys, xs].astype(float)
    return (float(xs @ w / w.sum()), float(ys @ w / w.sum()), float(peak)), ""


def measure_dot(stereo, laser, roi=None):
    """Off/on capture in both cameras -> (sample dict or None, reason, views_on).

    roi: optional {"left": (x0, y0, x1, y1), "right": (...)} to search for the dot
    only there (e.g. around a tracked target, ignoring reflections elsewhere)."""
    was_on = laser.is_on
    laser.set(False)
    time.sleep(0.03)
    off = stereo.views(fresh=True)
    laser.set(True)
    time.sleep(0.03)
    on = stereo.views(fresh=True)
    laser.set(was_on)
    dots = {}
    for s in ("left", "right"):
        if roi:
            h, w = off[s].shape[:2]
            x0, y0, x1, y1 = (int(v) for v in roi[s])
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
            if x1 - x0 < 8 or y1 - y0 < 8:
                return None, f"{s}: search window outside the image", on
            dot, why = find_dot(off[s][y0:y1, x0:x1], on[s][y0:y1, x0:x1])
            if dot is not None:
                dot = (dot[0] + x0, dot[1] + y0, dot[2])
        else:
            dot, why = find_dot(off[s], on[s])
        if dot is None:
            return None, f"{s}: {why}", on
        dots[s] = dot
    (xl, yl, pl), (xr, yr, pr) = dots["left"], dots["right"]
    d, dy = xl - xr, yl - yr
    if abs(dy) > MAX_ROW_DIFF:
        return None, f"left/right dots on different rows ({dy:+.1f} px): not the same spot", on
    if d <= 0.5:
        return None, f"bad disparity {d:.1f} px", on
    P = to_3d(stereo.Q, xl, yl, d)
    return {"P": [float(v) for v in P], "left_xy": [xl, yl], "right_xy": [xr, yr],
            "disparity": d, "row_diff": dy, "peak": [pl, pr]}, "", on


def sample_disparity(samples, x, y, k=4, radius=40.0):
    """Depth guess for a plain (textureless) spot: the laser samples already measured
    the room's surfaces, so use the disparity of the nearest ones in the left image,
    but only if they agree (all on the same surface, not straddling an edge)."""
    if not samples:
        return None, "no laser samples nearby"
    xy = np.array([s["left_xy"] for s in samples], float)
    dist = np.hypot(xy[:, 0] - x, xy[:, 1] - y)
    near = [i for i in np.argsort(dist)[:k] if dist[i] <= radius]
    if not near:
        return None, "no laser samples nearby"
    ds = np.array([samples[i]["disparity"] for i in near])
    if ds.max() > 1.15 * ds.min():
        return None, "nearby laser points are at different depths (near an edge?)"
    return float(np.median(ds)), f"depth from {len(near)} nearby laser points"


def patch_target(views, x, y, max_disp):
    """3D point at a clicked spot (LEFT rectified view): match a patch along the row,
    trying bigger patches when the small one has too little texture or matches poorly."""
    gl = cv2.cvtColor(views["left"], cv2.COLOR_BGR2GRAY)
    gr = cv2.cvtColor(views["right"], cv2.COLOR_BGR2GRAY)
    why = ""
    for half in PATCH_SIZES:
        d, why = _match_patch(gl, gr, x, y, half, max_disp)
        if d is not None:
            return d, ("" if half == PATCH_SIZES[0] else f"{2 * half + 1}px patch")
    return None, why


def _match_patch(gl, gr, x, y, half, max_disp):
    h, w = gl.shape
    x0, x1, y0, y1 = x - half, x + half + 1, y - half, y + half + 1
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        return None, "too close to the edge"
    tmpl = gl[y0:y1, x0:x1]
    if tmpl.std() < (8 if half <= 12 else 4):
        return None, "no texture there: click on an edge or pattern"
    sx0 = max(0, x0 - int(max_disp))
    sx1 = x1 - 1
    strip = gr[max(0, y0 - 2):min(h, y1 + 2), sx0:sx1]
    if strip.shape[1] <= tmpl.shape[1] + 2:
        return None, "too close to the left edge"
    res = cv2.matchTemplate(strip, tmpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, (mx, my) = cv2.minMaxLoc(res)
    if score < MIN_PATCH_SCORE:
        return None, f"no confident match ({score:.2f})"
    other = res[my].copy()                                  # a smooth surface can match
    other[max(0, mx - 4):mx + 5] = -1                       # equally well a few px away
    if other.max() > score - 0.02:
        return None, "ambiguous match (plain surface)"
    dx = 0.0
    if 0 < mx < res.shape[1] - 1:
        l, c, r = res[my, mx - 1], res[my, mx], res[my, mx + 1]
        den = l - 2 * c + r
        if den < 0:
            dx = float(np.clip(0.5 * (l - r) / den, -0.5, 0.5))
    d = x0 - (sx0 + mx + dx)
    if d <= 0.5:
        return None, "bad disparity"
    return d, ""


def red_target(views, trackers, max_disp):
    blobs, masks = {}, {}
    for s in ("left", "right"):
        blobs[s], masks[s] = find_blobs(trackers[s], views[s])
    pair = mask_match(blobs["left"], blobs["right"])
    target = pair[0] if pair else (blobs["left"][0] if blobs["left"] else None)
    if target is None:
        return None, "no red target in view"
    guess = (pair[0].x - pair[1].x) if pair else None
    r = template_disparity(views["left"], views["right"], masks["left"], target, max_disp, guess)
    if r is None or r[1] < (0.6 if guess is not None else 0.75):
        return None, "red target not matched in both views"
    return (target.x, target.y, r[0]), ""


# ----------------------------------------------------------------- main
def main():
    samples = []
    if "--load" in sys.argv:
        for p in sys.argv[sys.argv.index("--load") + 1:]:
            if p.startswith("--"):
                break
            samples += json.loads(Path(p).read_text())["samples"]
        print(f"loaded {len(samples)} earlier samples")
    OUT_DIR.mkdir(exist_ok=True)
    session = OUT_DIR / f"turret_{time.strftime('%Y%m%d_%H%M%S')}.json"

    model = tm.load(CALIB_OUT) if CALIB_OUT.exists() else None
    if model:
        print(f"loaded existing turret calibration (RMS {model['rms_mm']:.1f} mm): aiming works")

    stereo = Stereo()
    laser = Laser()
    turret = Turret()
    trackers = {"left": RedObjectTracker(), "right": RedObjectTracker()}
    corners = {}
    grid = {"n": GRID_N}
    msg, msg_until = "servos idle: H = center at 90/90, or jog with WASD", time.time() + 6
    click = {"pt": None}

    def save_session():
        session.write_text(json.dumps({"samples": samples}, indent=1))

    def say(text, secs=3.0):
        nonlocal msg, msg_until
        msg, msg_until = text, time.time() + secs
        print(text)

    def take_sample():
        s, why, _ = measure_dot(stereo, laser)
        if s is None:
            return None, why
        s.update({"pan": turret.pan, "tilt": turret.tilt, "t": time.time()})
        samples.append(s)
        save_session()
        return s, ""

    def draw(views, extra=""):
        L, R = views["left"].copy(), views["right"].copy()
        for s in samples:
            cv2.circle(L, (int(s["left_xy"][0]), int(s["left_xy"][1])), 3, (255, 160, 0), -1)
        canvas = np.hstack([L, R])
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 52), (0, 0, 0), -1)
        pos = "idle" if turret.pan is None else f"pan {turret.pan:.0f}  tilt {turret.tilt:.0f}"
        cor = " ".join(f"{k}:({v[0]:.0f},{v[1]:.0f})" for k, v in sorted(corners.items()))
        fit_txt = f"fit RMS {model['rms_mm']/10:.1f} cm" if model else "not fitted"
        cv2.putText(canvas, f"{pos}   laser {'ON' if laser.is_on else 'off'}   samples {len(samples)}"
                    f"   {fit_txt}   corners {cor or '-'}   grid {grid['n']}x{grid['n']} "
                    f"~{grid['n'] ** 2 * SEC_PER_POINT / 60:.0f}min", (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        if extra or time.time() < msg_until:
            cv2.putText(canvas, extra or msg, (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 255), 1)
        cv2.imshow(WINDOW, canvas)
        return cv2.waitKey(1) & 0xFF

    def sweep():
        (p1, t1), (p2, t2) = corners["1"], corners["2"]
        pans = np.linspace(min(p1, p2), max(p1, p2), grid["n"])
        tilts = np.linspace(min(t1, t2), max(t1, t2), grid["n"])
        order = [(p, t) for i, t in enumerate(tilts) for p in (pans if i % 2 == 0 else pans[::-1])]
        ok = 0
        for k, (p, t) in enumerate(order):
            turret.move(p, t, approach=True)
            t_end = time.time() + SETTLE_S
            while time.time() < t_end:                     # keep the preview alive
                if draw(stereo.views(), f"sweep {k + 1}/{len(order)} (Q aborts)") in (ord("q"), 27):
                    return f"sweep aborted after {ok} samples"
            s, why = take_sample()
            ok += s is not None
            print(f"  {k + 1}/{len(order)} pan {p:.1f} tilt {t:.1f}: "
                  + (f"Z {s['P'][2]/1000:.2f} m" if s else f"skipped ({why})"))
        return f"sweep done: {ok}/{len(order)} points found"

    def aim_at(P, label):
        pan, tilt, pred, clamped = tm.aim(model["params"], P)
        if clamped:
            say(f"{label}: outside the 5-175 servo range")
            return
        turret.move(pan, tilt, approach=True)
        time.sleep(SETTLE_S)
        s, why, _ = measure_dot(stereo, laser)
        laser.set(True)                                       # leave the dot visible
        if s is None:
            say(f"{label}: aimed (pan {pan:.1f}, tilt {tilt:.1f}) but dot not measured: {why}", 6)
            return
        dot = np.array(s["P"])
        v = dot - np.array(P)
        sight = np.array(P) / np.linalg.norm(P)
        sideways = np.linalg.norm(v - (v @ sight) * sight)     # miss as seen from the cameras
        say(f"{label} at {np.linalg.norm(P)/1000:.2f} m: dot missed by {sideways/10:.1f} cm "
            f"(pan {pan:.1f}, tilt {tilt:.1f})", 8)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and x < FRAME_SIZE[0]:
            click["pt"] = (x, y)

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)
    try:
        while True:
            views = stereo.views()
            key = draw(views)
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            step = {ord("a"): (-1, 0), ord("d"): (1, 0), ord("w"): (0, -1), ord("s"): (0, 1),
                    ord("A"): (-5, 0), ord("D"): (5, 0), ord("W"): (0, -5), ord("S"): (0, 5)}
            if key in step:
                base = (turret.pan, turret.tilt) if turret.pan is not None else HOME
                turret.move(base[0] + step[key][0], base[1] + step[key][1])
            elif key == ord("h"):
                turret.move(*HOME)
                say("centered at 90/90")
            elif key == ord("k"):
                laser.set(not laser.is_on)
            elif key in (ord("1"), ord("2")) and turret.pan is not None:
                corners[chr(key)] = (turret.pan, turret.tilt)
                say(f"corner {chr(key)} = pan {turret.pan:.0f}, tilt {turret.tilt:.0f}")
            elif key in (ord("["), ord("]"), ord("{"), ord("}")):
                d = {ord("["): -1, ord("]"): 1, ord("{"): -5, ord("}"): 5}[key]
                grid["n"] = int(np.clip(grid["n"] + d, 2, GRID_MAX))
                n = grid["n"]
                say(f"grid {n}x{n} = {n * n} points, about {n * n * SEC_PER_POINT / 60:.0f} min")
            elif key == ord("g"):
                if len(corners) < 2:
                    say("mark two corners first (jog, then 1 and 2)")
                else:
                    say(sweep(), 6)
            elif key == ord("p") and turret.pan is not None:
                s, why = take_sample()
                say(f"sample {len(samples)}: Z {s['P'][2]/1000:.2f} m" if s else f"no sample: {why}")
            elif key == ord("x") and samples:
                samples.pop()
                save_session()
                say(f"deleted last sample ({len(samples)} left)")
            elif key == ord("f"):
                try:
                    result = tm.fit(samples)
                except ValueError as e:
                    say(f"can't fit: {e}")
                    continue
                print("\n" + tm.describe(result) + "\n")
                tm.save(CALIB_OUT, result, {"created": time.strftime("%Y-%m-%d %H:%M:%S"),
                                            "sessions": [session.name]})
                model = result
                say(f"fit: RMS {result['rms_mm']/10:.1f} cm ({result['rms_deg']:.2f} deg), "
                    f"saved {CALIB_OUT.name}", 8)
            elif key == ord("e"):
                lock_exposure(stereo.cams)
                say("exposure re-locked")
            elif key == ord("r"):
                if not model:
                    say("fit first (F)")
                else:
                    tgt, why = red_target(views, trackers, stereo.max_disp)
                    if tgt is None:
                        say(why)
                    else:
                        aim_at(to_3d(stereo.Q, *tgt), "red target")
            if click["pt"] is not None:
                x, y = click["pt"]
                click["pt"] = None
                if not model:
                    say("fit first (F)")
                else:
                    d, why = patch_target(views, x, y, stereo.max_disp)
                    label = "clicked point"
                    if d is not None and why:                 # big patch: may straddle an edge
                        d_lz, _ = sample_disparity(samples, x, y)
                        if d_lz is not None and abs(d - d_lz) > 0.25 * d_lz:
                            d, why = None, f"{why} disagrees with laser depth"
                        else:
                            label = f"clicked point ({why})"
                    if d is None:                         # plain surface: borrow laser depth
                        d, how = sample_disparity(samples, x, y)
                        label = f"clicked point ({how})"
                    if d is None:
                        say(f"click: {why}; {how}", 5)
                    else:
                        aim_at(to_3d(stereo.Q, x, y, d), label)
    finally:
        laser.close()
        stereo.close()
        cv2.destroyAllWindows()
        if samples:
            save_session()
            print(f"{len(samples)} samples saved in {session}")


if __name__ == "__main__":
    main()
