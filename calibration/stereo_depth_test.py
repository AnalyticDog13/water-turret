"""Stereo depth test: measure the red target's distance with both cameras.

Uses the saved stereo calibration (stereo_calib.npz). Each frame:
  1. Rectify both images, so a point appears on the SAME ROW in both.
  2. Find the red target in the LEFT image with the tracker's color mask and
     shape gates (no motion logic, so a target sitting still is fine).
  3. Measure disparity by TEMPLATE MATCHING: cut out the target's patch from
     the left image and slide it along the same rows of the right image to the
     best-matching position (normalized cross-correlation, sub-pixel peak).
     This compares actual appearance, so it doesn't depend on the red mask
     coming out identically in both cameras. (Earlier version used the two
     mask centroids and was biased +11..25 cm at 5-8 ft.)
  4. 3D point via the Q matrix: Z = f * B / d (straight-ahead distance).

Both cameras' exposure and white balance are LOCKED to the same values at
startup (auto-adjust once on the left camera, then copy), so both see the
same colors and brightness. Press L to re-lock after a lighting change.

Test procedure (distances in FEET, tape from the front of the camera lenses to
the front face of the target): follow the on-screen prompt, wait for the
reading to settle, press SPACE or middle-click to log. "LEFT/RIGHT edge" =
same straight-ahead distance, slid sideways toward the edge of the view.
U = undo last log, L = re-lock exposure, H = save background (take the target OUT
of view first; afterwards only NEW red things count), B = clear background,
Q = quit (results table + CSV).

Run on the Pi:
    cd ~/projects/water-turret && ~/water-turret-env/bin/python calibration/stereo_depth_test.py
    (add  --start 6  to begin at the "6 ft" test)

Camera + display only. No servos, no GPIO.
"""
import csv
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))                     # for tracker.py
from tracker import RedObjectTracker                     # noqa: E402
from stereo_capture import (FRAME_SIZE, LEFT_CAM, LENS_POSITION,  # noqa: E402
                            RIGHT_CAM, grab, open_camera)

CALIB = HERE / "stereo_calib.npz"
OUT_DIR = HERE / "captures"
FT = 0.3048                                            # metres per foot

# Prompted tests: (label, true straight-ahead distance in feet)
TESTS = [
    ("3 ft center", 3), ("4 ft center", 4), ("5 ft center", 5),
    ("6 ft center", 6), ("8 ft center", 8),
    ("4 ft LEFT edge", 4), ("4 ft RIGHT edge", 4),
    ("8 ft LEFT edge", 8), ("8 ft RIGHT edge", 8),
]

MAX_ROW_DIFF_PX = 8.0        # mask blobs must be on (nearly) the same row to give a guess
MAX_SIZE_RATIO = 1.6         # and about the same size
SEARCH_AROUND_GUESS_PX = 25  # template search +/- this around the mask-based disparity
MIN_Z_M = 0.3                # nearest distance searched without a guess
ROW_SLACK_PX = 3             # allow this much vertical misalignment in the search
MIN_MATCH_SCORE = 0.75       # normalized cross-correlation needed to accept a match
MIN_MATCH_SCORE_GUIDED = 0.6 # lower bar when both cameras' red masks already agree
                             # (search is then only +/-25 px, so a false match is unlikely;
                             # close up, the two views differ more and scores drop)
SMOOTH_S = 1.0               # readout = median over the last second
WINDOW = "Stereo depth test (SPACE/middle-click log, U undo, L relock, H background, Q quit)"
_DILATE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


def load_calibration():
    if not CALIB.exists():
        sys.exit(f"No calibration at {CALIB}. Run stereo_calibrate.py first.")
    c = np.load(CALIB)
    if tuple(c["image_size"]) != tuple(FRAME_SIZE) or float(c["lens_position"]) != LENS_POSITION:
        sys.exit("Calibration was made with different resolution/focus; recalibrate.")
    size = tuple(int(v) for v in c["image_size"])
    maps = {
        "left": cv2.initUndistortRectifyMap(c["KL"], c["DL"], c["R1"], c["P1"], size, cv2.CV_16SC2),
        "right": cv2.initUndistortRectifyMap(c["KR"], c["DR"], c["R2"], c["P2"], size, cv2.CV_16SC2),
    }
    return maps, c["Q"], float(c["P1"][0, 0]), float(np.linalg.norm(c["T"]))


def lock_exposure(cams, settle_s=1.5, max_exposure_us=None, max_gain=16.0):
    """Let the left camera auto-adjust, then freeze BOTH cameras at its settings.

    max_exposure_us: cap the exposure (less motion blur for fast targets) and raise
    the gain to keep the same brightness, as far as max_gain allows."""
    for c in cams.values():
        c.set_controls({"AeEnable": True, "AwbEnable": True})
    time.sleep(settle_s)
    md = cams["left"].capture_metadata()
    ctrl = {
        "AeEnable": False, "AwbEnable": False,
        "ExposureTime": int(md["ExposureTime"]),
        "AnalogueGain": float(md["AnalogueGain"]),
        "ColourGains": tuple(float(g) for g in md["ColourGains"]),
    }
    if max_exposure_us and ctrl["ExposureTime"] > max_exposure_us:
        boost = ctrl["ExposureTime"] / max_exposure_us
        ctrl["AnalogueGain"] = min(max_gain, ctrl["AnalogueGain"] * boost)
        ctrl["ExposureTime"] = int(max_exposure_us)
    for c in cams.values():
        c.set_controls(ctrl)
    time.sleep(0.3)
    print(f"Locked both cameras: exposure {ctrl['ExposureTime']} us, gain "
          f"{ctrl['AnalogueGain']:.2f}, colour gains {ctrl['ColourGains'][0]:.2f}/"
          f"{ctrl['ColourGains'][1]:.2f}")
    return ctrl


BG_DIFF = 30                 # min colour change vs the saved background to count as "new"
_BG_GROW = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))   # rect: ~7x faster than ellipse
_BG_OPEN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def foreground(frame, background):
    """Mask of pixels that changed since the saved background (H key)."""
    b, g, r = cv2.split(cv2.absdiff(frame, background))      # OpenCV ops: ~10x faster
    diff = cv2.max(cv2.max(b, g), r)                          # than numpy .max(axis=2)
    _, fg = cv2.threshold(diff, BG_DIFF, 255, cv2.THRESH_BINARY)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, _BG_OPEN)
    return cv2.dilate(fg, _BG_GROW)


def find_blobs(tracker, frame, background=None):
    mask = tracker._color_mask(frame)
    if background is not None:          # keep only red things that weren't there before
        mask = cv2.bitwise_and(mask, foreground(frame, background))
    return sorted(tracker._find_candidates(mask), key=lambda b: -b.area), mask


def mask_match(left, right):
    """Best left/right mask-blob pair (same row, similar size, d > 0). Used as a guess."""
    best, best_area = None, 0.0
    for a in left[:5]:
        for b in right[:5]:
            d = a.x - b.x
            ratio = max(a.radius, b.radius) / max(1e-6, min(a.radius, b.radius))
            if d <= 0.5 or abs(a.y - b.y) > MAX_ROW_DIFF_PX or ratio > MAX_SIZE_RATIO:
                continue
            if a.area + b.area > best_area:
                best, best_area = (a, b), a.area + b.area
    return best


def template_disparity(left, right, mask_left, blob, max_disp, guess_d=None,
                       max_half=None, search_px=None):
    """Disparity of `blob` by template matching along the same rows.

    left/right may be BGR or grayscale (grayscale is ~3x faster). max_half caps
    the template half-size (big close blobs); search_px overrides the +/- search
    range around guess_d. Returns (disparity_px, score, row_offset_px) or None.
    """
    h, w = mask_left.shape
    half = int(round(max(6.0, blob.radius) * 1.25)) + 3
    if max_half:
        half = min(half, int(max_half))
    x0, x1 = int(round(blob.x)) - half, int(round(blob.x)) + half + 1
    y0, y1 = int(round(blob.y)) - half, int(round(blob.y)) + half + 1
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        return None
    tmpl = left[y0:y1, x0:x1]
    # Weight: the red target plus a thin ring of its outline (the edges are what
    # localize it); excludes most of the background, which sits at another depth.
    tmask = cv2.dilate(mask_left[y0:y1, x0:x1], _DILATE)
    if cv2.countNonZero(tmask) < 20:
        return None

    if guess_d is not None:
        sp = SEARCH_AROUND_GUESS_PX if search_px is None else search_px
        dmin, dmax = max(1.0, guess_d - sp), guess_d + sp
    else:
        dmin, dmax = 1.0, max_disp
    sx0, sx1 = max(0, x0 - int(np.ceil(dmax))), min(w, x1 - int(np.floor(dmin)))
    sy0, sy1 = max(0, y0 - ROW_SLACK_PX), min(h, y1 + ROW_SLACK_PX)
    if sx1 - sx0 < (x1 - x0) + 2 or sy1 - sy0 < (y1 - y0):
        return None
    strip = right[sy0:sy1, sx0:sx1]
    res = cv2.matchTemplate(strip, tmpl, cv2.TM_CCOEFF_NORMED, mask=tmask)
    res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
    _, score, _, (mx, my) = cv2.minMaxLoc(res)

    # Sub-pixel peak: fit a parabola through the scores left/right of the peak.
    dx = 0.0
    if 0 < mx < res.shape[1] - 1:
        l, c, r = res[my, mx - 1], res[my, mx], res[my, mx + 1]
        den = l - 2 * c + r
        if den < 0:
            dx = float(np.clip(0.5 * (l - r) / den, -0.5, 0.5))
    x_right = sx0 + mx + dx
    return x0 - x_right, float(score), (sy0 + my) - y0


def to_3d(Q, x, y, d):
    """(x_left, y, disparity) -> (X, Y, Z) in mm, left rectified camera frame."""
    return cv2.perspectiveTransform(np.array([[[x, y, d]]], np.float32), Q)[0, 0]


def main():
    # Optional: start partway through the test list, e.g. "--start 6" or "--start '8 ft LEFT'"
    global TESTS
    if "--only" in sys.argv:          # e.g. "--only 3,5,8" = just those center distances
        feet = [float(v) for v in sys.argv[sys.argv.index("--only") + 1].split(",")]
        TESTS = [(f"{f:g} ft center", f) for f in feet]
        print(f"Tests: {[label for label, _ in TESTS]}")
    if "--start" in sys.argv:
        want = sys.argv[sys.argv.index("--start") + 1].lower()
        want = want if "ft" in want else f"{want} ft"
        idx = next((i for i, (label, _) in enumerate(TESTS) if label.lower().startswith(want)), None)
        if idx is None:
            sys.exit(f"No test starting with '{want}'. Tests: {[l for l, _ in TESTS]}")
        TESTS = TESTS[idx:]
        print(f"Starting at test: {TESTS[0][0]}")
    maps, Q, f_px, baseline_mm = load_calibration()
    max_disp = f_px * baseline_mm / (MIN_Z_M * 1000)
    trackers = {"left": RedObjectTracker(), "right": RedObjectTracker()}

    cams = {}
    try:
        cams["left"] = open_camera(LEFT_CAM)
        cams["right"] = open_camera(RIGHT_CAM)
    except Exception as e:
        print(f"Could not open both cameras: {e}\nIs another camera program still running?")
        for c in cams.values():
            c.close()
        return
    lock_exposure(cams)

    history = deque()   # (t, X, Y, Z, disparity, row_offset, mask_disparity or nan, score)
    logs = []
    clicked = {"log": False}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_MBUTTONDOWN:
            clicked["log"] = True

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)
    msg, msg_until = "", 0.0
    background, bg_request = {}, False
    print("SPACE / middle-click = log reading, U = undo, L = re-lock exposure, "
          "H = save background (target OUT of view), B = clear background, Q = quit")

    try:
        while True:
            views, blobs, masks = {}, {}, {}
            for side in ("left", "right"):
                frame, _, _ = grab(cams[side])
                m1, m2 = maps[side]
                views[side] = cv2.remap(frame, m1, m2, cv2.INTER_LINEAR)
                blobs[side], masks[side] = find_blobs(trackers[side], views[side], background.get(side))
            if bg_request:                       # H pressed: remember the scene WITHOUT the target
                background = {s: views[s].copy() for s in views}
                bg_request = False
                history.clear()
                msg, msg_until = "background saved: only NEW red things count", time.time() + 2.0
            now = time.time()

            pair = mask_match(blobs["left"], blobs["right"])
            target = pair[0] if pair else (blobs["left"][0] if blobs["left"] else None)
            result = None
            status = "no red target found in LEFT view"
            if target is not None:
                guess = (pair[0].x - pair[1].x) if pair else None
                tm = template_disparity(views["left"], views["right"], masks["left"],
                                        target, max_disp, guess)
                if tm is None:
                    status = "target too close to the image edge (must be fully in both views)"
                elif tm[1] < (need := MIN_MATCH_SCORE_GUIDED if guess is not None else MIN_MATCH_SCORE):
                    status = f"match rejected: confidence {tm[1]:.2f} < {need}"
                else:
                    d, score, dy = tm
                    X, Y, Z = to_3d(Q, target.x, target.y, d)
                    result = (target, d, score, dy)
                    history.append((now, X, Y, Z, d, dy, guess if guess else np.nan, score))
            while history and now - history[0][0] > SMOOTH_S:
                history.popleft()

            # --- draw ---
            for blob in blobs["left"][:5]:
                cv2.circle(views["left"], (int(blob.x), int(blob.y)), int(blob.radius), (120, 120, 120), 1)
            if result:
                t, d, score, dy = result
                cv2.circle(views["left"], (int(t.x), int(t.y)), int(t.radius), (0, 255, 0), 2)
                cv2.circle(views["right"], (int(t.x - d), int(t.y + dy)), int(t.radius), (0, 255, 0), 2)
            canvas = np.hstack([views["left"], views["right"]])
            if result:
                cv2.line(canvas, (0, int(result[0].y)), (canvas.shape[1] - 1, int(result[0].y)),
                         (0, 255, 255), 1)

            i = len(logs)
            prompt = (f"next: {TESTS[i][0]}, then log" if i < len(TESTS)
                      else "all tests logged (extra logs OK)")
            if history:
                arr = np.array([h[1:] for h in history])
                Zm, Zs = float(np.median(arr[:, 2])) / 1000, float(np.std(arr[:, 2])) / 1000
                text = f"Z = {Zm / FT:.2f} ft  ({Zm:.3f} m, +/- {Zs*100:.1f} cm)"
                mask_d = np.nanmedian(arr[:, 5]) if np.any(~np.isnan(arr[:, 5])) else float("nan")
                sub = (f"X {np.median(arr[:,0])/1000:+.2f} m   disparity {np.median(arr[:,3]):.2f} px "
                       f"(mask {mask_d:.1f})   match confidence {np.median(arr[:,6]):.2f}")
                col = (0, 255, 0)
            else:
                text, sub, col = "NO MATCH", status, (0, 0, 255)
            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 70), (0, 0, 0), -1)
            cv2.putText(canvas, text, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2)
            cv2.putText(canvas, sub, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            cv2.putText(canvas, f"logged {len(logs)}: {prompt}", (10, FRAME_SIZE[1] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            cv2.putText(canvas, "background: SET (B clears)" if background else
                        "background: none (H = save, with target out of view)",
                        (10, FRAME_SIZE[1] - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 255, 0) if background else (200, 200, 200), 1)
            if now < msg_until:
                cv2.putText(canvas, msg, (FRAME_SIZE[0] + 10, FRAME_SIZE[1] - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
            cv2.imshow(WINDOW, canvas)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("l"):
                lock_exposure(cams)
                history.clear()
                if background:                  # brightness changed: old background no longer matches
                    background = {}
                    msg, msg_until = "exposure re-locked: background cleared, press H again", time.time() + 2.5
                else:
                    msg, msg_until = "exposure re-locked", time.time() + 1.5
            if key == ord("h"):
                bg_request = True
            if key == ord("b"):
                background = {}
                history.clear()
                msg, msg_until = "background cleared", time.time() + 1.5
            if key == ord(" ") or clicked["log"]:
                clicked["log"] = False
                if len(history) >= 5:
                    arr = np.array([h[1:] for h in history])
                    label, true_ft = TESTS[len(logs)] if len(logs) < len(TESTS) else ("extra", None)
                    true_m = round(true_ft * FT, 4) if true_ft is not None else None
                    rec = {
                        "test": label,
                        "true_ft": true_ft,
                        "true_m": true_m,
                        "measured_m": round(float(np.median(arr[:, 2])) / 1000, 4),
                        "std_cm": round(float(np.std(arr[:, 2])) / 10, 2),
                        "x_m": round(float(np.median(arr[:, 0])) / 1000, 3),
                        "y_m": round(float(np.median(arr[:, 1])) / 1000, 3),
                        "disparity_px": round(float(np.median(arr[:, 3])), 2),
                        "mask_disparity_px": round(float(np.nanmedian(arr[:, 5])), 2)
                        if np.any(~np.isnan(arr[:, 5])) else None,
                        "match_score": round(float(np.median(arr[:, 6])), 3),
                        "row_offset_px": round(float(np.median(arr[:, 4])), 1),
                        "samples": len(arr),
                    }
                    logs.append(rec)
                    msg = f"logged {rec['measured_m'] / FT:.2f} ft"
                    print(f"log {len(logs)} [{label}]: true {true_ft} ft = {true_m} m, measured "
                          f"{rec['measured_m']:.3f} m (+/- {rec['std_cm']:.1f} cm), disparity "
                          f"{rec['disparity_px']} px (mask {rec['mask_disparity_px']}), "
                          f"x {rec['x_m']} m, match {rec['match_score']}")
                else:
                    msg = "no steady reading yet"
                msg_until = time.time() + 1.5
            if key == ord("u") and logs:
                logs.pop()
                msg, msg_until = "undid last log", time.time() + 1.5
    finally:
        for c in cams.values():
            c.stop()
            c.close()
        cv2.destroyAllWindows()

    if logs:
        OUT_DIR.mkdir(exist_ok=True)
        out = OUT_DIR / f"depth_test_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        with out.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(logs[0].keys()))
            w.writeheader()
            w.writerows(logs)
        print(f"\nSaved {out}\n")
        print(f"{'test':<16} {'meas ft':>8} {'err cm':>7} {'err in':>7} {'err %':>6} {'noise cm':>8} {'x m':>6}")
        for r in logs:
            if r["true_m"] is None:
                print(f"{r['test']:<16} {r['measured_m'] / FT:>8.2f}")
                continue
            err = (r["measured_m"] - r["true_m"]) * 100
            print(f"{r['test']:<16} {r['measured_m'] / FT:>8.2f} {err:>+7.1f} {err / 2.54:>+7.1f} "
                  f"{err / r['true_m']:>+6.1f} {r['std_cm']:>8.1f} {r['x_m']:>+6.2f}")


if __name__ == "__main__":
    main()
