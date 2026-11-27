"""Stereo depth test: measure the red target's distance with both cameras.

Uses the saved stereo calibration (stereo_calib.npz). Each frame:
  1. Rectify both images, so a point appears on the SAME ROW in both.
  2. Find red blobs in each image (the tracker's color mask and shape gates;
     no motion logic, so a target sitting still is fine here).
  3. Match a left blob to a right blob: same row (within MAX_ROW_DIFF_PX),
     similar size, and positive disparity.
  4. disparity d = x_left - x_right  ->  3D point via the Q matrix:
     Z = f * B / d   (distance straight ahead of the left camera).

Test procedure: place the target at each prompted distance (in FEET) (tape measure from
the front of the camera lenses to the front face of the target, straight
ahead), wait for the reading to settle, press SPACE or middle-click to log.
U = undo last log, Q = quit (prints a results table, saves a CSV).

Run on the Pi:
    cd ~/projects/water-turret && ~/water-turret-env/bin/python calibration/stereo_depth_test.py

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
DISTANCES_FT = [2, 3, 4, 5, 6, 8, 10, 13, 16]         # prompted test distances (feet)
FT = 0.3048                                            # metres per foot
MAX_ROW_DIFF_PX = 8.0        # left/right blobs must be on (nearly) the same row
MAX_SIZE_RATIO = 1.6         # and about the same size
SMOOTH_S = 1.0               # readout = median over the last second
WINDOW = "Stereo depth test (SPACE/middle-click log, U undo, Q quit)"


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


def find_blobs(tracker, frame):
    mask = tracker._color_mask(frame)
    return sorted(tracker._find_candidates(mask), key=lambda b: -b.area)


def match(left, right):
    """Best left/right blob pair: same row, similar size, positive disparity, biggest."""
    best, best_area = None, 0.0
    for a in left[:5]:
        for b in right[:5]:
            d = a.x - b.x
            dy = abs(a.y - b.y)
            ratio = max(a.radius, b.radius) / max(1e-6, min(a.radius, b.radius))
            if d <= 0.5 or dy > MAX_ROW_DIFF_PX or ratio > MAX_SIZE_RATIO:
                continue
            if a.area + b.area > best_area:
                best, best_area = (a, b), a.area + b.area
    return best


def to_3d(Q, a, b):
    """(x_left, y, disparity) -> (X, Y, Z) in mm, left rectified camera frame."""
    pt = np.array([[[a.x, (a.y + b.y) / 2, a.x - b.x]]], np.float32)
    return cv2.perspectiveTransform(pt, Q)[0, 0]


def main():
    maps, Q, f_px, baseline_mm = load_calibration()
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

    history = deque()           # (t, X, Y, Z, disparity, dy)
    logs = []
    clicked = {"log": False}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_MBUTTONDOWN:
            clicked["log"] = True

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)
    msg, msg_until = "", 0.0
    print("SPACE / middle-click = log reading, U = undo, Q = quit")

    try:
        while True:
            views, blobs = {}, {}
            for side in ("left", "right"):
                frame, _, _ = grab(cams[side])
                m1, m2 = maps[side]
                views[side] = cv2.remap(frame, m1, m2, cv2.INTER_LINEAR)
                blobs[side] = find_blobs(trackers[side], views[side])
            now = time.time()
            pair = match(blobs["left"], blobs["right"])
            if pair:
                a, b = pair
                X, Y, Z = to_3d(Q, a, b)
                history.append((now, X, Y, Z, a.x - b.x, a.y - b.y))
            while history and now - history[0][0] > SMOOTH_S:
                history.popleft()

            # --- draw ---
            for side in ("left", "right"):
                for blob in blobs[side][:5]:
                    cv2.circle(views[side], (int(blob.x), int(blob.y)), int(blob.radius), (120, 120, 120), 1)
            if pair:
                for side, blob in zip(("left", "right"), pair):
                    cv2.circle(views[side], (int(blob.x), int(blob.y)), int(blob.radius), (0, 255, 0), 2)
                    cv2.circle(views[side], (int(blob.x), int(blob.y)), 3, (0, 0, 255), -1)
            canvas = np.hstack([views["left"], views["right"]])
            if pair:   # the matched row: both blobs should sit on this line
                cv2.line(canvas, (0, int(pair[0].y)), (canvas.shape[1] - 1, int(pair[0].y)),
                         (0, 255, 255), 1)

            next_i = len(logs)
            prompt = (f"place at {DISTANCES_FT[next_i]} ft, then log"
                      if next_i < len(DISTANCES_FT) else "all distances logged (extra logs OK)")
            if history:
                arr = np.array([h[1:] for h in history])
                Zm = float(np.median(arr[:, 2])) / 1000
                Zs = float(np.std(arr[:, 2])) / 1000
                text = f"Z = {Zm / FT:.2f} ft  ({Zm:.3f} m, +/- {Zs*100:.1f} cm)"
                sub = (f"X {np.median(arr[:,0])/1000:+.2f} m  Y {np.median(arr[:,1])/1000:+.2f} m  "
                       f"disparity {np.median(arr[:,3]):.1f} px  row diff {np.median(arr[:,4]):+.1f} px")
                col = (0, 255, 0)
            else:
                text, sub, col = "NO MATCH (red target not found in both)", "", (0, 0, 255)
            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 70), (0, 0, 0), -1)
            cv2.putText(canvas, text, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2)
            cv2.putText(canvas, sub, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            cv2.putText(canvas, f"logged {len(logs)}: {prompt}", (10, FRAME_SIZE[1] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            if now < msg_until:
                cv2.putText(canvas, msg, (FRAME_SIZE[0] + 10, FRAME_SIZE[1] - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
            cv2.imshow(WINDOW, canvas)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" ") or clicked["log"]:
                clicked["log"] = False
                if len(history) >= 5:
                    arr = np.array([h[1:] for h in history])
                    true_ft = DISTANCES_FT[len(logs)] if len(logs) < len(DISTANCES_FT) else None
                    true_m = round(true_ft * FT, 4) if true_ft is not None else None
                    rec = {
                        "true_ft": true_ft,
                        "true_m": true_m,
                        "measured_m": round(float(np.median(arr[:, 2])) / 1000, 4),
                        "std_cm": round(float(np.std(arr[:, 2])) / 10, 2),
                        "x_m": round(float(np.median(arr[:, 0])) / 1000, 3),
                        "y_m": round(float(np.median(arr[:, 1])) / 1000, 3),
                        "disparity_px": round(float(np.median(arr[:, 3])), 2),
                        "row_diff_px": round(float(np.median(arr[:, 4])), 2),
                        "samples": len(arr),
                    }
                    logs.append(rec)
                    msg = f"logged {rec['measured_m'] / FT:.2f} ft"
                    print(f"log {len(logs)}: true {true_ft} ft = {true_m} m, measured {rec['measured_m']:.3f} m "
                          f"(+/- {rec['std_cm']:.1f} cm), disparity {rec['disparity_px']} px")
                else:
                    msg = "no steady reading yet"
                msg_until = now + 1.5
            if key == ord("u") and logs:
                logs.pop()
                msg, msg_until = "undid last log", now + 1.5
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
        print(f"{'true ft':>7} {'true m':>7} {'meas ft':>8} {'meas m':>7} {'err cm':>7} "
              f"{'err in':>7} {'err %':>6} {'noise cm':>8}")
        for r in logs:
            if r["true_m"] is None:
                print(f"{'-':>7} {'-':>7} {r['measured_m'] / FT:>8.2f} {r['measured_m']:>7.3f}")
                continue
            err = (r["measured_m"] - r["true_m"]) * 100
            print(f"{r['true_ft']:>7} {r['true_m']:>7.3f} {r['measured_m'] / FT:>8.2f} "
                  f"{r['measured_m']:>7.3f} {err:>+7.1f} {err / 2.54:>+7.1f} "
                  f"{err / r['true_m']:>+6.1f} {r['std_cm']:>8.1f}")


if __name__ == "__main__":
    main()
