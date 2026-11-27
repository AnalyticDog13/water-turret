"""Stereo calibration capture: save checkerboard image pairs from both cameras.

Shows both cameras side by side, detects the checkerboard live, and saves a
pair of raw images when you middle-click (or press SPACE), but only if the board is found in
BOTH cameras and is being held still.

Controls:  MIDDLE MOUSE CLICK (or SPACE) = save pair   U = undo last pair   Q = quit

Run on the Pi (desktop session, not over plain SSH):
    cd ~/projects/water-turret && ~/water-turret-env/bin/python calibration/stereo_capture.py

Images go to calibration/captures/<timestamp>/ along with meta.json, which
stereo_calibrate.py reads. Aim for 20-30 pairs, board ~0.4-1.5 m away, covering every part of
both frames, board tilted in different directions.

No servos, no GPIO: camera + display only.
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from libcamera import Transform
from picamera2 import Picamera2

# --- Settings (must match what the live stereo tracker will use later) -------
FRAME_SIZE = (640, 480)          # same resolution as the tracker
LENS_POSITION = 1.0              # manual focus, dioptres (1.0 = 1 m). LOCKED:
                                 # refocusing changes the lens and voids calibration
CAMERA_UPSIDE_DOWN = False
LEFT_CAM, RIGHT_CAM = 1, 0       # camera 0 is the right-hand camera (seen from behind)

PATTERN = (9, 6)                 # inner corners (columns, rows)
SQUARE_MM = 24.0                 # measured on the printout (192 mm / 8 squares)

STILL_PX = 1.0                   # max corner movement between frames to count as "still"
STILL_FRAMES = 3                 # need this many consecutive still frames

OUT_ROOT = Path(__file__).resolve().parent / "captures"
WINDOW = "Stereo capture (middle-click = save, U = undo, Q = quit)"
FIND_FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK


def open_camera(num: int) -> Picamera2:
    cam = Picamera2(num)
    config = cam.create_preview_configuration(
        main={"size": FRAME_SIZE, "format": "RGB888"},   # RGB888 = BGR byte order for OpenCV
        transform=Transform(hflip=1, vflip=1) if CAMERA_UPSIDE_DOWN else Transform(),
    )
    cam.configure(config)
    if "LensPosition" in cam.camera_controls:
        cam.set_controls({"AfMode": 0, "LensPosition": LENS_POSITION})  # 0 = manual
    cam.start()
    return cam


def grab(cam: Picamera2):
    """Return (BGR frame, sensor timestamp in seconds, metadata)."""
    req = cam.capture_request()
    try:
        frame = req.make_array("main").copy()
        meta = req.get_metadata()
    finally:
        req.release()
    return frame, meta.get("SensorTimestamp", 0) / 1e9, meta


def find_corners(gray, scale=0.5):
    """Fast, approximate live detection on a downscaled image.

    Returns corners (N,1,2) float32 in full-resolution pixels, or None.
    Only used for the preview and the stillness check; stereo_calibrate.py
    re-detects corners precisely on the saved full-resolution images.
    """
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    found, corners = cv2.findChessboardCorners(small, PATTERN, FIND_FLAGS)
    return corners / scale if found else None


class Stillness:
    """Counts consecutive frames where the board barely moved."""

    def __init__(self):
        self.prev = None
        self.count = 0

    def update(self, corners):
        if corners is None or self.prev is None:
            self.count = 0
        else:
            move = np.max(np.linalg.norm(corners - self.prev, axis=2))
            self.count = self.count + 1 if move < STILL_PX else 0
        self.prev = corners
        return self.count >= STILL_FRAMES


def annotate(frame, corners, still, coverage, label):
    view = frame.copy()
    for pts in coverage:                        # where saved boards have been
        for x, y in pts.reshape(-1, 2):
            cv2.circle(view, (int(x), int(y)), 2, (255, 160, 0), -1)
    if corners is not None:
        cv2.drawChessboardCorners(view, PATTERN, corners, True)
    status = "NO BOARD" if corners is None else ("READY" if still else "HOLD STILL")
    color = (0, 0, 255) if corners is None else ((0, 200, 0) if still else (0, 200, 255))
    cv2.putText(view, f"{label}: {status}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return view


def main():
    session = OUT_ROOT / time.strftime("%Y%m%d_%H%M%S")
    session.mkdir(parents=True, exist_ok=True)

    cams = {}
    try:
        cams["left"] = open_camera(LEFT_CAM)
        cams["right"] = open_camera(RIGHT_CAM)
    except Exception as e:
        print(f"Could not open both cameras: {e}")
        print("Is another camera program (color_tracker.py, rpicam-*) still running?")
        for c in cams.values():
            c.close()
        return

    still = {"left": Stillness(), "right": Stillness()}
    coverage = {"left": [], "right": []}
    pairs = []          # list of saved pair records (for meta.json and undo)
    msg, msg_until = "", 0.0
    first_meta = {}

    print(f"Saving to {session}\nMiddle-click (or SPACE) = save pair, U = undo, Q = quit")
    pool = ThreadPoolExecutor(max_workers=2)

    clicked = {"save": False}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_MBUTTONDOWN:
            clicked["save"] = True

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)
    try:
        while True:
            frames, ts, corners, ready = {}, {}, {}, {}
            for side in ("left", "right"):
                frames[side], ts[side], meta = grab(cams[side])
                if side not in first_meta:
                    first_meta[side] = {k: meta.get(k) for k in ("ScalerCrop", "LensPosition")}
            # Detect in both images in parallel (OpenCV releases the GIL).
            grays = {s: cv2.cvtColor(frames[s], cv2.COLOR_BGR2GRAY) for s in frames}
            futures = {s: pool.submit(find_corners, grays[s]) for s in grays}
            for side in ("left", "right"):
                corners[side] = futures[side].result()
                ready[side] = still[side].update(corners[side])

            views = [annotate(frames[s], corners[s], ready[s], coverage[s], s.upper())
                     for s in ("left", "right")]
            canvas = np.hstack(views)
            cv2.putText(canvas, f"pairs saved: {len(pairs)}", (10, FRAME_SIZE[1] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            if time.time() < msg_until:
                cv2.putText(canvas, msg, (FRAME_SIZE[0] - 150, FRAME_SIZE[1] - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow(WINDOW, canvas)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            save_requested = key == ord(" ") or clicked["save"]
            clicked["save"] = False
            if save_requested:
                if ready["left"] and ready["right"]:
                    idx = len(pairs)
                    rec = {"index": idx, "dt_ms": round(abs(ts["left"] - ts["right"]) * 1000, 1)}
                    for side in ("left", "right"):
                        name = f"pair_{idx:03d}_{side}.png"
                        cv2.imwrite(str(session / name), frames[side])   # raw, unannotated
                        rec[side] = name
                        coverage[side].append(corners[side])
                    pairs.append(rec)
                    msg = f"saved #{idx}"
                    print(f"saved pair {idx}  (camera time offset {rec['dt_ms']} ms)")
                else:
                    msg = "not ready"
                msg_until = time.time() + 1.0
            if key == ord("u") and pairs:
                rec = pairs.pop()
                for side in ("left", "right"):
                    (session / rec[side]).unlink(missing_ok=True)
                    coverage[side].pop()
                msg, msg_until = f"undid #{rec['index']}", time.time() + 1.0
                print(f"removed pair {rec['index']}")
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        pool.shutdown()
        for c in cams.values():
            c.stop()
            c.close()
        cv2.destroyAllWindows()
        meta = {
            "pattern_inner_corners": list(PATTERN),
            "square_mm": SQUARE_MM,
            "frame_size": list(FRAME_SIZE),
            "lens_position": LENS_POSITION,
            "left_camera": LEFT_CAM,
            "right_camera": RIGHT_CAM,
            "camera_metadata": first_meta,
            "pairs": pairs,
        }
        (session / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
        print(f"{len(pairs)} pairs saved in {session}")


if __name__ == "__main__":
    main()
