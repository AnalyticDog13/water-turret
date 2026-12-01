"""
color_tracker.py - Live red-ball tracker: camera capture + display.

All detection/tracking logic lives in tracker.py. This file only:
  1. grabs frames from the Arducam (640x480; see CAMERA_UPSIDE_DOWN),
  2. passes each frame and its sensor timestamp to RedObjectTracker,
  3. draws the result.

Run (on the Pi):
    cd ~/projects/water-turret
    ~/water-turret-env/bin/python color_tracker.py

Keep the ball OUT of view for the first ~1 s ("LEARNING"): the tracker
is memorising the empty scene. Press Q in the video window to quit.

The previous version is saved as color_tracker_v1_basic.py.
"""

import time

import cv2
from libcamera import Transform
from picamera2 import Picamera2

from tracker import LOST, TRACKING, RedObjectTracker

WIDTH, HEIGHT = 640, 480
WINDOW = "Red Object Tracker"

# Set True if the camera is physically mounted upside down (rotates the image 180 deg).
# Checked 2026-11-23: camera is now mounted right side up.
CAMERA_UPSIDE_DOWN = False

STATUS_COLORS = {            # BGR
    "LEARNING": (0, 200, 255),
    "SEARCHING": (200, 200, 200),
    "ACQUIRING": (0, 255, 255),
    "TRACKING": (0, 255, 0),
    "LOST": (0, 0, 255),
}


def open_camera() -> Picamera2:
    try:
        picam2 = Picamera2()
        # "RGB888" gives numpy arrays in B,G,R order, which is OpenCV's native order,
        # so the frame can go straight to cv2 without a color conversion.
        config = picam2.create_preview_configuration(
            main={"size": (WIDTH, HEIGHT), "format": "RGB888"},
            transform=Transform(hflip=1, vflip=1) if CAMERA_UPSIDE_DOWN else Transform(),
        )
        picam2.configure(config)
        picam2.start()
        return picam2
    except Exception as e:
        raise SystemExit(
            f"\nCould not open the camera: {e}\n"
            "Another program is probably using it. Check with:\n"
            "    pgrep -af 'python|rpicam|libcamera'\n"
            "Close the other program (e.g. an older color_tracker.py window: press Q),\n"
            "then try again. If it's the mushrooms project or test.service, ask before stopping it."
        )


def read_frame(picam2: Picamera2):
    """Return (frame, timestamp_seconds). Uses the sensor's own capture time when available."""
    request = picam2.capture_request()
    try:
        frame = request.make_array("main")        # a copy, so it stays valid after release()
        ts_ns = request.get_metadata().get("SensorTimestamp")
    finally:
        request.release()
    t = ts_ns / 1e9 if ts_ns else time.monotonic()
    return frame, t


def draw(frame, r, fps):
    status_color = STATUS_COLORS.get(r.status, (255, 255, 255))

    if r.detected and r.x is not None:
        x, y, rad = int(r.x), int(r.y), max(int(r.radius), 4)
        ring = (0, 255, 0) if r.status == TRACKING else (0, 255, 255)
        cv2.circle(frame, (x, y), rad, ring, 2)
        cv2.circle(frame, (x, y), 3, (0, 0, 255), -1)
        if r.status == TRACKING:
            # Short arrow: where the ball would be in 0.15 s at the current velocity.
            cv2.arrowedLine(frame, (x, y), (int(x + r.vx * 0.15), int(y + r.vy * 0.15)),
                            (255, 255, 0), 2, tipLength=0.3)
        text = f"({x}, {y})  v=({r.vx:+.0f}, {r.vy:+.0f}) px/s  conf {r.confidence:.2f}"
    elif r.status == LOST and r.predicted_x is not None:
        # Hollow grey circle at the predicted position. This is a guess, not a detection.
        cv2.circle(frame, (int(r.predicted_x), int(r.predicted_y)), max(int(r.radius or 10), 4),
                   (160, 160, 160), 1)
        text = f"lost for {r.time_since_seen:.2f} s"
    elif r.status == "LEARNING":
        text = "learning background - keep the ball out of view"
    else:
        text = "no target"

    cv2.putText(frame, r.status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
    cv2.putText(frame, text, (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.putText(frame, f"{fps:.1f} FPS  proc {r.proc_ms:.1f} ms", (10, HEIGHT - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)


def main():
    picam2 = open_camera()
    tracker = RedObjectTracker()
    fps, last_wall = 0.0, time.monotonic()
    print("Tracking red objects. Keep the ball out of view for ~1 s. Press Q in the window to quit.")

    try:
        while True:
            frame, t = read_frame(picam2)
            result = tracker.update(frame, t)

            now = time.monotonic()
            dt = now - last_wall
            last_wall = now
            if dt > 0:
                fps = 1.0 / dt if fps == 0 else 0.9 * fps + 0.1 / dt   # smoothed loop FPS

            draw(frame, result, fps)
            cv2.imshow(WINDOW, frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:   # window closed with X
                break
    except KeyboardInterrupt:
        pass
    finally:
        picam2.stop()
        picam2.close()          # releases the camera for other programs
        cv2.destroyAllWindows()
        print("Camera released.")


if __name__ == "__main__":
    main()
