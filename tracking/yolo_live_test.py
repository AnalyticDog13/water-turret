"""Live YOLO test on both cameras: does it see a ball, and how far away is it?

Runs YOLO11n (NCNN, 320 px) on the left and right rectified views. Draws every
detection, highlights "sports ball" (green), pairs left/right balls on the same
row and shows their distance from stereo. Camera only: no servos, no laser, no valve.

Logged to tracking/logs/yolo_<time>.jsonl (one line per frame with ball
detections, plus fps and the Pi's power/throttle status every few seconds).

Keys: Q/Esc quit.   Run on the Pi desktop:
    cd ~/projects/water-turret && ~/water-turret-env/bin/python tracking/yolo_live_test.py
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "calibration"))
sys.path.insert(0, str(ROOT))
from stereo_depth_test import to_3d   # noqa: E402
from turret_calibrate import Stereo   # noqa: E402

MODEL = ROOT / "tracking" / "models" / "yolo11n_320_ncnn_model"   # exported at 320 (fixed shape)
IMGSZ = 320
CONF = 0.25
BALL = "sports ball"
LOG_DIR = ROOT / "tracking" / "logs"
WINDOW = "YOLO live test (Q quit)"


def throttle_status():
    try:
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True,
                             timeout=2).stdout
        v = int(out.strip().split("=")[1], 16)
        return {"undervoltage_now": bool(v & 1), "throttled_now": bool(v & 4), "raw": hex(v)}
    except Exception:                                       # noqa: BLE001
        return None


def detect(model, img):
    r = model.predict(img, imgsz=IMGSZ, conf=CONF, verbose=False)[0]
    out = []
    for (x0, y0, x1, y1), c, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(),
                                      r.boxes.cls.tolist()):
        out.append({"name": r.names[int(k)], "conf": round(c, 2),
                    "box": [round(x0), round(y0), round(x1), round(y1)]})
    return out


def pair_balls(left, right, Q):
    """Match left/right balls on the same row with similar size -> distance."""
    res = []
    for a in (d for d in left if d["name"] == BALL):
        ax, ay = (a["box"][0] + a["box"][2]) / 2, (a["box"][1] + a["box"][3]) / 2
        aw = a["box"][2] - a["box"][0]
        best = None
        for b in (d for d in right if d["name"] == BALL):
            bx, by = (b["box"][0] + b["box"][2]) / 2, (b["box"][1] + b["box"][3]) / 2
            bw = b["box"][2] - b["box"][0]
            d = ax - bx
            if d > 0.5 and abs(ay - by) < 15 and 0.6 < bw / max(aw, 1) < 1.6:
                if best is None or abs(ay - by) < best[1]:
                    best = (d, abs(ay - by))
        P = to_3d(Q, ax, ay, best[0]) if best else None
        res.append({"conf": a["conf"], "center": [round(ax), round(ay)], "width_px": aw,
                    "dist_m": None if P is None else round(float(np.linalg.norm(P)) / 1000, 2)})
    return res


def main():
    from ultralytics import YOLO
    model = YOLO(str(MODEL), task="detect")
    stereo = Stereo()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = open(LOG_DIR / f"yolo_{time.strftime('%Y%m%d_%H%M%S')}.jsonl", "w", buffering=1)
    fps, t_prev, t_thr, thr = 0.0, time.time(), 0.0, None
    cv2.namedWindow(WINDOW)
    try:
        while True:
            views = stereo.views()
            dets = {s: detect(model, views[s]) for s in ("left", "right")}
            balls = pair_balls(dets["left"], dets["right"], stereo.Q)
            now = time.time()
            fps = 0.8 * fps + 0.2 / max(1e-3, now - t_prev)
            t_prev = now
            rec = {"t": round(now, 3), "fps": round(fps, 1), "balls": balls,
                   "n_ball_right": sum(d["name"] == BALL for d in dets["right"]),
                   "other": sorted({d["name"] for d in dets["left"] if d["name"] != BALL})}
            if now - t_thr > 3:
                thr, t_thr = throttle_status(), now
                rec["power"] = thr
            log.write(json.dumps(rec) + "\n")

            canvas = []
            for s in ("left", "right"):
                img = views[s].copy()
                for d in dets[s]:
                    x0, y0, x1, y1 = d["box"]
                    col = (0, 255, 0) if d["name"] == BALL else (160, 160, 160)
                    cv2.rectangle(img, (x0, y0), (x1, y1), col, 2 if d["name"] == BALL else 1)
                    cv2.putText(img, f"{d['name']} {d['conf']:.2f}", (x0, max(12, y0 - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
                canvas.append(img)
            canvas = np.hstack(canvas)
            for b in balls:
                if b["dist_m"]:
                    cv2.putText(canvas, f"{b['dist_m']:.2f} m", (b["center"][0] - 20, b["center"][1] + 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 26), (0, 0, 0), -1)
            pw = "power ?" if thr is None else ("UNDERVOLTAGE" if thr["undervoltage_now"] else "power ok") \
                + (" THROTTLED" if thr and thr["throttled_now"] else "")
            cv2.putText(canvas, f"YOLO11n ncnn {IMGSZ}px  {fps:.1f} fps  balls: {len(balls)}  {pw}",
                        (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            cv2.imshow(WINDOW, canvas)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        log.close()
        stereo.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
