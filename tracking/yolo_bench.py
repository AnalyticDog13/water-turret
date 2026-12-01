"""Benchmark YOLO speed on the Pi (no cameras needed, no servos, no GPIO).

Runs YOLO11n on a saved stereo frame at several input sizes, with plain PyTorch
and with an NCNN export (usually much faster on ARM CPUs), and reports the
detection rate for one camera and for a stereo pair (two images per update).

    cd ~/projects/water-turret && ~/water-turret-env/bin/python tracking/yolo_bench.py
"""
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
IMG = ROOT / "calibration" / "captures" / "stereo_check_last.png"
MODEL_DIR = ROOT / "tracking" / "models"
N_RUNS = 20


def bench(model, img, size):
    for _ in range(3):                                   # warm-up
        model.predict(img, imgsz=size, verbose=False)
    t0 = time.perf_counter()
    for _ in range(N_RUNS):
        res = model.predict(img, imgsz=size, verbose=False)
    dt = (time.perf_counter() - t0) / N_RUNS
    names = res[0].names
    found = [names[int(c)] for c in res[0].boxes.cls.tolist()]
    return dt, found


def main():
    from ultralytics import YOLO
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    frame = cv2.imread(str(IMG))
    img = frame[:, :640] if frame is not None else np.zeros((480, 640, 3), np.uint8)
    pt = YOLO(str(MODEL_DIR / "yolo11n.pt"))
    rows = []
    for size in (320, 480, 640):
        dt, found = bench(pt, img, size)
        rows.append(("pytorch", size, dt, found))
        print(f"pytorch imgsz {size}: {dt * 1000:.0f} ms/image", flush=True)
    for size in (320, 640):
        try:
            import shutil
            dest = MODEL_DIR / f"yolo11n_{size}_ncnn_model"      # one folder per size:
            path = pt.export(format="ncnn", imgsz=size, verbose=False)  # the shape is fixed
            shutil.rmtree(dest, ignore_errors=True)
            shutil.move(path, dest)
            nc = YOLO(str(dest), task="detect")
            dt, found = bench(nc, img, size)
            rows.append(("ncnn", size, dt, found))
            print(f"ncnn imgsz {size}: {dt * 1000:.0f} ms/image", flush=True)
        except Exception as e:                           # noqa: BLE001
            print(f"ncnn imgsz {size}: export/run failed: {e}", flush=True)

    print("\n=== YOLO11n on this Pi ===")
    print(f"{'backend':8s} {'size':>4s} {'ms/img':>7s} {'1 cam fps':>9s} {'stereo fps':>10s}  objects seen")
    for b, s, dt, found in rows:
        print(f"{b:8s} {s:4d} {dt * 1000:7.0f} {1 / dt:9.1f} {1 / (2 * dt):10.1f}  {', '.join(found) or '-'}")


if __name__ == "__main__":
    main()
