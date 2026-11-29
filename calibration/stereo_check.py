"""Quick check that the saved stereo calibration still fits the cameras.

No checkerboard needed for the main test: it matches natural features (edges,
corners, texture) between the two rectified images. If the calibration still
fits, every matched point lies on the SAME ROW in both images (row error ~0).
A camera that shifted or twisted relative to the other shows up as a row error.

If the checkerboard is in view of both cameras, it also measures the printed
squares in 3D (should be ~24 mm), which checks the depth scale.

Run on the Pi (no display needed):
    cd ~/projects/water-turret && ~/water-turret-env/bin/python calibration/stereo_check.py

Camera only. No servos, no GPIO.
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from stereo_capture import LEFT_CAM, PATTERN, RIGHT_CAM, SQUARE_MM, grab, open_camera  # noqa: E402
from stereo_depth_test import load_calibration, lock_exposure, to_3d                   # noqa: E402

N_FRAMES = 5
PASS_MEDIAN_PX = 0.5     # median row error must be under this
PASS_P90_PX = 1.5        # 90% of matches within this


def feature_rows(left, right):
    """Row differences (yL - yR) for reliable feature matches between rectified images."""
    orb = cv2.ORB_create(3000)
    gl, gr = (cv2.cvtColor(v, cv2.COLOR_BGR2GRAY) for v in (left, right))
    kl, dl = orb.detectAndCompute(gl, None)
    kr, dr = orb.detectAndCompute(gr, None)
    if dl is None or dr is None:
        return np.array([])
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(dl, dr)
    pl = np.float32([kl[m.queryIdx].pt for m in matches])
    pr = np.float32([kr[m.trainIdx].pt for m in matches])
    keep = (pl[:, 0] - pr[:, 0] > 0.5) & (np.abs(pl[:, 1] - pr[:, 1]) < 25)   # plausible stereo pairs
    pl, pr = pl[keep], pr[keep]
    if len(pl) < 15:
        return np.array([])
    # Reject wrong matches with a geometric consistency check (fundamental matrix, RANSAC).
    # Generous threshold, so a real calibration error is not rejected as an outlier.
    _, inl = cv2.findFundamentalMat(pl, pr, cv2.FM_RANSAC, 3.0, 0.99)
    if inl is None:
        return np.array([])
    inl = inl.ravel().astype(bool)
    return pl[inl, 1] - pr[inl, 1]


def board_check(left, right, Q):
    found = {}
    for side, img in (("left", left), ("right", right)):
        ok, c = cv2.findChessboardCornersSB(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), PATTERN)
        if not ok:
            return None
        found[side] = c.reshape(-1, 2)
    cl, cr = found["left"], found["right"]
    if np.linalg.norm(cl[0] - cl[-1]) > 0 and (cl[0, 0] - cl[-1, 0]) * (cr[0, 0] - cr[-1, 0]) < 0:
        cr = cr[::-1]                                  # same corner order in both images
    rows = cl[:, 1] - cr[:, 1]
    P = np.array([to_3d(Q, x, y, x - xr) for (x, y), (xr, _) in zip(cl, cr)]).reshape(
        PATTERN[1], PATTERN[0], 3)
    sq = np.concatenate([np.linalg.norm(np.diff(P, axis=1), axis=2).ravel(),
                         np.linalg.norm(np.diff(P, axis=0), axis=2).ravel()])
    return rows, sq, float(np.median(P[..., 2]))


def main():
    maps, Q, _, _ = load_calibration()
    cams = {"left": open_camera(LEFT_CAM)}
    try:
        cams["right"] = open_camera(RIGHT_CAM)
    except Exception as e:
        cams["left"].close()
        sys.exit(f"Could not open both cameras: {e}\nIs another camera program running?")
    try:
        lock_exposure(cams)
        dys, board = [], None
        for _ in range(N_FRAMES):
            views = {}
            for s, cam in cams.items():
                frame = grab(cam)[0]
                m1, m2 = maps[s]
                views[s] = cv2.remap(frame, m1, m2, cv2.INTER_LINEAR)
            dys.append(feature_rows(views["left"], views["right"]))
            board = board or board_check(views["left"], views["right"], Q)
            time.sleep(0.3)
        cv2.imwrite(str(HERE / "captures" / "stereo_check_last.png"),
                    np.hstack([views["left"], views["right"]]))
    finally:
        for c in cams.values():
            c.stop()
            c.close()

    dy = np.concatenate(dys) if dys else np.array([])
    print("\n=== Stereo calibration check ===")
    if len(dy) < 30:
        print(f"Only {len(dy)} feature matches: point the cameras at a more textured scene.")
        return
    med, p90 = float(np.median(dy)), float(np.percentile(np.abs(dy), 90))
    within1 = float(np.mean(np.abs(dy) <= 1.0)) * 100
    ok = abs(med) < PASS_MEDIAN_PX and p90 < PASS_P90_PX
    print(f"feature matches: {len(dy)}")
    print(f"row error: median {med:+.2f} px, 90% within {p90:.2f} px, {within1:.0f}% within 1 px")
    print(f"(at calibration: 0.29 px mean on the checkerboard. Pass: |median| < {PASS_MEDIAN_PX}, "
          f"90% < {PASS_P90_PX})")
    if board:
        rows, sq, z = board
        print(f"checkerboard at {z/1000:.2f} m: row error {np.mean(np.abs(rows)):.2f} px, "
              f"squares {np.mean(sq):.2f} +/- {np.std(sq):.2f} mm (printed {SQUARE_MM} mm)")
    else:
        print("checkerboard not in view of both cameras (optional scale check skipped)")
    print("RESULT:", "PASS: calibration still fits" if ok else
          "FAIL: cameras moved relative to each other. Recapture + recalibrate.")


if __name__ == "__main__":
    main()
