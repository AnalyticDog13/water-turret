"""Stereo calibration from checkerboard pairs saved by stereo_capture.py.

Pipeline (the standard two-step approach):
  1. Find checkerboard corners precisely in every saved image (full resolution,
     sub-pixel).
  2. Calibrate each camera on its own (cv2.calibrateCamera): focal length,
     optical center and lens distortion. Views with unusually high error are
     dropped and the camera is recalibrated.
  3. Stereo calibration (cv2.stereoCalibrate) with those lens models held fixed:
     solves the rotation R and translation T from the left camera to the right.
  4. Rectification (cv2.stereoRectify): warps that make both cameras behave
     like perfectly parallel, level cameras, so depth = f * B / disparity.
  5. Sanity checks: reprojection error, baseline vs the tape measure, row
     alignment after rectification, and the 24 mm squares measured in 3D.

Run on the Pi (no display needed):
    cd ~/projects/water-turret && ~/water-turret-env/bin/python calibration/stereo_calibrate.py

Uses every session in calibration/captures/ (or pass session folders as args).
Writes calibration/stereo_calib.npz (for code) and stereo_calib.json (readable),
plus calibration/captures/rectified_check.png for a visual check.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
CAPTURES = HERE / "captures"
OUT_NPZ = HERE / "stereo_calib.npz"
OUT_JSON = HERE / "stereo_calib.json"
CHECK_IMG = CAPTURES / "rectified_check.png"

TAPE_BASELINE_MM = 195.0               # hand-measured lens spacing, for comparison only
OUTLIER_FACTOR = 2.5                 # drop views with error > this x median ...
OUTLIER_MIN_PX = 0.5                 # ... but never drop views under this error
CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)


# --------------------------------------------------------------------------- #
# Loading and corner detection
# --------------------------------------------------------------------------- #
def load_sessions(dirs):
    """Collect (left_path, right_path) pairs and check sessions are compatible."""
    pairs, settings = [], None
    for d in dirs:
        meta_path = d / "meta.json"
        if not meta_path.exists():
            print(f"  skip {d.name}: no meta.json")
            continue
        meta = json.loads(meta_path.read_text())
        s = (tuple(meta["pattern_inner_corners"]), float(meta["square_mm"]),
             tuple(meta["frame_size"]), float(meta["lens_position"]))
        if settings is None:
            settings = s
        elif s != settings:
            sys.exit(f"Session {d.name} has different settings {s} vs {settings}; "
                     "calibrate them separately.")
        for rec in meta["pairs"]:
            l, r = d / rec["left"], d / rec["right"]
            if l.exists() and r.exists():
                pairs.append((l, r))
    if settings is None:
        sys.exit("No capture sessions found.")
    return pairs, settings


def canonical(corners):
    """Make corner ordering consistent (first corner top-left-ish).

    A 9x6 grid looks the same rotated 180 degrees, so the detector may number
    the corners from either end. Left and right images MUST agree, so always
    put corner 0 at the upper-left end of the grid.
    """
    c = corners.reshape(-1, 2)
    if np.dot(c[-1] - c[0], (1.0, 1.0)) < 0:
        c = c[::-1]
    return np.ascontiguousarray(c.reshape(-1, 1, 2), dtype=np.float32)


def detect(path, pattern):
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    ok, corners = cv2.findChessboardCornersSB(
        gray, pattern, cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    if not ok:  # fall back to the classic detector + sub-pixel refinement
        ok, corners = cv2.findChessboardCorners(
            gray, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        if ok:
            corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), CRITERIA)
    return canonical(corners) if ok else None


def board_points(pattern, square_mm):
    cols, rows = pattern
    grid = np.zeros((rows * cols, 3), np.float32)
    grid[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_mm
    return grid


# --------------------------------------------------------------------------- #
# Calibration steps
# --------------------------------------------------------------------------- #
def per_view_errors(obj, img_pts, K, D, rvecs, tvecs):
    errs = []
    for o, p, rv, tv in zip(obj, img_pts, rvecs, tvecs):
        proj, _ = cv2.projectPoints(o, rv, tv, K, D)
        errs.append(float(np.sqrt(np.mean(np.sum((proj - p) ** 2, axis=2)))))
    return np.array(errs)


def calibrate_single(name, obj, img_pts, size):
    """Calibrate one camera, dropping outlier views once. Returns K, D, rms, kept mask."""
    keep = np.ones(len(img_pts), bool)
    for attempt in range(2):
        o = [obj[i] for i in np.flatnonzero(keep)]
        p = [img_pts[i] for i in np.flatnonzero(keep)]
        rms, K, D, rv, tv = cv2.calibrateCamera(o, p, size, None, None, criteria=CRITERIA)
        errs = per_view_errors(o, p, K, D, rv, tv)
        limit = max(OUTLIER_MIN_PX, OUTLIER_FACTOR * float(np.median(errs)))
        bad = errs > limit
        if attempt == 0 and bad.any():
            idx = np.flatnonzero(keep)[bad]
            print(f"  {name}: dropping {len(idx)} outlier view(s) "
                  f"(error > {limit:.2f} px): {idx.tolist()}")
            keep[idx] = False
            continue
        break
    print(f"  {name}: RMS reprojection error {rms:.3f} px over {keep.sum()} views; "
          f"fx={K[0,0]:.1f} fy={K[1,1]:.1f} cx={K[0,2]:.1f} cy={K[1,2]:.1f}")
    return K, D, rms, keep


def rectified_row_error(ptsL, ptsR, KL, DL, KR, DR, R1, R2, P1, P2):
    """Mean |y_left - y_right| of matching corners after rectification (px)."""
    dys = []
    for pl, pr in zip(ptsL, ptsR):
        ul = cv2.undistortPoints(pl, KL, DL, R=R1, P=P1).reshape(-1, 2)
        ur = cv2.undistortPoints(pr, KR, DR, R=R2, P=P2).reshape(-1, 2)
        dys.append(np.abs(ul[:, 1] - ur[:, 1]))
    dys = np.concatenate(dys)
    return float(np.mean(dys)), float(np.percentile(dys, 95))


def triangulated_square_size(ptsL, ptsR, KL, DL, KR, DR, R1, R2, P1, P2, pattern):
    """Triangulate every corner and measure neighbor spacing in mm (should be 24)."""
    cols, rows = pattern
    sizes, depths = [], []
    for pl, pr in zip(ptsL, ptsR):
        ul = cv2.undistortPoints(pl, KL, DL, R=R1, P=P1).reshape(-1, 2).T
        ur = cv2.undistortPoints(pr, KR, DR, R=R2, P=P2).reshape(-1, 2).T
        X = cv2.triangulatePoints(P1, P2, ul, ur)
        X = (X[:3] / X[3]).T.reshape(rows, cols, 3)
        sizes.append(np.linalg.norm(np.diff(X, axis=1), axis=2).ravel())
        sizes.append(np.linalg.norm(np.diff(X, axis=0), axis=2).ravel())
        depths.append(float(np.mean(X[..., 2])))
    sizes = np.concatenate(sizes)
    return float(np.mean(sizes)), float(np.std(sizes)), depths


def save_check_image(left_path, right_path, maps, size):
    imgs = []
    for path, (m1, m2) in zip((left_path, right_path), maps):
        imgs.append(cv2.remap(cv2.imread(str(path)), m1, m2, cv2.INTER_LINEAR))
    canvas = np.hstack(imgs)
    for y in range(20, size[1], 30):
        cv2.line(canvas, (0, y), (canvas.shape[1] - 1, y), (0, 255, 0), 1)
    cv2.imwrite(str(CHECK_IMG), canvas)


# --------------------------------------------------------------------------- #
def main():
    dirs = [Path(a) for a in sys.argv[1:]] or sorted(p for p in CAPTURES.iterdir() if p.is_dir())
    pairs, (pattern, square_mm, size, lens_pos) = load_sessions(dirs)
    print(f"{len(pairs)} saved pairs from {len(dirs)} session(s); board {pattern} "
          f"inner corners, {square_mm} mm squares, {size[0]}x{size[1]}, focus {lens_pos}")

    # 1. Corners
    objp = board_points(pattern, square_mm)
    obj, ptsL, ptsR, used = [], [], [], []
    for l, r in pairs:
        cl, cr = detect(l, pattern), detect(r, pattern)
        if cl is None or cr is None:
            print(f"  skip {l.parent.name}/{l.name}: board not found in "
                  f"{'left' if cl is None else 'right'} image")
            continue
        obj.append(objp); ptsL.append(cl); ptsR.append(cr); used.append(l)
    print(f"{len(used)} pairs with the board found in both images\n")

    # 2. Each camera on its own
    print("Step 1: single-camera calibration")
    KL, DL, rmsL, keepL = calibrate_single("left ", obj, ptsL, size)
    KR, DR, rmsR, keepR = calibrate_single("right", obj, ptsR, size)
    keep = keepL & keepR
    obj = [o for o, k in zip(obj, keep) if k]
    ptsL = [p for p, k in zip(ptsL, keep) if k]
    ptsR = [p for p, k in zip(ptsR, keep) if k]
    used = [u for u, k in zip(used, keep) if k]

    # 3. Stereo (lens models fixed)
    print("\nStep 2: stereo calibration")
    rms, KL, DL, KR, DR, R, T, E, F = cv2.stereoCalibrate(
        obj, ptsL, ptsR, KL, DL, KR, DR, size,
        flags=cv2.CALIB_FIX_INTRINSIC, criteria=CRITERIA)
    baseline = float(np.linalg.norm(T))
    angles = np.degrees(cv2.Rodrigues(R)[0].ravel())
    print(f"  stereo RMS reprojection error {rms:.3f} px over {len(used)} pairs")
    print(f"  baseline {baseline:.1f} mm (tape measure: {TAPE_BASELINE_MM:.0f} mm)")
    print(f"  T = [{T[0,0]:.1f}, {T[1,0]:.1f}, {T[2,0]:.1f}] mm (x = sideways, y = down, z = forward)")
    print(f"  rotation between cameras (deg): about x (tilt) {angles[0]:+.2f}, "
          f"about y (toe-in/out) {angles[1]:+.2f}, about z (roll) {angles[2]:+.2f}")

    # 4. Rectification
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        KL, DL, KR, DR, size, R, T, alpha=0)
    maps = [cv2.initUndistortRectifyMap(KL, DL, R1, P1, size, cv2.CV_16SC2),
            cv2.initUndistortRectifyMap(KR, DR, R2, P2, size, cv2.CV_16SC2)]
    f_rect = float(P1[0, 0])

    # 5. Checks
    print("\nChecks")
    dy_mean, dy_95 = rectified_row_error(ptsL, ptsR, KL, DL, KR, DR, R1, R2, P1, P2)
    print(f"  row alignment after rectification: mean {dy_mean:.2f} px, 95% < {dy_95:.2f} px "
          "(want < ~0.5 px)")
    sq_mean, sq_std, depths = triangulated_square_size(
        ptsL, ptsR, KL, DL, KR, DR, R1, R2, P1, P2, pattern)
    print(f"  squares measured in 3D: {sq_mean:.2f} +/- {sq_std:.2f} mm (true {square_mm} mm)")
    print(f"  board distances in data: {min(depths)/1000:.2f}-{max(depths)/1000:.2f} m")
    print(f"  rectified focal length {f_rect:.1f} px -> depth = {f_rect * baseline / 1000:.1f} / "
          "disparity_px  (metres)")
    for z in (1.0, 2.0, 3.0, 5.0):
        d = f_rect * baseline / (z * 1000)
        dz_mm = (z * 1000) ** 2 / (f_rect * baseline)    # mm of depth per 1 px of disparity
        print(f"    at {z:.0f} m: disparity {d:5.1f} px; each 1 px of disparity error = "
              f"{dz_mm:.0f} mm of depth")

    save_check_image(used[0], Path(str(used[0]).replace("_left", "_right")), maps, size)
    print(f"\n  rectified example: {CHECK_IMG}")

    # Save
    np.savez(OUT_NPZ, KL=KL, DL=DL, KR=KR, DR=DR, R=R, T=T, E=E, F=F,
             R1=R1, R2=R2, P1=P1, P2=P2, Q=Q, image_size=np.array(size),
             lens_position=lens_pos, left_camera=1, right_camera=0)
    summary = {
        "image_size": list(size), "lens_position": lens_pos,
        "left_camera": 1, "right_camera": 0, "pairs_used": len(used),
        "rms_left_px": round(rmsL, 4), "rms_right_px": round(rmsR, 4),
        "rms_stereo_px": round(rms, 4), "baseline_mm": round(baseline, 2),
        "rotation_deg_xyz": [round(float(a), 3) for a in angles],
        "rectified_row_error_px": round(dy_mean, 3),
        "triangulated_square_mm": [round(sq_mean, 3), round(sq_std, 3)],
        "rectified_focal_px": round(f_rect, 2),
        "KL": KL.tolist(), "DL": DL.ravel().tolist(),
        "KR": KR.tolist(), "DR": DR.ravel().tolist(),
        "R": R.tolist(), "T_mm": T.ravel().tolist(),
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"Saved {OUT_NPZ.name} and {OUT_JSON.name}")


if __name__ == "__main__":
    main()
