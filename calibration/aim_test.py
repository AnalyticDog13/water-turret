"""Aim accuracy test across the view (no clicking needed).

Picks known surface points (3D laser dots measured during calibration sweeps) spread
from the far left to the far right, aims the turret at each with the saved
calibration, fires the laser, and measures where the dot actually lands. Prints
the miss for each target and a summary by pan angle (center vs. sides).

Run on the Pi (servos MOVE and the laser sweeps the room, keep people out of the way):
    cd ~/projects/water-turret && ~/water-turret-env/bin/python calibration/aim_test.py \
        calibration/captures/turret_XXXX.json [--per-bin 3] [--replay]

--replay skips the model: it sends the servos to the exact (pan, tilt) recorded
for each calibration sample and checks the dot lands where it did then. Large
misses mean the hardware changed (laser shifted, rig bumped, servo drift); small
ones mean any aiming error comes from the model.

Camera, servos and laser only. No valve.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import turret_model as tm                                                  # noqa: E402
from turret_calibrate import CALIB_OUT, SETTLE_S, Laser, Stereo, Turret, measure_dot  # noqa: E402

N_BINS = 9


def pick_targets(samples, per_bin, rng):
    pans = np.array([s["pan"] for s in samples])
    edges = np.linspace(pans.min(), pans.max() + 1e-6, N_BINS + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        idx = np.flatnonzero((pans >= lo) & (pans < hi))
        if len(idx):
            out += [samples[i] for i in rng.choice(idx, min(per_bin, len(idx)), replace=False)]
    return out


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    samples = json.loads(Path(sys.argv[1]).read_text())["samples"]
    per_bin = int(sys.argv[sys.argv.index("--per-bin") + 1]) if "--per-bin" in sys.argv else 3
    model = tm.load(CALIB_OUT)
    params = model["params"]
    pan0 = params[6]
    replay = "--replay" in sys.argv
    targets = pick_targets(samples, per_bin, np.random.default_rng(2 if replay else 1))
    print(f"{len(targets)} targets, calibration RMS {model['rms_mm']:.1f} mm, "
          f"straight ahead = pan cmd {pan0:.1f}")

    stereo, laser, turret = Stereo(), Laser(), Turret()
    rows = []
    try:
        for k, s in enumerate(targets):
            P = np.array(s["P"])
            if replay:
                pan, tilt, clamped = s["pan"], s["tilt"], False
            else:
                pan, tilt, _, clamped = tm.aim(params, P)
            if clamped:
                continue
            turret.move(pan, tilt, approach=True)
            time.sleep(SETTLE_S)
            got, why, _ = measure_dot(stereo, laser)
            if got is None:
                print(f"  {k + 1:2d} pan {pan:5.1f} tilt {tilt:5.1f}: not measured ({why})")
                continue
            v = np.array(got["P"]) - P
            sight = P / np.linalg.norm(P)
            miss = float(np.linalg.norm(v - (v @ sight) * sight))
            deg = float(np.degrees(miss / np.linalg.norm(P)))
            dx, dy = (np.array(got["left_xy"]) - np.array(s["left_xy"])).tolist()
            rows.append((pan, tilt, s["left_xy"][0], np.linalg.norm(P), miss, deg, dx, dy))
            print(f"  {k + 1:2d} pan {pan:5.1f} tilt {tilt:5.1f} x {s['left_xy'][0]:3.0f}px "
                  f"at {np.linalg.norm(P) / 1000:.2f} m: missed {miss / 10:4.1f} cm ({deg:.2f} deg)"
                  f"  dot moved {dx:+.1f}, {dy:+.1f} px")
    finally:
        laser.close()
        stereo.close()

    if not rows:
        return
    a = np.array(rows)
    off = np.abs(a[:, 0] - pan0)
    print("\nmiss by pan angle from straight ahead (median):")
    for lo, hi in ((0, 10), (10, 20), (20, 30), (30, 60)):
        m = (off >= lo) & (off < hi)
        if m.any():
            print(f"  {lo:2d}-{hi:2d} deg off center: n={m.sum():2d}  {np.median(a[m, 4]) / 10:.1f} cm  "
                  f"({np.median(a[m, 5]):.2f} deg)")
    print(f"correlation(off-center, miss deg) = {np.corrcoef(off, a[:, 5])[0, 1]:+.2f}")
    print(f"median dot shift in image: {np.median(a[:, 6]):+.1f} px right, {np.median(a[:, 7]):+.1f} px down"
          " (a consistent shift = something moved)")
    out = HERE / "captures" / f"aim_test_{'replay_' if replay else ''}{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps({"columns": ["pan", "tilt", "x_px", "range_mm", "miss_mm", "miss_deg", "dx_px", "dy_px"],
                               "replay": replay,
                               "rows": a.round(3).tolist()}, indent=1))
    print(f"saved {out.name}")


if __name__ == "__main__":
    main()
