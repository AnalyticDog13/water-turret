"""Unattended calibration sweep that moves the way aiming does.

The grid points are visited in RANDOM order, so every point is reached after a
big jump with the same paused approach from below that click-to-aim and tracking
use. The model then learns the servos' aim-time behavior. (A serpentine sweep
in small steps settled 0.5-0.8 deg differently: see servo_repeat_test.py.)

Saves the samples as captures/turret_<time>.json (same format as
turret_calibrate.py, so --load works) and, unless --no-fit, fits them and saves
calibration/turret_calib.json (the previous one is backed up in captures/).

Run on the Pi (servos MOVE and the laser sweeps the room, keep people out of the way):
    cd ~/projects/water-turret && ~/water-turret-env/bin/python calibration/auto_sweep.py \
        PAN_LO PAN_HI TILT_LO TILT_HI [--n 12] [--no-fit]

Extra options:
    --usable N       instead of a grid: random poses in the box until N usable points
                     (gives up after 4*N attempts). Good for topping up a region.
    --also F1 F2..   earlier session files to include in the fit (same rig setup only)
    --max-exposure-us N   cap the exposure (e.g. 15000 at night, so bright near
                     surfaces don't saturate the red channel and hide the dot)
"""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import turret_model as tm                                                        # noqa: E402
from turret_calibrate import CALIB_OUT, OUT_DIR, SETTLE_S, Laser, Stereo, Turret, measure_dot  # noqa: E402


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) < 4:
        sys.exit(__doc__)
    p_lo, p_hi, t_lo, t_hi = map(float, args[:4])
    n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 12
    rng = np.random.default_rng()
    usable = int(sys.argv[sys.argv.index("--usable") + 1]) if "--usable" in sys.argv else None
    if usable:
        grid = [(rng.uniform(p_lo, p_hi), rng.uniform(t_lo, t_hi)) for _ in range(4 * usable)]
    else:
        grid = [(p, t) for p in np.linspace(p_lo, p_hi, n) for t in np.linspace(t_lo, t_hi, n)]
    order = rng.permutation(len(grid))
    also = []
    if "--also" in sys.argv:
        for f in sys.argv[sys.argv.index("--also") + 1:]:
            if f.startswith("--"):
                break
            also += json.loads(Path(f).read_text())["samples"]
    OUT_DIR.mkdir(exist_ok=True)
    session = OUT_DIR / f"turret_{time.strftime('%Y%m%d_%H%M%S')}.json"
    print(f"{len(grid)} points, random order, saving to {session.name}")

    stereo, laser, turret = Stereo(), Laser(), Turret()
    if "--max-exposure-us" in sys.argv:
        from stereo_depth_test import lock_exposure
        lock_exposure(stereo.cams, max_exposure_us=float(sys.argv[sys.argv.index("--max-exposure-us") + 1]))
    samples, t0 = [], time.time()
    try:
        for k, i in enumerate(order):
            p, t = grid[i]
            turret.move(p, t, approach=True)
            time.sleep(SETTLE_S)
            s, why, _ = measure_dot(stereo, laser)
            if s is None:
                print(f"  {k + 1}/{len(grid)} pan {p:.1f} tilt {t:.1f}: skipped ({why})")
                continue
            s.update({"pan": float(p), "tilt": float(t), "t": time.time()})
            samples.append(s)
            session.write_text(json.dumps({"samples": samples}, indent=1))
            print(f"  {k + 1}/{len(grid)} pan {p:.1f} tilt {t:.1f}: Z {s['P'][2] / 1000:.2f} m")
            if usable and len(samples) >= usable:
                break
    finally:
        laser.close()
        stereo.close()
    print(f"sweep done: {len(samples)}/{len(grid)} points in {(time.time() - t0) / 60:.1f} min")

    if "--no-fit" in sys.argv or len(samples) + len(also) < 8:
        return
    if also:
        print(f"fitting {len(samples)} new + {len(also)} earlier samples")
    result = tm.fit(samples + also)
    print("\n" + tm.describe(result))
    if CALIB_OUT.exists():
        backup = OUT_DIR / f"turret_calib_before_{session.stem[7:]}.json"
        shutil.copy(CALIB_OUT, backup)
        print(f"previous calibration backed up to {backup.name}")
    tm.save(CALIB_OUT, result, {"created": time.strftime("%Y-%m-%d %H:%M:%S"),
                                "sessions": [session.name], "method": "auto_sweep random order"})
    print(f"saved {CALIB_OUT.name}")


if __name__ == "__main__":
    main()
