"""Servo repeatability test: does the turret return to the same spot every time?

Visits a few fixed poses (far wall) many times, each time after a jump to a random
other pose, and measures where the laser dot lands in the LEFT image. Two ways
of arriving are compared:
    from below  - stop 3 deg short (lower pan and tilt), then finish (what the tools do)
    from above  - stop 3 deg past, then come back
Spread within one method = random scatter (deadband, gear play).
Difference between methods = hysteresis (backlash).
1 px in the image is about 0.104 deg.

Run on the Pi (servos MOVE, laser sweeps the wall, keep people out of the way):
    cd ~/projects/water-turret && ~/water-turret-env/bin/python calibration/servo_repeat_test.py \
        calibration/captures/turret_XXXX.json [--reps 4]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from turret_calibrate import (APPROACH_DEG, LIMITS, SETTLE_S, Laser, Stereo, Turret,  # noqa: E402
                              measure_dot)

DEG_PER_PX = 0.104
N_POSES = 5


def arrive(turret, pan, tilt, side):
    s = -1 if side == "below" else 1
    turret._ramp(float(np.clip(pan + s * APPROACH_DEG, *LIMITS)),
                 float(np.clip(tilt + s * APPROACH_DEG, *LIMITS)))
    turret._ramp(pan, tilt)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    samples = json.loads(Path(sys.argv[1]).read_text())["samples"]
    reps = int(sys.argv[sys.argv.index("--reps") + 1]) if "--reps" in sys.argv else 4
    far = [s for s in samples if np.linalg.norm(s["P"]) > 3000]
    far.sort(key=lambda s: s["pan"])
    poses = [(far[i]["pan"], far[i]["tilt"]) for i in np.linspace(0, len(far) - 1, N_POSES).astype(int)]
    rng = np.random.default_rng(0)
    pans = [s["pan"] for s in samples]
    tilts = [s["tilt"] for s in samples]

    stereo, laser, turret = Stereo(), Laser(), Turret()
    res = {(i, side): [] for i in range(len(poses)) for side in ("below", "above")}
    try:
        turret.move(*poses[0])
        for r in range(reps):
            for i, (p, t) in enumerate(poses):
                for side in ("below", "above"):
                    turret.move(rng.uniform(min(pans), max(pans)), rng.uniform(min(tilts), max(tilts)))
                    arrive(turret, p, t, side)
                    time.sleep(SETTLE_S)
                    got, why, _ = measure_dot(stereo, laser)
                    if got is None:
                        print(f"  rep {r + 1} pose {i + 1} {side}: not measured ({why})")
                        continue
                    res[(i, side)].append(got["left_xy"])
                    print(f"  rep {r + 1} pose {i + 1} (pan {p:.1f}, tilt {t:.1f}) from {side}: "
                          f"x {got['left_xy'][0]:.1f}  y {got['left_xy'][1]:.1f}")
    finally:
        laser.close()
        stereo.close()

    print("\n=== repeatability (degrees, 1 px = 0.104 deg) ===")
    scat, hyst = [], []
    for i, (p, t) in enumerate(poses):
        b, a = np.array(res[(i, "below")]), np.array(res[(i, "above")])
        line = f"pose {i + 1} pan {p:5.1f} tilt {t:5.1f}:"
        for nm, arr in (("below", b), ("above", a)):
            if len(arr) >= 2:
                sd = arr.std(axis=0) * DEG_PER_PX
                rad = np.max(np.linalg.norm(arr - arr.mean(axis=0), axis=1)) * DEG_PER_PX
                scat.append(np.hypot(*sd))
                line += f"  {nm}: scatter sd x {sd[0]:.2f} y {sd[1]:.2f}, worst {rad:.2f}"
        if len(a) and len(b):
            d = (a.mean(axis=0) - b.mean(axis=0)) * DEG_PER_PX
            hyst.append(d)
            line += f"  | above minus below: x {d[0]:+.2f} y {d[1]:+.2f}"
        print(line)
    if scat:
        print(f"typical scatter (same approach): {np.median(scat):.2f} deg")
    if hyst:
        h = np.array(hyst)
        print(f"typical hysteresis (above vs below): x {np.median(h[:, 0]):+.2f}  y {np.median(h[:, 1]):+.2f} deg")
    out = HERE / "captures" / f"servo_repeat_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps({"poses": poses, "results": {f"{i}_{s}": v for (i, s), v in res.items()}},
                              indent=1))
    print(f"saved {out.name}")


if __name__ == "__main__":
    main()
