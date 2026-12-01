"""Profile the tracker's detection step on live frames (camera only, no servos/laser).

Hold the target in view while it runs (~5 s). Prints where the time goes.
    cd ~/projects/water-turret && ~/water-turret-env/bin/python tracking/profile_detect.py
"""
import cProfile
import json
import pstats
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tracking"))
import turret_track as tt                                  # noqa: E402

stereo = tt.Stereo()
tt.STEREO_Q[0] = stereo.Q
tt.lock_exposure(stereo.cams, max_exposure_us=tt.MAX_EXPOSURE_US)
trackers = {"left": tt.RedObjectTracker(), "right": tt.RedObjectTracker()}
color = json.loads(tt.COLOR_FILE.read_text()) if tt.COLOR_FILE.exists() else {"samples": []}
frames = []
while len(frames) < 120:                                   # ~220 MB: keep well under the Pi's RAM
    frames.append(stereo.views())
stereo.close()
print(f"captured {len(frames)} frame pairs")

found = 0
prof = cProfile.Profile()
t0 = time.perf_counter()
prof.enable()
for v in frames:
    f, _ = tt.find_target(v, trackers, stereo.max_disp, None, color, stereo.f_px)
    found += f is not None
prof.disable()
dt = (time.perf_counter() - t0) / len(frames) * 1000
print(f"find_target: {dt:.1f} ms/frame average, target found in {found}/{len(frames)} frames")
pstats.Stats(prof).sort_stats("tottime").print_stats(12)
