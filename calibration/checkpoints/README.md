# Calibration checkpoints

Known-good calibration data, kept in git so a good state can be restored.

| File | What |
|---|---|
| `turret_calib_indoor_20261128.json` | Turret-to-camera calibration from the indoor random-order sweep (2026-11-28 20:08). Aim test: median 0.27° (≈1.2 cm at 3.5 m). Valid only for the **indoor rig state**: laser taped on top of the tilt stage, no hose or nozzle. |
| `turret_samples_indoor_20261128.json` | The 114 laser samples it was fitted from (load with `turret_calibrate.py --load`, or refit with `turret_model.fit`). |

The stereo calibration that goes with it is `calibration/stereo_calib.npz` / `.json`
(commit `01ef6ec`, 2026-11-28).

To restore on the Pi (only meaningful if the hardware is back in that state):
```
cp calibration/checkpoints/turret_calib_indoor_20261128.json calibration/turret_calib.json
```
