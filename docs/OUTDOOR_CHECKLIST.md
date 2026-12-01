# Outdoor Setup Checklist

Run this **every time the rig is set up outside** (or anywhere new) before
trusting tracking, depth, or aiming. Calibration should survive the move if
nothing physically shifted, but this verifies it.

## 1. Physical check (before power-on)
- [ ] The two cameras haven't shifted on the board (no bumps or loose mounts during transport).
- [ ] The camera board pivot is still locked, and the camera board and turret haven't moved relative to each other.
- [ ] Camera ribbons are seated (shut down before touching them). The CAM/DISP 0 latch is still taped.
- [ ] Base leveled (bubble level), if ballistics or aiming accuracy matters.
- [ ] Cameras aren't pointed at the sun. Watch for glare and lens flare.

## 2. Cameras detected
```
rpicam-hello --list-cameras        # expect two imx708_wide (ports 0 and 1)
```

## 3. Stereo calibration still valid (quick check, no recalibration)
```
cd ~/projects/water-turret && ~/water-turret-env/bin/python calibration/stereo_check.py
```
About 20 s, no checkerboard needed (it matches natural texture). PASS = median row error
< 0.5 px (0.14 px at the 2026-11-28 calibration). If the checkerboard is in view, it also
checks the square size (≈ 24 mm). On FAIL, recapture pairs (`stereo_capture.py`) and
rerun `stereo_calibrate.py`.

Calibration is only valid at **640×480, LensPosition 1.0** (manual focus), with
the cameras undisturbed. Never change these without recalibrating.

## 4. Colors and exposure (always redo outdoors)
Sunlight is much brighter and bluer than indoor light, with hard shadows and shiny highlights.
- [ ] **Re-lock exposure / white balance** in the new light. The depth test does this at
      startup, or press **L**. Re-lock again if clouds or shade change a lot.
- [ ] **Re-measure the target's HSV colors** in sun **and** shade (snapshot + per-region
      stats, as on 2026-11-23). The indoor thresholds (S ≥ 170, V ≥ 100, hue 165–179 / 0–10)
      may not hold outside.
- [ ] Look for **red/orange distractors** in the background (bricks, flowers, cars, signs)
      and check the mask ignores them.
- [ ] Note: the right camera renders orange-ish things as "redder" than the left
      camera, even with identical settings. The template-matching depth method is
      immune to this, but keep it in mind for any per-camera color logic.

## 5. Depth test (take advantage of the space)
```
cd ~/projects/water-turret && ~/water-turret-env/bin/python calibration/stereo_depth_test.py
```
- [ ] Tape-measure **5, 10, 15, 20 ft** (extend the test list), centered plus a couple of
      edge positions. Indoors we could only reach 8 ft (results: within 1–2%, 3–8 ft).
- [ ] Expected if ~0.5 px disparity accuracy holds: about ±10 cm at 15 ft and ±17 cm at 20 ft.
- [ ] Check whether the slight short bias seen indoors (−1% at 8 ft) grows with distance.
      If it does, add a disparity-offset correction.

## 6. Laser / turret calibration
- The turret-to-camera calibration stays valid if the rig is rigid (step 1).
- A Class 2 (< 1 mW) laser dot is **hard to see in direct sun**. Do laser checks in
  shade or at dusk, against a light matte surface (wall, sheet, cardboard) 1–4 m away.
- [ ] Aim check (servos move, laser sweeps; keep people out of the path):
      `calibration/aim_test.py <latest turret_*.json> --per-bin 3`. Indoors after the
      random-order calibration: median 0.27° (≈1.2 cm at 3.5 m). Under ~0.5° = still valid.
      Note: its targets are 3D points from the indoor sweep, so outdoors it only works
      if those surfaces still exist. Otherwise use click-to-aim in `turret_calibrate.py`
      or `R` on a target in `tracking/turret_track.py`.
- [ ] If aiming is off: rerun `calibration/auto_sweep.py PAN_LO PAN_HI TILT_LO TILT_HI --n 12`
      (~6 min, random order) against surfaces at mixed distances, then repeat the check.
- [ ] Power: the Pi needs a solid 5 V supply. Undervoltage throttles it and can drop camera frames.

## Safety
- Servos move only after an explicit user action, within 5–175°.
- Laser below eye level, never toward people, roads or windows.
- No automatic water firing until explicitly designed and approved.
