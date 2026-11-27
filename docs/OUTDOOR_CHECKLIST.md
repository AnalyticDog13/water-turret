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
Hold the checkerboard at ~3–5 ft in view of both cameras and confirm:
- **Row alignment** after rectification stays **< ~0.5 px**. (It was 0.29 px at calibration.)
- **Triangulated square size** stays **≈ 24 mm**.

Tool: a quick `stereo_check` script (TODO: build when first needed). It
reuses `stereo_calibrate.py`'s checks on a few fresh pairs with the existing calibration.
If either check fails, recapture pairs (`stereo_capture.py`) and rerun `stereo_calibrate.py`.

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
- A Class 2 (< 1 mW) laser dot is **hard to see in direct sun**. Do laser calibration
  indoors or in shade, and only re-verify aiming outside.
- [ ] Spot-check: aim at a known 3D point and confirm the dot lands on it.

## Safety
- Servos move only after an explicit user action, within 5–175°.
- Laser below eye level, never toward people, roads or windows.
- No automatic water firing until explicitly designed and approved.
