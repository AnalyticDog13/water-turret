# Water Turret: Laser Calibration & Stereo Plan

Context handoff document. It summarizes decisions made so far, so any assistant or
collaborator can pick up from here.

## System today
- **Computer:** Raspberry Pi 5 (2 GB RAM), Raspberry Pi OS (Bookworm), Python venv at `~/water-turret-env` (OpenCV 4.10, Picamera2, adafruit-servokit).
- **Camera:** Arducam 12 MP Sony **IMX708 wide** (~102° horizontal), autofocus. On **CAM/DISP 1**, mounted right side up. Tracking at 640×480.
- **Servos:** 2 × DS3225 on a PCA9685 (I²C 0x40, Pi pins 3/5). Pan = channel 0, tilt = channel 1. Software limits 5–175°. Keyboard control in `~/pan_tilt.py` (W/S tilt, A/D pan).
- **Tracker:** `~/projects/water-turret/tracker.py`. HSV red mask + background-subtraction motion mask + roundness/size filtering + Kalman filter. Outputs x, y, vx, vy (px/s), status, and confidence. The turret is mounted underneath the camera, out of its view.
- **Hardware notes:** the CAM/DISP 0 connector latch is broken, but the port works when the latch is taped down. Two spare cameras (a V2.1/IMX219 and an unmarked one) are dead (I²C error -121).

## Decisions made
1. **Fixed camera, not camera-on-gimbal.** This keeps the background-subtraction tracker valid and gives a stable frame for trajectory prediction.
2. **Stereo is the long-term depth solution.** Two parallel cameras, ~20 cm apart on one rigid bar, same height, pointing the same way, with the turret centered below and out of view. Estimated depth error is ~±3% at 3 m and ~±6% at 6 m. Second camera to buy: **Raspberry Pi Camera Module 3 Wide** (same IMX708 wide sensor as the Arducam), plus a 22-pin Pi 5 camera cable.
3. **Calibrate with a laser on the turret**, aligned with where the nozzle will point.

## Parts to buy
| Part | Search term | Notes |
|---|---|---|
| Laser module | `Quarton VLM-650-03 LPT` | 650 nm red dot, **Class 2 (<1 mW)**, 2.6–6 V, ~25 mA, red(+)/black(−) wires. (LPA = Class 3R, also OK with care.) |
| NPN transistor | `2N2222 transistor` or `2N3904` | Low-side switch for the laser |
| Resistor | `1k ohm resistor` | Base resistor |
| Wires | `female to male jumper wires` | To the Pi header |
| Breadboard (optional) | `mini breadboard` | |
| Second camera | `Raspberry Pi Camera Module 3 Wide` | Plus a Pi 5 22-pin camera cable |

**Status (2026-11-25):** Quarton VLM-650-03 LPT (Class 2) ordered, **arriving Friday 2026-11-27**.
On hand: **2N2222A** transistor (TO-92, marked "2N 2222A 1726") and 3 × 220 Ω resistors.
(A TMP36GZ in the parts bin is a temperature sensor, not a transistor. Don't use it here.)

## Laser switching circuit (low-side NPN), the build we're doing
```
Pi 5V (pin 2) ──────────────────────────── laser RED (+)
                                           laser BLACK (−) ── 2N2222A COLLECTOR
Pi GPIO17 (pin 11) ── 220Ω ── 220Ω ── 220Ω ── 2N2222A BASE
Pi GND (pin 6) ─────────────────────────── 2N2222A EMITTER
```
- Base resistor = 3 × 220 Ω in series = 660 Ω, so base current ≈ (3.3 − 0.7) / 660 ≈ 3.9 mA. That fully saturates the transistor for the ~25 mA laser and is well under the GPIO limit. (1 kΩ was the original spec. Anything from ~470 Ω to 2 kΩ works.)
- Optional: a 10 kΩ pull-down from base to GND keeps the laser off while the pin is undriven. GPIO17 already defaults to an internal pull-down, so it's skipped for now.
- 2N2222A TO-92 leg order is usually E-B-C (flat side facing you, legs down). Verify with a multimeter in diode mode: base to each outer leg ≈ 0.6–0.7 V, and the slightly higher reading is the emitter.
- Wire with the Pi shut down. Point the laser at a wall before the first power-on.
- Why a transistor: GPIO pins are 3.3 V and should source no more than ~16 mA. The laser needs ~25 mA.
- Avoid pins 3/5 (I²C, used by the servo driver).
- Confirm the 2N2222 E/B/C leg order from its datasheet. It varies by variant.
- On the Pi 5, use **gpiozero** or lgpio. RPi.GPIO does **not** work on the Pi 5.

## Calibration: single camera (now)
Goal: a mapping from **pixel (x, y) to servo (pan, tilt)**.
1. Lock camera exposure and white balance for the duration of the sweep.
2. The turret steps through a grid of ~25 pan/tilt positions within the 5–175° limits. **Servos move only after the user starts the sweep.**
3. At each position, find the laser dot:
   - **Switchable laser (preferred):** frame with the laser off vs on, a fraction of a second apart. The difference is exactly the dot.
   - **Always-on laser (fallback):** combine (a) a short exposure, so the dot is the brightest thing in view, with (b) a comparison against the previous position, keeping only pixels that got brighter. A single reference photo taken with the beam blocked also works if the room is still.
4. Record (dot pixel, pan, tilt). Fit a smooth 2D mapping (e.g. a polynomial), which absorbs lens distortion and servo nonlinearity. Report the leftover error.
5. Check mode: click a pixel, the turret aims there, and you see where the dot lands.
- **Limitation:** exact only at the calibration distance (parallax). The error is ~3° at 1 m when calibrated at 3 m with an 8 cm camera-to-pivot offset. Mount the camera as close to the pivot as possible.
- Recalibrate after any mechanical change: camera, turret, servo horn, or laser/nozzle mount. Time of day and background don't matter.

## Calibration: stereo (later)
1. **Stereo calibration:** a printed checkerboard seen by both cameras, `cv2.stereoCalibrate`. Gives each lens's parameters and the relative pose of the cameras.
2. **Turret calibration:** both cameras see the laser dot, so it can be **triangulated into a 3D point**. Each sample = (pan, tilt) → 3D dot position.
3. Least-squares fit (`scipy.optimize.least_squares`) of ~8–10 parameters: turret pivot position (3), its rotation relative to the cameras (3), and servo scale/offset (2 per axis), so that every laser ray passes through its measured dot.
4. **Samples must cover ≥2 distances** (e.g. a wall at ~3 m, plus a cardboard sheet at ~1 m), or the pivot distance and servo scale can't be separated.
5. Aiming then works at any depth: 3D target → transform into turret coordinates → `pan = atan2(X, Z)`, `tilt = atan2(-Y, sqrt(X² + Z²))` → servo commands.
6. Self-check: aim at a 3D point and measure the dot's 3D miss distance.

## Later phases (not started)
- Water stream ballistics: elevation vs distance, fit by test shots at two distances.
- Lead moving targets: aim where the object will be after camera latency + servo travel + water flight time.
- Vision robustness: teach-by-example color model, lock exposure/white balance, optional open-vocabulary detection ("find the green balloon") feeding the fast tracker.

## Safety rules
- Servos move only after an explicit user action, and stay within 5–175°.
- The laser is on only during calibration. Never point it at people's eyes, keep it below eye level, and watch for reflections.
- No automatic water firing until explicitly designed and approved.
- Shut down the Pi before connecting or disconnecting camera ribbon cables.
