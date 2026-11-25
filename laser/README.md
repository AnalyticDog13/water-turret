# Laser Module Build: Plan & Checklist

**Status: on hold until the laser arrives (expected Friday 2026-11-27).**

Purpose: mount a Pi-switchable laser on the turret so the camera can see exactly
where the turret points, enabling **automatic calibration** (servo angles to pixel,
and later to 3D with stereo). See [`../docs/CALIBRATION_PLAN.md`](../docs/CALIBRATION_PLAN.md)
for the full calibration design.

Build photos go in [`photos/`](photos/).

> **Before building:** double-check this circuit against the actual parts in hand:
> the laser's datasheet (wire colors, voltage, current), the transistor's printed
> part number and leg order, and the resistor values. If anything differs, **update
> the circuit diagram and parts table in this file (and in
> [`../docs/CALIBRATION_PLAN.md`](../docs/CALIBRATION_PLAN.md)) before wiring**, so
> the docs always match what's actually built.

---

## Parts
| Part | Status | Notes |
|---|---|---|
| Quarton **VLM-650-03 LPT** laser module | Ordered, arriving 2026-11-27 | 650 nm red dot, **Class 2 (<1 mW)**, APC driver, 2.6–6 V, ~25 mA, 7 × 21 mm. Red (+) / black (−) wires |
| **2N2222A** NPN transistor (TO-92) | On hand | Marked "2N 2222A 1726" |
| **3 × 220 Ω** resistors | On hand | In series = 660 Ω base resistor |
| Female-to-male jumper wires | Check | |
| Mini breadboard | Optional | |
| Zip ties / hot glue | Check | For mounting the laser on the turret |
| 10 kΩ resistor (pull-down) | Optional, skipped | GPIO17 has an internal pull-down |

Don't use the **TMP36GZ** from the parts bin. It's a temperature sensor, not a transistor.

## Circuit (low-side NPN switch)
```
Pi pin 2 (5V) ──────────────────────────── laser RED (+)
                                           laser BLACK (−) ── 2N2222A COLLECTOR
Pi pin 11 (GPIO17) ── 220Ω ── 220Ω ── 220Ω ── 2N2222A BASE
Pi pin 6 (GND) ─────────────────────────── 2N2222A EMITTER
```
- **Why a transistor:** a GPIO pin is 3.3 V and should source no more than ~16 mA. The laser needs ~25 mA. GPIO17 only drives the transistor's base, while the Pi's 5 V pin powers the laser.
- **Why 660 Ω:** base current ≈ (3.3 − 0.7) / 660 ≈ 3.9 mA. That's ~10× more than needed to switch 25 mA, so the transistor is fully on, and it's well under the pin limit.
- **Why GPIO17:** pins 3/5 (GPIO2/3) are the I²C bus used by the PCA9685 servo driver.
- **Software:** use `gpiozero` (preinstalled). `RPi.GPIO` does **not** work on the Pi 5.

## Build checklist (when the laser arrives)
1. [ ] **Identify the transistor legs.** Usually E-B-C with the flat side facing you, legs down. Verify with a multimeter in diode mode: red probe on the middle leg, black on each outer leg, should read ≈0.6–0.7 V each. The slightly higher reading is the **emitter**.
2. [ ] **Shut down the Pi** (`sudo shutdown -h now`) and unplug it.
3. [ ] Build the circuit on the breadboard (3 × 220 Ω in series across separate rows).
4. [ ] Double-check: laser polarity (red to 5V), collector/emitter not swapped, no wire bridging 5V and GND.
5. [ ] **Point the laser at a wall**, away from eyes and reflective surfaces.
6. [ ] Power on and ask Claude Code to run the **blink test** over SSH (`ssh turret-pi`): GPIO17 on 1 s / off 1 s × 5, then off.
7. [ ] Take photos of the finished wiring and save them in `photos/`.
8. [ ] **Mount the laser on the tilt bracket** (the part that moves with both axes, where the nozzle will go), aligned by eye with the turret's aim. Use zip ties or hot glue, not tape alone, because it must not shift after calibration.
9. [ ] Then build the **calibration tool** (next phase).

## Next phase: calibration tool (after the blink test passes)
- Lock exposure/white balance → turret sweeps a ~25-point grid (servos move only after you start it, within 5–175°) → at each point, frame with the laser off vs on, and the difference is the dot → record (pixel, pan, tilt) → fit the mapping → report the error → "click to aim" check mode.

## Troubleshooting
| Symptom | Likely cause |
|---|---|
| Laser never lights | Laser polarity reversed; collector/emitter swapped; missing GND connection; wrong GPIO pin |
| Laser always on | Collector and emitter shorted, or the laser black wire connected straight to GND |
| Laser dim | Base resistor too large, or the transistor isn't fully on |
| Pi reboots when the laser switches | Short circuit. Power off immediately and recheck the wiring |

## Safety
- Class 2 is eye-safe for **accidental** exposure, but never stare into the beam.
- Keep it below eye level and aimed at walls. Watch for mirrors and windows.
- The laser is on only during tests and calibration. The software turns it off when done.
