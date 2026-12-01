# Autonomous Stereo-Vision Water Turret

[![Turret tracking and spraying a moving balloon](docs/media/turret_demo.gif)](docs/media/turret_demo.mp4)

An autonomous turret that detects and tracks objects flying through the air, predicts where they're going, and
shoots them down with water. Two cameras give it 3D vision, and a pan/tilt turret aims ahead of the target to account
for its motion and the water's travel time.

**▶ [Full demo video (MP4, 20 s)](docs/media/turret_demo.mp4)**: in this demo the target is a red balloon swinging
through the air. The turret tracks it, predicts its next position, aims ahead of it, and fires. Left and right camera
views are shown side by side. Green circle = detected target, magenta cross = predicted aim point, small red dot = the
aiming laser.

More footage: [the shot from two outside angles](docs/media/turret_shooting_two_angles.mp4) and
[an indoor laser calibration check](docs/media/calibration_aim_check.mp4). The full story of the build (plan, timeline,
wiring, calibration and tradeoffs) is at **[williambsharpe.com/projects/water-turret](https://williambsharpe.com/projects/water-turret)**.

---

## What it does

A Raspberry Pi 5 with **two cameras** finds a target, measures its position in **3D** using stereo vision,
predicts where it's heading, and aims a **pan/tilt servo turret** carrying a water nozzle and an aiming laser.
When it's armed and on target, it opens a **solenoid valve** and sprays.

- **Stereo depth:** two calibrated cameras 19.3 cm apart. Distance error is about **1% from 3 to 10 ft** (0.0–1.2 cm in tests).
- **Turret calibration:** a laser on the turret marks where it points, and the stereo cameras measure the dot in 3D.
  A 14-parameter model of the turret is fit to hundreds of these points. Indoors, the median aim error was
  **0.27° (about 1.2 cm at 3.5 m)**.
- **Tracking:** about **30 fps**. Detection uses color plus round-shape plus size-for-distance checks. A Kalman filter
  estimates velocity so the turret can **aim ahead**. Backlash correction compensates for servo gear slack.
- **Fire control:** starts disarmed. When armed, it sprays a continuous stream while on target, within duty limits.
  A watchdog closes the valve if the software stalls. After shooting, the turret parks level so water drains forward
  instead of onto the servos.
- **Result:** outdoors, it consistently tracked a balloon held in the air on a rope and shot it out of the air.

Possible applications: automated fire suppression, and non-destructive defense against small drones.

## How it works

```
 2 cameras ─► rectify ─► find target in both ─► match left/right ─► 3D position (stereo)
                                                                        │
                       Kalman filter (position + velocity) ◄────────────┘
                                   │
     aim point = position + velocity × (system delay + water flight time) + arc correction
                                   │
     turret model (calibrated) ─► pan/tilt angles ─► backlash correction ─► servos
                                   │
     on target + armed ─► open valve (continuous stream, duty-limited, watchdog)
```

### Development milestones

1. **Single-camera color tracking.** OpenCV HSV red detection, then a more robust tracker with motion gating and a Kalman filter.
2. **Stereo vision.** Added a second camera and debugged dead hardware by swapping cameras, cables and ports.
   Calibrated with a checkerboard (stereo RMS 0.165 px, 60 image pairs). Validated depth with a tape measure from 3 to 10 ft.
3. **Laser + turret calibration.** Designed and built an NPN transistor laser switch, then built an automatic
   calibration sweep. Found that the servos land up to 0.6–0.7° apart depending on approach direction (gear slack and
   deadband), so calibration now uses the same motion as aiming (random order, approach from one side).
   That cut the aim error from 0.62° to **0.27°**.
4. **Tracking + aim-ahead.** Kalman velocity estimate and lead. In tests, aim error against a moving target dropped about **3×** (6.4 cm → 2.6 cm).
   Then optimized the frame rate from about 17 to about 30 fps with per-stage profiling: the background filter alone
   went from 16.5 ms to 3.4 ms.
5. **Water.** Built the 12 V solenoid valve driver (MOSFET module + flyback diode), dry-tested it, then
   added program-controlled firing with safety limits, and tuned lead and arc against a moving balloon outdoors.

## Hardware / parts

| Part | Used for |
|---|---|
| Raspberry Pi 5 (2 GB) | All vision, control and logging |
| 2 × Arducam IMX708 wide camera | Stereo pair on one rigid board, 19.3 cm apart |
| PCA9685 16-channel PWM driver (I²C) | Drives the servos |
| 2 × DS3225 25 kg·cm servos | Pan (channel 0) and tilt (channel 1) |
| 12 V battery + buck converter (set to 6 V) | Servo power |
| Beduan 2W160-15 solenoid valve (12 V, normally closed) | Opens and closes the water stream |
| D4184 logic-level MOSFET module | Lets a 3.3 V Pi pin switch the 12 V valve |
| 1N4007 diode | Flyback protection across the valve coil |
| Dedicated 12 V / 2 A supply | Valve power |
| Quarton VLM-650-03 LPT laser (650 nm, Class 2) | Aiming reference and calibration |
| 2N2222A NPN transistor + 3 × 220 Ω resistors, mini breadboard | Laser on/off switch from GPIO17 |
| USB-C charger, 5 V / 3 A or more (official 27 W recommended) | Pi power. A 10 W supply caused undervoltage |
| Garden hose, ½" NPT adapters, vinyl tubing, clamps, nozzle, PTFE tape | Water path |
| Wooden mount, checkerboard (9×6, 25 mm), jumper wires | Mounting and calibration |

## Wiring

![Complete wiring diagram](docs/wiring_diagram.png)

Full pin tables and notes: **[docs/WIRING.md](docs/WIRING.md)**. Detailed sub-diagrams:
[laser circuit](laser/laser_circuit_diagram.png) and [valve / MOSFET](valve/pi_valve_mosfet_wiring_diagram.png).

**Key points:**
- **Three separate power supplies:** Pi, servos (6 V) and valve (12 V), so valve and servo current surges can't brown out the Pi.
- **Valve:** GPIO27 (pin 13). It's pulled down at boot, so the valve stays shut while the Pi starts.
- **Laser:** GPIO17 (pin 11).
- **Servo driver:** I²C on pins 3/5.

## Software

| Path | What |
|---|---|
| `tracking/turret_track.py` | Main program: tracking, aim-ahead, fire control, logging, video recording |
| `calibration/stereo_capture.py`, `stereo_calibrate.py`, `stereo_check.py` | Stereo calibration and a 20-second "still valid?" check |
| `calibration/stereo_depth_test.py` | Tape-measure depth validation |
| `calibration/turret_model.py` | 14-parameter turret model: fitting (Levenberg–Marquardt) and inverse aiming |
| `calibration/turret_calibrate.py`, `auto_sweep.py` | Laser calibration: interactive tool and unattended random-order sweep |
| `calibration/aim_test.py`, `servo_repeat_test.py` | Aim accuracy and servo repeatability/backlash tests |
| `valve/fire.py` | Manual, time-limited valve test |
| `tracking/yolo_bench.py`, `yolo_live_test.py` | YOLO evaluation. Not used in the end: it was too weak on small balls, and color + shape was faster |
| `docs/` | Wiring, calibration plan, outdoor checklist |

Run the tracker on the Pi desktop:
```
cd ~/projects/water-turret && ~/water-turret-env/bin/python tracking/turret_track.py
```
Keys: **H** background, **T** track, **X** arm/disarm, **Space** stop, **9 / 0** lead, **, / .** arc,
**V** record, **Q** quit.

## Safety

- **Starts disarmed.** Firing requires arming, an active target, and an on-target aim.
- **Stops immediately** on Space, Q, or when tracking is turned off.
- **Valve limits:** at most 10 s of continuous spray, and at most 20 s open per 30 s. A watchdog closes the valve if the program stalls.
- **Fails closed:** the valve is normally closed, so it shuts if the Pi loses power. Hardware fuse and arm switch are recommended.
- **Laser:** Class 2 laser. Keep faces out of the laser and spray path.

## Next steps

- **Measure the water's drop-off** at several measured distances, and add a proper ballistic (gravity) correction
  instead of hand-tuning.
- **Calibrate more carefully outdoors:** rigid laser and nozzle mount, stereo recalibration in daylight, then a fresh turret sweep.
- **Detect the water stream in the cameras** and correct lead and arc automatically.

## Credits

Designed, built, wired and tested by AnalyticDog13. The software was developed with AI-assisted coding
(Claude Code). I directed what to build, reviewed the results, ran every hardware test, and made the design and
debugging decisions.
