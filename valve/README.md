# Water Valve: Plumbing, Wiring & Fire Test

Goal (plan Phase 1): **the Pi opens the valve on command, the stream is tight, and
the command-to-water delay is measured on slow-mo video.**

> **Before building:** check this against the parts actually in hand: the valve's
> label (12 V DC, **direct-acting**, **normally closed**, flow arrow), the MOSFET
> module's printed terminal names, and the diode's part number. If anything
> differs, update this file before wiring.

---

## Parts

| # | Part | Job |
|---|---|---|
| 1 | **12 V DC direct-acting, normally-closed solenoid valve**, ½" NPT brass | The trigger. Closed with no power; opens while 12 V is applied |
| 2 | **Garden hose (female) → ½" NPT male adapter** | Hose spigot → valve inlet |
| 3 | **½" NPT male → ½" hose barb** (×1, plus a spare) | Valve outlet → vinyl tubing |
| 4 | **PTFE thread-seal tape** | Seals the NPT threads |
| 5 | **½" ID reinforced vinyl tubing** + **2 hose clamps** | Flexible line to the moving nozzle |
| 6 | **Brass straight-stream nozzle** (~2–4 mm) + adapter to ½" barb | Makes a tight, long stream |
| 7 | **D4184 / AOD4184 logic-level MOSFET module** | Lets a 3.3 V Pi pin switch 12 V |
| 8 | **1N4007 diode** | Flyback diode: eats the voltage spike when the valve shuts |
| 9 | **12 V supply** (your 12 V battery or the 12 V 5 A brick) | Powers the valve |
| 10 | **Inline fuse holder + 3 A fuse** (add if using a battery) | A battery will dump huge current into a short; the fuse stops a fire |
| 11 | **Covered toggle switch** (arm switch) | Cuts 12 V to the valve: no firing unless armed |
| 12 | Jumper wires (female-to-female for the Pi), 18–22 AWG wire, Wago/screw connectors | Wiring |

---

## 1. Plumbing (water path)

```
 SPIGOT ── garden hose ── [hose→½" NPT adapter] ──► IN ┌───────────┐ OUT ──► [½" NPT→barb] ── vinyl tubing (slack loop) ── [nozzle]
                                                       │  SOLENOID │                         (clamp)               (clamp)
                                                       │   VALVE   │  ← arrow on body points IN → OUT
                                                       └─┬─────┬───┘
                                                       wire A  wire B   (coil, either way round)
```

- **Flow direction matters.** The valve body has an arrow (or "IN"/"P" marking). Water must enter on the tail of the arrow. Backwards, it leaks or won't seal.
- **Thread tape:** 3–5 wraps on the **male** threads only, wrapped **clockwise** looking at the thread end (same direction it screws in). Hand-tight + ~1 turn with a wrench; brass cracks if over-tightened.
- Garden-hose threads (GHT) are **not** NPT. Only the hose↔adapter joint is GHT; it seals with the rubber washer, not tape.
- Push tubing fully over the barb, clamp it. Leave a slack loop so the turret can pan/tilt.

## 2. Wiring (electrical path)

```
                    ┌──── arm switch ────┐
 12V (+) ── fuse ───┘                    └──── MOSFET module VIN+          (OUT+ is VIN+ inside the module)
 12V (−) ──────────────────────────────────── MOSFET module VIN−

 MOSFET module OUT+ ──────┬────────────── valve wire A
                          │  1N4007
                          ▼  stripe (cathode) on the OUT+ side
                          │
 MOSFET module OUT− ──────┴────────────── valve wire B

 Pi pin 13 (GPIO27) ──────────────────────── MOSFET module TRIG / PWM / SIG
 Pi pin 9 (GND)     ──────────────────────── MOSFET module GND (signal side)
```

- **Why a MOSFET:** a Pi pin gives 3.3 V and a few mA. The valve needs 12 V at roughly 0.5–1.5 A. The pin just tells the MOSFET to connect the valve to 12 V.
- **Why the diode:** a coil fights being switched off and throws a spike of tens of volts backwards. The diode gives that spike a loop to die in. **Backwards diode = dead short across 12 V the moment you fire** (fuse blows, MOSFET may die). Stripe goes to **+**.
- **Common ground:** the Pi's GND must connect to the module's signal GND, or the trigger signal has no reference. (On D4184 modules the signal GND and VIN− are the same net.)
- **Why GPIO27 (pin 13):** GPIO17 is the laser, GPIO2/3 (pins 3/5) are the I²C bus for the PCA9685. GPIO27 defaults to **pull-down** at boot, so the valve stays shut while the Pi boots. Any GND pin works (as built: pin 9).
- **Arm switch** sits in the 12 V line, so "disarmed" is a hardware guarantee, not a software one.
- The solenoid coil has **no polarity**: wire A/B can go either way. The diode does have polarity.

## 3. Build order (test each stage before the next)

1. [ ] **Bench click test (no Pi, no water).** Touch the valve wires straight to 12 V for a moment (through the fuse). You should hear a solid *click* on connect and on release. No click → wrong voltage or dead valve; try the spare.
2. [ ] **Plumb it** (section 1). Turn the spigot on with the valve **unpowered**: nothing should come out the nozzle (normally closed). Fix any drips at joints now.
3. [ ] **Power click with water.** Briefly touch 12 V again: water fires; release: it stops cleanly. If it dribbles or won't open, the valve may be pilot-operated (needs pressure / opens slow); check the label.
4. [ ] **Shut down the Pi** (`sudo shutdown -h now`), unplug it, and **disarm**.
5. [ ] **Wire the MOSFET + diode + Pi** (section 2). Valve output can be pointed into a bucket.
6. [ ] Double-check: diode stripe toward OUT+/12V+, Pi on pin 13 + pin 9 (any GND pin works), nothing bridges 12 V to the Pi.
7. [ ] **Dry fire test** (spigot off, armed): `python3 fire.py 200 --yes`. Listen for the click. Module LED (if it has one) flashes.
8. [ ] **Wet fire test** (spigot on, aimed somewhere safe): bursts of 100, 200, 300 ms.
9. [ ] **Measure delay:** film side-on in slow-mo (240 fps) with `fire.py --laser` so the laser flashes at the exact moment the command goes out. Count frames from laser-on to water leaving the nozzle: delay = frames ÷ 240.
10. [ ] Try nozzle sizes; note range and stream tightness. Photos → `photos/`.

## 4. Software

[`fire.py`](fire.py) on the Pi (uses `gpiozero`; `RPi.GPIO` doesn't work on the Pi 5):

```
python3 fire.py 200                 # one 200 ms burst (asks before firing)
python3 fire.py 150 --count 3 --yes # three 150 ms bursts, 1 s apart, no prompt
python3 fire.py 200 --laser --yes   # also flashes the laser (GPIO17) as a timing marker
```

Bursts are capped at 1000 ms, and the valve is forced closed on exit or Ctrl-C.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| No click from Pi, but bench test clicked | Pi GND not connected; wrong pin; module input labelled differently; arm switch off |
| Valve always open | MOSFET shorted/wired across the switch; valve is normally-open type |
| Fuse blows / Pi resets when firing | Diode backwards; 12 V touching a Pi pin; shared supply browning out the Pi |
| Water dribbles, opens slowly | Pilot-operated valve (needs ~3+ psi difference, slow); or low hose pressure |
| Leaks at a joint | Not enough tape, tape on wrong threads, or GHT forced onto NPT |
| Module gets hot | MOSFET not fully on at 3.3 V; check it's a D4184 (not IRF520) |

## Safety

- 12 V, the Pi and the module stay **dry**, in the box. Only the valve and tubing get wet.
- Arm switch **off** unless actively testing. Never aim at faces, people, or the dog.
- Fuse the battery. Disconnect 12 V before rewiring.
