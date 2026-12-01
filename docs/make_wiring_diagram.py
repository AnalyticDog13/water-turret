"""Draws docs/wiring_diagram.png: the complete as-built wiring of the water turret.

    python docs/make_wiring_diagram.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent / "wiring_diagram.png"

RED, BLACK, BLUE, GREEN, ORANGE, PURPLE, GREY = (
    "#d62728", "#222222", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#7f7f7f")
INK, MUTED, FILL = "#1b1b1b", "#555555", "#f6f6f2"

fig, ax = plt.subplots(figsize=(17, 11), dpi=150)
ax.set_xlim(0, 170)
ax.set_ylim(0, 110)
ax.axis("off")


def box(x, y, w, h, title, lines=(), color=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc=FILL, ec=color, lw=2))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=11.5,
            weight="bold", color=color)
    for i, t in enumerate(lines):
        ax.text(x + w / 2, y + h - 6.2 - i * 2.9, t, ha="center", va="top", fontsize=8.6, color=MUTED)


def wire(pts, color, label=None, lx=None, ly=None, lw=2.4, ls="-", ha="center"):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="round")
    ax.plot(*pts[-1], "o", color=color, ms=4.5)
    if label:
        ax.text(lx, ly, label, color=color, fontsize=8.4, ha=ha, va="center", weight="bold",
                bbox=dict(fc="white", ec="none", pad=0.6))


ax.text(85, 107.5, "Water turret: complete wiring (as built, 2026-11-29)", ha="center",
        fontsize=17, weight="bold", color=INK)
ax.text(85, 104.0, "Three separate power supplies. Grounds are shared through the PCA9685 and the "
        "MOSFET module's signal GND. 12 V never touches the Pi.", ha="center", fontsize=10, color=MUTED)

# ---------------------------------------------------------------- Raspberry Pi
box(62, 44, 46, 50, "Raspberry Pi 5 (2 GB)", color=INK)
pins = [  # (pin, label, color, side)
    (1, "3.3V  → PCA9685 VCC", RED, "L"), (2, "5V  → laser red (+)", RED, "R"),
    (3, "GPIO2 SDA → PCA9685 SDA", BLUE, "L"), (6, "GND → PCA9685 GND", BLACK, "R"),
    (5, "GPIO3 SCL → PCA9685 SCL", BLUE, "L"), (9, "GND → MOSFET GND", BLACK, "R"),
    (11, "GPIO17 → laser 3×220Ω", ORANGE, "L"), (14, "GND → laser emitter", BLACK, "R"),
    (13, "GPIO27 → MOSFET TRIG", PURPLE, "L"),
]
y = 87.5
for pin, lab, col, side in sorted(pins):
    ax.text(66, y, f"pin {pin:>2}   {lab}", fontsize=9, color=col, va="center", weight="bold",
            family="monospace")
    y -= 2.75
ax.text(85, 60.5, "40-pin header: pin 1 = end farthest from the USB ports\n"
        "odd pins = inner row, even pins = board edge", ha="center", fontsize=8, color=MUTED)
ax.text(85, 54.3, "CAM/DISP 1 ← LEFT camera ribbon\nCAM/DISP 0 ← RIGHT camera ribbon (latch taped)",
        ha="center", fontsize=8.6, color=GREEN, weight="bold")
ax.text(85, 48.5, "USB-C power in", ha="center", fontsize=8.6, color=RED, weight="bold")

# Pi power supply
box(68, 4, 34, 14, "Pi supply: USB-C charger",
    ["Apple USB-C, 5.2 V / 3 A mode (15 W)", "(10 W block caused undervoltage)"], color=RED)
wire([(85, 18.5), (85, 46)], RED, "USB-C 5 V", 91, 30)

# ---------------------------------------------------------------- cameras
box(118, 80, 48, 14, "Stereo cameras (2 × Arducam IMX708 wide)",
    ["19.3 cm apart on one rigid board, 640×480, focus 1.0", "left = CAM1, right = CAM0"], color=GREEN)
wire([(118, 87), (108.6, 87), (108.6, 57)], GREEN, "15→22-pin ribbons", 128, 76, ha="left")

# ---------------------------------------------------------------- servos (left side)
box(4, 72, 44, 22, "PCA9685 servo driver (I²C 0x40)",
    ["logic: VCC 3.3 V, GND, SDA, SCL from the Pi", "power: V+ / GND screw terminal = 6 V",
     "ch 0 = PAN servo, ch 1 = TILT servo"], color=BLUE)
wire([(62, 86), (48.4, 86)], BLUE, "I²C + 3.3 V + GND", 55, 89)
box(4, 46, 20, 16, "PAN servo", ["DS3225 (25 kg·cm)", "PCA9685 ch 0"], color=BLUE)
box(28, 46, 20, 16, "TILT servo", ["DS3225 (25 kg·cm)", "PCA9685 ch 1"], color=BLUE)
wire([(14, 72), (14, 62.4)], BLUE)
wire([(38, 72), (38, 62.4)], BLUE)
box(4, 22, 44, 16, "Servo power: 12 V battery → buck",
    ["12 V battery → buck converter set to 6 V", "buck OUT+ → PCA9685 V+, OUT− → PCA9685 GND"],
    color=RED)
wire([(44, 38.5), (44, 72)], RED, "6 V servo power", 51, 42, ha="left")

# ---------------------------------------------------------------- laser (right side, lower)
box(118, 42.5, 48, 31.5, "Laser switch (mini breadboard)",
    ["Quarton VLM-650-03 LPT, Class 2 (<1 mW)", "", "Pi pin 2 (5 V) → laser RED (+)  [wire direct]",
     "laser BLACK (−) → 2N2222A COLLECTOR",
     "Pi pin 11 GPIO17 → 220Ω → 220Ω → 220Ω → BASE",
     "2N2222A EMITTER → Pi pin 14 (GND)", "", "3 × 220 Ω in series = 660 Ω → ~3.9 mA base",
     "low-side NPN switch: GPIO high = laser on"], color=ORANGE)
wire([(108, 70), (118, 70)], ORANGE)

# ---------------------------------------------------------------- valve (bottom right)
box(112, 4, 30, 30, "MOSFET module (D4184)",
    ["VIN+ / VIN− ← 12 V valve supply", "OUT+ / OUT− → solenoid valve",
     "TRIG/PWM ← Pi pin 13 (GPIO27)", "GND ← Pi pin 9", "", "GPIO27 pulls down at boot,",
     "so the valve stays shut"], color=PURPLE)
wire([(104, 44), (104, 30), (112, 30)], PURPLE, "pin 13 + pin 9", 104, 37)
box(146, 18, 22, 16, "Solenoid valve", ["Beduan 2W160-15", "12 V, normally closed", "coil: no polarity"],
    color=PURPLE)
wire([(142.4, 28), (146, 28)], RED)
wire([(142.4, 22), (146, 22)], BLACK)
ax.text(157, 41.5, "1N4007 flyback diode\nacross the coil:\nstripe → OUT+ side",
        ha="center", va="top", fontsize=8.4, color=PURPLE, weight="bold")
box(146, 0.5, 22, 9, "Valve supply", ["dedicated 12 V / 2 A"], color=RED)
wire([(146, 5), (142.4, 5), (142.4, 8)], RED, "12 V → VIN±", 137, 3)

# ---------------------------------------------------------------- notes
notes = ["• Power isolation: servos (6 V buck), valve (12 V / 2 A)",
         "   and Pi (USB-C) each have their own supply.",
         "• Valve by hand (Pi terminal): open  pinctrl set 27 op dh",
         "   close  pinctrl set 27 op dl",
         "• Recommended, not yet installed: inline fuse +",
         "   covered arm switch in the 12 V valve line."]
for i, n in enumerate(notes):
    ax.text(4, 17 - i * 2.9, n, fontsize=8.6, color=INK)

fig.savefig(OUT, bbox_inches="tight", facecolor="white")
print(f"saved {OUT}")
