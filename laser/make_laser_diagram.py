#!/usr/bin/env python3
"""Draw the laser switch circuit (schematic + breadboard + Pi header map).

Output: laser/laser_circuit_diagram.png
Circuit: low-side NPN switch. Pi 5V (pin 2) -> laser red; laser black ->
2N2222A collector; GPIO17 (pin 11) -> 3 x 220 ohm in series -> base;
emitter -> GND (pin 14).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle, Polygon

RED, ORANGE, PURPLE, GRAY = "#d64545", "#e8901a", "#7b6be0", "#6f6f6f"
INK, MUTED, USED = "#222222", "#777777", "#dff2e6"
OUT = Path(__file__).with_name("laser_circuit_diagram.png")

fig = plt.figure(figsize=(16, 10), dpi=130)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 160)
ax.set_ylim(0, 100)
ax.set_aspect("equal")
ax.axis("off")


def line(xs, ys, c=INK, w=2.2, z=2):
    ax.plot(xs, ys, color=c, lw=w, solid_capstyle="round", zorder=z)


def text(x, y, s, size=10, c=INK, **kw):
    ax.text(x, y, s, fontsize=size, color=c, **kw)


def resistor_h(x0, x1, y, label=None):
    """Zig-zag resistor between x0 and x1 at height y."""
    n, h = 6, 1.1
    xs = [x0 + (x1 - x0) * i / (2 * n) for i in range(2 * n + 1)]
    ys = [y] + [y + (h if i % 2 else -h) for i in range(1, 2 * n)] + [y]
    line(xs, ys, ORANGE, 2)
    if label:
        text((x0 + x1) / 2, y - 3.2, label, 9, MUTED, ha="center")


# ---------------------------------------------------------------- title
text(3, 96.5, "Laser switch circuit: 2N2222A low-side switch", 17, weight="bold")
text(3, 93.2, "Pi GPIO17 turns the laser on/off.  The laser is powered from the Pi's 5V; "
     "GPIO17 only drives the transistor's base (~3.9 mA).", 10, MUTED)

# ---------------------------------------------------------------- schematic
text(3, 88, "1. Schematic", 13, weight="bold")
# 5V rail -> laser
line([46, 46], [85, 79], RED)
text(46, 85.6, "Pi pin 2 (5V)", 10, RED, ha="center", weight="bold")
ax.add_patch(FancyBboxPatch((39, 71), 14, 8, boxstyle="round,pad=0.4",
                            fc="#fbe9e4", ec="#b5523b", lw=1.5, zorder=3))
text(46, 75, "Laser\nmodule", 10, "#7a2e1d", ha="center", va="center", weight="bold", zorder=4)
text(54, 78, "red (+)", 9, RED)
text(54, 71.5, "black (−)", 9, PURPLE)
# laser black -> collector
line([46, 46], [70.6, 66], PURPLE)
# transistor
cx, cy, r = 44, 61, 5.2
ax.add_patch(Circle((cx, cy), r, fill=False, ec=INK, lw=1.6, zorder=3))
line([41.6, 41.6], [58, 64], INK, 3)              # base bar
line([41.6, 46], [62.6, 66], INK, 1.8)            # collector diagonal
line([41.6, 46], [59.4, 56], INK, 1.8)            # emitter diagonal
ax.add_patch(Polygon([[46, 56], [44.2, 56.4], [45.3, 57.8]], closed=True,
                     fc=INK, ec=INK, zorder=4))   # emitter arrow (NPN: pointing out)
text(47.2, 66.5, "C", 10, weight="bold")
text(47.2, 54.6, "E", 10, weight="bold")
text(38.6, 61.8, "B", 10, weight="bold")
text(50.5, 61, "2N2222A\n(NPN)", 10, va="center")
# emitter -> GND
line([46, 46], [56, 51.5], GRAY)
for i, half in enumerate([2.4, 1.6, 0.8]):
    line([46 - half, 46 + half], [51.5 - i * 0.9] * 2, GRAY, 2)
text(49, 50.4, "Pi pin 14 (GND)", 10, GRAY, weight="bold")
# base <- resistors <- GPIO17
line([30, 41.6], [61, 61], ORANGE)
resistor_h(24, 30, 61, "220 Ω")
line([22, 24], [61, 61], ORANGE)
resistor_h(16, 22, 61, "220 Ω")
line([14, 16], [61, 61], ORANGE)
resistor_h(8, 14, 61, "220 Ω")
line([4, 8], [61, 61], ORANGE)
ax.add_patch(Circle((4, 61), 0.7, fc=ORANGE, ec=ORANGE, zorder=4))
text(4, 63.2, "Pi pin 11 (GPIO17)", 10, ORANGE, weight="bold")
text(19, 55.2, "3 × 220 Ω in SERIES = 660 Ω", 10, INK, ha="center", weight="bold")

# ---------------------------------------------------------------- breadboard
text(3, 46, "2. Breadboard layout (mini breadboard, each shaded column of 5 holes is connected)", 13,
     weight="bold")
bx0, by0, bw, bh = 3, 12, 102, 28
ax.add_patch(FancyBboxPatch((bx0, by0), bw, bh, boxstyle="round,pad=0.6",
                            fc="#f7f6f2", ec="#cfcac0", lw=1.2, zorder=1))
NCOL, PITCH, X0 = 21, 4.8, 6.5
ROWS = [36, 31, 26, 21, 16]                     # row 0 (top) .. row 4 (bottom)


def cx_(col):
    return X0 + (col - 1) * PITCH


USED_COLS = {4, 5, 6, 9, 12, 15, 19}
for col in range(1, NCOL + 1):
    x = cx_(col)
    if col in USED_COLS:
        ax.add_patch(FancyBboxPatch((x - 1.3, 14.2), 2.6, 23.6, boxstyle="round,pad=0.2",
                                    fc="#ebe6da", ec="#cfc6b3", lw=0.8, zorder=1.5))
    for y in ROWS:
        ax.add_patch(Rectangle((x - 0.45, y - 0.45), 0.9, 0.9, fc="#c9c5bc", ec="none", zorder=2))
    if col in (1, 5, 10, 15, 20):
        text(x, 38.6, str(col), 8, MUTED, ha="center")

# transistor (flat side toward you, legs in row 0)
E, B, C = 4, 5, 6
ax.add_patch(FancyBboxPatch((cx_(E) - 2.2, 41.3), cx_(C) - cx_(E) + 4.4, 2.8,
                            boxstyle="round,pad=0.3", fc="#3a3a3a", ec="#222", zorder=5))
text((cx_(E) + cx_(C)) / 2, 42.7, "2N2222A", 7.5, "white", ha="center", va="center",
     weight="bold", zorder=6)
for col, lab in [(E, "E"), (B, "B"), (C, "C")]:
    line([cx_(col), cx_(col)], [41.3, ROWS[0]], "#555", 1.6, 4)
    ax.add_patch(Circle((cx_(col), ROWS[0]), 0.6, fc="#555", ec="none", zorder=5))
text(cx_(C) + 3.2, 42.7, "← flat face toward you, legs down: E B C (verify!)", 9, INK,
     va="center")

# resistors: B(5)->9, 9->12, 12->15
R1, R2, R3 = (5, 9, ROWS[1]), (9, 12, ROWS[2]), (12, 15, ROWS[3])
for a, b, y in (R1, R2, R3):
    xa, xb = cx_(a), cx_(b)
    line([xa, xb], [y, y], "#888", 1.4, 4)
    ax.add_patch(FancyBboxPatch((xa + 1.2, y - 0.9), xb - xa - 2.4, 1.8,
                                boxstyle="round,pad=0.25", fc="#f3dcb2", ec="#b48a4a",
                                lw=1, zorder=5))
    for xx in (xa, xb):
        ax.add_patch(Circle((xx, y), 0.55, fc="#666", ec="none", zorder=6))
text(cx_(15.5), 42.7, "3 × 220 Ω end to end: each joint shares a column", 9, INK, va="center")


def wire_down(col, color, label, sub, depth):
    """Jumper from the bottom row of `col` down to a label `depth` below the board."""
    x = cx_(col)
    ax.add_patch(Circle((x, ROWS[4]), 0.65, fc=color, ec="none", zorder=6))
    line([x, x], [ROWS[4], 10 - depth], color, 2.4, 3)
    text(x, 8.3 - depth, label, 10, color, ha="center", weight="bold")
    text(x, 6.3 - depth, sub, 8.5, MUTED, ha="center")


wire_down(E, GRAY, "→ Pi pin 14", "GND", 0)
wire_down(C, PURPLE, "Laser BLACK (−)", "to collector", 5)
wire_down(15, ORANGE, "→ Pi pin 11", "GPIO17", 0)
wire_down(19, RED, "Laser RED (+)", "", 5)
# second hole in column 19: jumper to 5V
x19 = cx_(19)
ax.add_patch(Circle((x19, ROWS[3]), 0.65, fc=RED, ec="none", zorder=6))
line([x19, x19 + 7, x19 + 7], [ROWS[3], ROWS[3], 10], RED, 2.4, 3)
text(x19 + 7, 8.3, "→ Pi pin 2", 10, RED, ha="center", weight="bold")
text(x19 + 7, 6.3, "5V (jumper)", 8.5, MUTED, ha="center")

# ---------------------------------------------------------------- Pi header
text(112, 88, "3. Pi 5 header (pins 1–20)", 13, weight="bold")
text(112, 86.4, "Pin 1 = end farthest from the USB ports.\nOdd pins = inner row, even pins = board edge.", 9, MUTED, va="top", linespacing=1.4)
LASER = {2: (RED, "5V → laser red"), 11: (ORANGE, "GPIO17 → resistors"),
         14: (GRAY, "GND → emitter")}
OTHER = {1: "3.3V → PCA9685", 3: "SDA → PCA9685", 5: "SCL → PCA9685",
         6: "GND → PCA9685", 9: "GND → valve", 13: "GPIO27 → valve"}
ax.add_patch(FancyBboxPatch((132.2, 39.5), 9.6, 43, boxstyle="round,pad=0.4",
                            fc="white", ec="#cccccc", lw=1.2))
for pin in range(1, 21):
    row = (pin - 1) // 2
    x = 134.6 if pin % 2 else 139.4
    y = 80.5 - row * 4.3
    if pin in LASER:
        fc, ec = LASER[pin][0], LASER[pin][0]
        tc = "white"
    elif pin in OTHER:
        fc, ec, tc = USED, "#4f9a6c", INK
    else:
        fc, ec, tc = "white", "#bbbbbb", MUTED
    ax.add_patch(Circle((x, y), 1.7, fc=fc, ec=ec, lw=1.3, zorder=3))
    text(x, y, str(pin), 8, tc, ha="center", va="center", zorder=4, weight="bold")
    label = LASER[pin][1] if pin in LASER else OTHER.get(pin)
    if label:
        bold = pin in LASER
        color = LASER[pin][0] if bold else INK
        if pin % 2:
            text(132, y, label, 9, color, ha="right", va="center",
                 weight="bold" if bold else "normal")
        else:
            text(142, y, label, 9, color, ha="left", va="center",
                 weight="bold" if bold else "normal")
ax.add_patch(Circle((114, 35.5), 1.2, fc=USED, ec="#4f9a6c"))
text(116, 35.5, "already used (servos / valve)", 9, va="center")
ax.add_patch(Circle((114, 32), 1.2, fc=RED, ec=RED))
text(116, 32, "new for the laser", 9, va="center")

# ---------------------------------------------------------------- checks
notes = [
    "Before powering on:",
    "• Pi shut down + unplugged while wiring.",
    "• Check transistor legs: multimeter diode mode,",
    "   red on middle (B), black on each outer leg:",
    "   both ≈0.6–0.7 V; slightly higher = Emitter.",
    "   (A 'P2N2222A' is C-B-E, reversed!)",
    "• Resistors in SERIES (not side by side).",
    "• Laser red → 5V, black → collector.",
    "• Nothing bridges 5V to GND.",
    "• Aim the laser at a wall, not at eyes.",
]
for i, s in enumerate(notes):
    text(112, 26 - i * 2.5, s, 9.5, INK, weight="bold" if i == 0 else "normal")

fig.savefig(OUT, dpi=130, facecolor="white")
print(f"saved {OUT}")
