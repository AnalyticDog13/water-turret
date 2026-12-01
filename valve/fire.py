#!/usr/bin/env python3
"""Fire the water valve for N milliseconds.

Wiring: GPIO27 (pin 13) -> MOSFET module trigger, pin 9 (GND) -> module GND.
Optional --laser flashes the laser on GPIO17 at the same instant, as a
slow-mo timing marker for measuring command-to-water delay.
"""
import argparse
import subprocess
import time

from gpiozero import OutputDevice

VALVE_PIN = 27
LASER_PIN = 17
MAX_MS = 1000


def main():
    p = argparse.ArgumentParser(description="Fire the water valve.")
    p.add_argument("ms", type=int, help=f"burst length in ms (1-{MAX_MS})")
    p.add_argument("--count", type=int, default=1, help="number of bursts")
    p.add_argument("--gap", type=float, default=1.0, help="seconds between bursts")
    p.add_argument("--laser", action="store_true", help="flash laser (GPIO17) with each burst")
    p.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    a = p.parse_args()

    if not 1 <= a.ms <= MAX_MS:
        p.error(f"ms must be 1-{MAX_MS}")
    if a.count < 1:
        p.error("count must be >= 1")

    valve = OutputDevice(VALVE_PIN, active_high=True, initial_value=False)
    laser = OutputDevice(LASER_PIN, active_high=True, initial_value=False) if a.laser else None
    try:
        if not a.yes:
            input(f"Fire {a.count} x {a.ms} ms? Area clear? Enter to fire, Ctrl-C to abort: ")
        for i in range(a.count):
            if i:
                time.sleep(a.gap)
            t0 = time.perf_counter()
            if laser:
                laser.on()
            valve.on()
            time.sleep(a.ms / 1000)
            valve.off()
            if laser:
                laser.off()
            print(f"burst {i + 1}: {(time.perf_counter() - t0) * 1000:.1f} ms")
    except KeyboardInterrupt:
        print("\naborted")
    finally:
        valve.off()
        valve.close()
        if laser:
            laser.off()
            laser.close()
        hold_low(VALVE_PIN)
        if laser:
            hold_low(LASER_PIN)


def hold_low(pin):
    """Keep the pin driven LOW after exit.

    gpiozero's close() releases the pin as a floating input. The MOSFET
    module's own pull-down should keep the valve shut, but driving the
    pin low is a guarantee.
    """
    try:
        subprocess.run(["pinctrl", "set", str(pin), "op", "dl"], check=True)
    except (OSError, subprocess.CalledProcessError) as e:
        print(f"warning: could not hold GPIO{pin} low ({e})")


if __name__ == "__main__":
    main()
