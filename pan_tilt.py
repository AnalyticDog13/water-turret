from adafruit_servokit import ServoKit
import curses

# Connect to the PCA9685
kit = ServoKit(channels=16)

PAN = 0
TILT = 1

# Starting positions
pan_angle = 90
tilt_angle = 90

# Movement settings
STEP = 2

PAN_MIN = 5
PAN_MAX = 175
TILT_MIN = 5
TILT_MAX = 175

def move(channel, angle):
    if channel == PAN:
        angle = max(PAN_MIN, min(PAN_MAX, angle))
    elif channel == TILT:
        angle = max(TILT_MIN, min(TILT_MAX, angle))
    kit.servo[channel].angle = angle
    return angle

def control(screen):
    global pan_angle, tilt_angle

    curses.curs_set(0)
    screen.keypad(True)

    pan_angle = move(PAN, pan_angle)
    tilt_angle = move(TILT, tilt_angle)

    while True:
        screen.clear()
        screen.addstr(0, 0, "PAN / TILT CONTROLLER")
        screen.addstr(2, 0, "W / S : Tilt up / down")
        screen.addstr(3, 0, "A / D : Pan left / right")
        screen.addstr(4, 0, "Q     : Quit")
        screen.addstr(6, 0, f"Pan:  {pan_angle} degrees")
        screen.addstr(7, 0, f"Tilt: {tilt_angle} degrees")
        screen.refresh()

        key = screen.getch()

        # Increasing the pan angle turns the turret LEFT as seen from behind the camera.
        if key == ord('a'):
            pan_angle = move(PAN, pan_angle + STEP)
        elif key == ord('d'):
            pan_angle = move(PAN, pan_angle - STEP)
        # Decreasing the tilt angle tilts the turret UP.
        elif key == ord('w'):
            tilt_angle = move(TILT, tilt_angle - STEP)
        elif key == ord('s'):
            tilt_angle = move(TILT, tilt_angle + STEP)
        elif key == ord('q'):
            break

curses.wrapper(control)

