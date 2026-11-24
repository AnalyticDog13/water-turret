from picamera2 import Picamera2, Preview
from libcamera import Transform

# Set True if the camera is physically mounted upside down (rotates the image 180 deg).
CAMERA_UPSIDE_DOWN = False

camera = Picamera2()

config = camera.create_preview_configuration(
    main={"size": (1280, 720)},
    transform=Transform(hflip=1, vflip=1) if CAMERA_UPSIDE_DOWN else Transform()
)

camera.configure(config)

# Open the video preview
camera.start_preview(Preview.QTGL)
camera.start()

print("Camera running! Press Enter to stop.")

try:
    input()
finally:
    camera.stop()
    camera.stop_preview()
    camera.close()
