from picamera2 import Picamera2, Preview
from libcamera import Transform

camera = Picamera2()

# Configure live video with 180-degree rotation
config = camera.create_preview_configuration(
    main={"size": (1280, 720)},
    transform=Transform(hflip=1, vflip=1)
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
