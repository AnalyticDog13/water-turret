import cv2
from picamera2 import Picamera2
from libcamera import Transform

# -----------------------------
# CAMERA SETUP
# -----------------------------

picam2 = Picamera2()

config = picam2.create_preview_configuration(
    main={"size": (640, 480), "format": "RGB888"},
    transform=Transform(hflip=1, vflip=1)
)

picam2.configure(config)
picam2.start()

print("Tracking RED objects. Press Q to quit.")

# -----------------------------
# OBJECT TRACKING
# -----------------------------

try:
    while True:
        # Capture a frame from the camera
        frame = picam2.capture_array()

        # Convert image from BGR to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Red appears at both ends of the HSV hue scale
        lower_red1 = (0, 100, 80)
        upper_red1 = (10, 255, 255)

        lower_red2 = (170, 100, 80)
        upper_red2 = (179, 255, 255)

        # Create two masks for red pixels
        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)

        # Combine both masks
        mask = cv2.bitwise_or(mask1, mask2)

        # Remove small noisy regions
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )

        # Find outlines of detected red objects
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if contours:
            # Select the largest red region
            largest = max(contours, key=cv2.contourArea)

            # Ignore tiny red objects/noise
            if cv2.contourArea(largest) > 200:
                # Find center and radius
                (x, y), radius = cv2.minEnclosingCircle(largest)

                x = int(x)
                y = int(y)
                radius = int(radius)

                # Draw green circle around object
                cv2.circle(
                    frame,
                    (x, y),
                    radius,
                    (0, 255, 0),
                    2
                )

                # Draw red dot at object's center
                cv2.circle(
                    frame,
                    (x, y),
                    4,
                    (0, 0, 255),
                    -1
                )

                # Display object coordinates
                cv2.putText(
                    frame,
                    f"Target: ({x}, {y})",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

        # Display live camera feed
        cv2.imshow("Red Object Tracker", frame)

        # Press Q to exit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    picam2.stop()
    picam2.close()
    cv2.destroyAllWindows()
