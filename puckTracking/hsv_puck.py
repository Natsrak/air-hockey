
import cv2
import numpy as np
import time

# Arducam camera 0
cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

if not cap.isOpened():
    raise RuntimeError("Cannot open Arducam camera 0")

# IMPORTANT:
# Do not change resolution or FPS yet.
# Use the known-working default camera mode.
# Previously working configuration
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 100)

print("Backend:", cap.getBackendName())
print("Width:", cap.get(cv2.CAP_PROP_FRAME_WIDTH))
print("Height:", cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print("Reported FPS:", cap.get(cv2.CAP_PROP_FPS))

# HSV red ranges
lower_red1 = np.array([0, 100, 30])
upper_red1 = np.array([10, 255, 255])

lower_red2 = np.array([170, 100, 80])
upper_red2 = np.array([179, 255, 255])

kernel = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE, (5, 5)
)

frame_count = 0
fps_count = 0
fps_start = time.perf_counter()
measured_fps = 0.0

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            print("Frame capture failed")
            break

        frame_count += 1
        fps_count += 1

        # Measure actual processing-loop FPS
        elapsed = time.perf_counter() - fps_start

        if elapsed >= 1.0:
            measured_fps = fps_count / elapsed
            print(f"Measured FPS: {measured_fps:.2f}")

            fps_count = 0
            fps_start = time.perf_counter()

        # Convert image to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Detect red
        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)

        mask = cv2.bitwise_or(mask1, mask2)

        # Remove noise
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, kernel
        )
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, kernel
        )

        # Show only red regions in original colors
        red_filtered = cv2.bitwise_and(
            frame, frame, mask=mask
        )

        # Detect puck
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if contours:
            contour = max(
                contours,
                key=cv2.contourArea
            )

            area = cv2.contourArea(contour)

            if area > 300:
                (cx, cy), radius = cv2.minEnclosingCircle(
                    contour
                )

                x = int(cx)
                y = int(cy)

                # Draw puck outline
                cv2.circle(
                    frame,
                    (x, y),
                    int(radius),
                    (0, 255, 0),
                    2
                )

                # Draw center
                cv2.circle(
                    frame,
                    (x, y),
                    4,
                    (255, 255, 255),
                    -1
                )

                cv2.putText(
                    frame,
                    f"Puck: ({x}, {y})",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

        cv2.putText(
            frame,
            f"FPS: {measured_fps:.1f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        # Display three views
        cv2.imshow("1 - Live Puck Detection", frame)
        cv2.imshow("2 - Red HSV Mask", mask)
        cv2.imshow("3 - Red Filtered Video", red_filtered)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    print("Camera released")
