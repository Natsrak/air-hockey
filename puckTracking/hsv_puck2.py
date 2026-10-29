
import cv2
import numpy as np
import time
import csv
from pathlib import Path
from datetime import datetime, timezone

# -----------------------------------------
# Camera configuration
# -----------------------------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot open Arducam camera 0")

print("Backend:", cap.getBackendName())
print("Width:", cap.get(cv2.CAP_PROP_FRAME_WIDTH))
print("Height:", cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print("Reported FPS:", cap.get(cv2.CAP_PROP_FPS))

# -----------------------------------------
# HSV thresholds for red puck
# V minimum = 30 (low-light detection)
# -----------------------------------------
lower_red1 = np.array([0, 60, 30])
upper_red1 = np.array([12, 255, 255])

lower_red2 = np.array([168, 60, 30])
upper_red2 = np.array([179, 255, 255])

kernel = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE, (5, 5)
)

# -----------------------------------------
# CSV logging
# -----------------------------------------
Path("logs").mkdir(exist_ok=True)

csv_file = open("logs/puck_data.csv", "w", newline="")
writer = csv.writer(csv_file)

writer.writerow([
    "timestamp_utc",
    "frame",
    "fps",
    "detected",
    "x_px",
    "y_px",
    "radius_px",
    "area_px2"
])

# -----------------------------------------
# FPS tracking
# -----------------------------------------
frame_count = 0
fps_count = 0
fps_start = time.perf_counter()
measured_fps = 0.0

# -----------------------------------------
# Startup: wait for first valid frame
# -----------------------------------------
print("Waiting for camera frames...")

first_frame = None

for attempt in range(20):
    ret, candidate = cap.read()

    if ret and candidate is not None and candidate.size > 0:
        first_frame = candidate
        print(
            f"First frame received on attempt {attempt + 1}"
        )
        break

    time.sleep(0.1)

if first_frame is None:
    cap.release()
    csv_file.close()
    raise RuntimeError(
        "Camera opened but delivered no frames"
    )

# Start FPS timing after camera startup
fps_start = time.perf_counter()

# -----------------------------------------
# Main HSV detection loop
# -----------------------------------------
consecutive_failures = 0
pending_frame = first_frame

try:
    while True:

        # Use the startup frame on the first iteration
        if pending_frame is not None:
            frame = pending_frame
            pending_frame = None
            ret = True
        else:
            ret, frame = cap.read()

        if not ret or frame is None:
            consecutive_failures += 1

            print(
                f"Frame read failed "
                f"({consecutive_failures}/10)"
            )

            if consecutive_failures >= 10:
                print("Camera stopped delivering frames")
                break

            time.sleep(0.01)
            continue

        consecutive_failures = 0

        frame_count += 1
        fps_count += 1

        # ---------------------------------
        # Measure actual loop FPS
        # ---------------------------------
        elapsed = time.perf_counter() - fps_start

        if elapsed >= 1.0:
            measured_fps = fps_count / elapsed

            print(
                f"Measured FPS: {measured_fps:.2f}"
            )

            fps_count = 0
            fps_start = time.perf_counter()

        # ---------------------------------
        # Convert BGR to HSV
        # ---------------------------------
        hsv = cv2.cvtColor(
            frame, cv2.COLOR_BGR2HSV
        )

        # ---------------------------------
        # Detect red
        # ---------------------------------
        mask1 = cv2.inRange(
            hsv, lower_red1, upper_red1
        )

        mask2 = cv2.inRange(
            hsv, lower_red2, upper_red2
        )

        mask = cv2.bitwise_or(mask1, mask2)

        # ---------------------------------
        # Remove noise
        # ---------------------------------
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, kernel
        )

        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, kernel
        )

        # ---------------------------------
        # Red-filtered color image
        # ---------------------------------
        red_filtered = cv2.bitwise_and(
            frame, frame, mask=mask
        )

        # ---------------------------------
        # Find puck contour
        # ---------------------------------
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        detected = False
        x = None
        y = None
        radius = None
        area = None

        if contours:
            contour = max(
                contours,
                key=cv2.contourArea
            )

            contour_area = cv2.contourArea(
                contour
            )

            if contour_area > 300:
                (cx, cy), r = (
                    cv2.minEnclosingCircle(contour)
                )

                x = round(cx, 2)
                y = round(cy, 2)
                radius = round(r, 2)
                area = round(contour_area, 2)
                detected = True

                # Draw detected puck
                cv2.circle(
                    frame,
                    (int(cx), int(cy)),
                    int(r),
                    (0, 255, 0),
                    2
                )

                # Draw puck center
                cv2.circle(
                    frame,
                    (int(cx), int(cy)),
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

        # ---------------------------------
        # Display measured FPS
        # ---------------------------------
        cv2.putText(
            frame,
            f"FPS: {measured_fps:.1f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        # ---------------------------------
        # Log puck data
        # ---------------------------------
        writer.writerow([
            datetime.now(timezone.utc).isoformat(),
            frame_count,
            round(measured_fps, 2),
            detected,
            x,
            y,
            radius,
            area
        ])

        # ---------------------------------
        # Display all three views
        # ---------------------------------
        cv2.imshow(
            "1 - Live Puck Detection", frame
        )

        cv2.imshow(
            "2 - Red HSV Mask", mask
        )

        cv2.imshow(
            "3 - Red Filtered Video",
            red_filtered
        )

        # Press Q to exit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    csv_file.close()
    cv2.destroyAllWindows()

    print("Camera released")
    print("CSV saved to logs/puck_data.csv")
