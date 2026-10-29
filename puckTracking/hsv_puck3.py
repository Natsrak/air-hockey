
import cv2
import numpy as np
import time
import csv
from pathlib import Path
from datetime import datetime, timezone

# =========================================
# Camera setup
# =========================================

cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

# cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
# cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
# cap.set(cv2.CAP_PROP_FPS, 100)


if not cap.isOpened():
    raise RuntimeError("Cannot open Arducam camera 0")

print("Backend:", cap.getBackendName())
print("Width:", cap.get(cv2.CAP_PROP_FRAME_WIDTH))
print("Height:", cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print("Reported FPS:", cap.get(cv2.CAP_PROP_FPS))

# =========================================
# HSV thresholds for red puck
# =========================================

lower_red1 = np.array([0, 130, 30])
upper_red1 = np.array([8, 255, 255])

lower_red2 = np.array([172, 130, 30])
upper_red2 = np.array([179, 255, 255])

kernel = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE, (5, 5)
)

MIN_AREA = 300
MIN_CIRCULARITY = 0.65

# =========================================
# CSV logging
# =========================================

Path("logs").mkdir(exist_ok=True)

csv_file = open(
    "logs/puck_data.csv",
    "w",
    newline=""
)

writer = csv.writer(csv_file)

writer.writerow([
    "timestamp_utc",
    "frame",
    "fps",
    "detected",
    "x_px",
    "y_px",
    "radius_px",
    "area_px2",
    "circularity"
])

# =========================================
# FPS tracking
# =========================================

frame_count = 0
fps_count = 0
fps_start = time.perf_counter()
measured_fps = 0.0

# =========================================
# Camera startup
# =========================================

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

height, width = first_frame.shape[:2]
print(f"Actual frame dimensions: {width} x {height}")

cv2.imwrite("raw_camera_frame.png", first_frame)

# Start FPS measurement after camera startup
fps_start = time.perf_counter()

# =========================================
# Main detection loop
# =========================================

consecutive_failures = 0
pending_frame = first_frame

try:
    cv2.namedWindow(
        "1 - Live Puck Detection",
        cv2.WINDOW_NORMAL
    )

    cv2.resizeWindow(
        "1 - Live Puck Detection",
        960,
        540
    )
    while True:

        # ---------------------------------
        # Read frame
        # ---------------------------------

        if pending_frame is not None:
            frame = pending_frame
            pending_frame = None
            ret = True
        else:
            ret, frame = cap.read()

        if not ret or frame is None:
            consecutive_failures += 1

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
        # Convert frame to HSV
        # ---------------------------------

        hsv = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2HSV
        )

        # ---------------------------------
        # Red threshold
        # ---------------------------------

        mask1 = cv2.inRange(
            hsv,
            lower_red1,
            upper_red1
        )

        mask2 = cv2.inRange(
            hsv,
            lower_red2,
            upper_red2
        )

        mask = cv2.bitwise_or(
            mask1,
            mask2
        )

        # ---------------------------------
        # Noise removal
        # ---------------------------------

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            kernel
        )

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            kernel
        )

        # ---------------------------------
        # Red filtered image
        # ---------------------------------

        red_filtered = cv2.bitwise_and(
            frame,
            frame,
            mask=mask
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
        circularity = None

        best_contour = None
        best_score = -1

        for contour in contours:

            contour_area = cv2.contourArea(
                contour
            )

            if contour_area < MIN_AREA:
                continue

            perimeter = cv2.arcLength(
                contour,
                True
            )

            if perimeter <= 0:
                continue

            score = (
                4 * np.pi * contour_area
                / (perimeter * perimeter)
            )

            if score < MIN_CIRCULARITY:
                continue

            if score > best_score:
                best_score = score
                best_contour = contour

        # ---------------------------------
        # Draw detected puck
        # ---------------------------------

        if best_contour is not None:

            (cx, cy), r = (
                cv2.minEnclosingCircle(
                    best_contour
                )
            )

            x = round(cx, 2)
            y = round(cy, 2)
            radius = round(r, 2)

            area = round(
                cv2.contourArea(best_contour),
                2
            )

            circularity = round(
                best_score,
                3
            )

            detected = True

            cv2.circle(
                frame,
                (int(cx), int(cy)),
                int(r),
                (0, 255, 0),
                2
            )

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
        # Display FPS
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
        # CSV logging
        # ---------------------------------

        writer.writerow([
            datetime.now(timezone.utc).isoformat(),
            frame_count,
            round(measured_fps, 2),
            detected,
            x,
            y,
            radius,
            area,
            circularity
        ])

        # ---------------------------------
        # Display three windows
        # ---------------------------------

        cv2.imshow(
            "1 - Live Puck Detection",
            frame
        )

        cv2.imshow(
            "2 - Red HSV Mask",
            mask
        )

        cv2.imshow(
            "3 - Red Filtered Video",
            red_filtered
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    csv_file.close()
    cv2.destroyAllWindows()

    print("Camera released")
    print("CSV saved to logs/puck_data.csv")
