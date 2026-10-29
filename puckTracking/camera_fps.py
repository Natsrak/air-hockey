
import cv2
import time

# Open the connected camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not open camera")

# Camera settings (requested, not guaranteed)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 60)

# Read reported camera settings
reported_fps = cap.get(cv2.CAP_PROP_FPS)
width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)

print(f"Resolution: {width:.0f} x {height:.0f}")
print(f"Reported FPS: {reported_fps:.2f}")

# FPS measurement variables
frame_count = 0
start_time = time.perf_counter()
measured_fps = 0.0

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to capture frame")
        break

    frame_count += 1
    elapsed = time.perf_counter() - start_time

    # Update FPS every second
    if elapsed >= 1.0:
        measured_fps = frame_count / elapsed

        print(f"Measured FPS: {measured_fps:.2f}")

        frame_count = 0
        start_time = time.perf_counter()

    # Display FPS on video
    cv2.putText(
        frame,
        f"FPS: {measured_fps:.1f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("ELP Camera FPS Test", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
