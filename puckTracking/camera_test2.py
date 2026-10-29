
import cv2
import time

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Camera failed to open")

print("Backend:", cap.getBackendName())

frame_count = 0
start_time = time.perf_counter()

while True:
    ret, frame = cap.read()

    if not ret:
        print("Frame capture failed")
        break

    frame_count += 1

    elapsed = time.perf_counter() - start_time

    if elapsed >= 1:
        print(f"Measured FPS: {frame_count / elapsed:.2f}")

        frame_count = 0
        start_time = time.perf_counter()

    cv2.imshow("Arducam Camera", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
