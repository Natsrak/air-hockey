
import cv2
import time

configs = [
    (640, 480, 30),
    (640, 480, 60),
    (640, 480, 100),
    (1280, 720, 30),
    (1920, 1080, 30),
]

for width, height, fps in configs:
    print(f"\nTesting {width}x{height} @ {fps} FPS", flush=True)

    cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

    if not cap.isOpened():
        print("Could not open camera")
        continue

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)

    print(
        "Reported:",
        cap.get(cv2.CAP_PROP_FRAME_WIDTH),
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
        cap.get(cv2.CAP_PROP_FPS),
        flush=True
    )

    time.sleep(1)

    success = False

    for attempt in range(10):
        ret, frame = cap.read()

        if ret and frame is not None:
            print("SUCCESS: Frame captured!")
            print("Frame shape:", frame.shape)
            success = True
            break

        print(f"Read failed: {attempt + 1}", flush=True)
        time.sleep(0.1)

    cap.release()

    if success:
        print("\nWorking camera configuration found.")
        break

    print("Configuration failed.")

print("\nDiagnostic complete.")

