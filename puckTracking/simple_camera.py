import cv2

cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

if not cap.isOpened():
    raise RuntimeError("Could not open Arducam camera 0")

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            print("Frame capture failed")
            break

        cv2.imshow("Arducam Camera", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()