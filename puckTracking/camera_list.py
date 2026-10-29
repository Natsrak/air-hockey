"""Probe camera indices, releasing each device before probing the next."""
import platform
import cv2


def main():
    backend = cv2.CAP_AVFOUNDATION if platform.system() == 'Darwin' else cv2.CAP_ANY
    for index in range(5):
        print(f'\nTesting camera index {index}', flush=True)
        cap = cv2.VideoCapture(index, backend)
        try:
            if not cap.isOpened():
                print('Not available')
                continue
            print('Resolution:', cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            ok, frame = cap.read()
            print('Frame received:', bool(ok and frame is not None and frame.size))
        finally:
            cap.release()


if __name__ == '__main__':
    main()
