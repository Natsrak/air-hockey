import argparse
from pathlib import Path
import cv2
import numpy as np


def camera(index):
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        raise RuntimeError(f'Unable to open camera {index}')
    return cap


def calibrate(args):
    cap = camera(args.camera)
    cols, rows = args.cols, args.rows
    obj = np.zeros((1, cols * rows, 3), np.float64)
    obj[0, :, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * args.square_mm
    objects, images = [], []
    shape = None
    print('Show checkerboard at different positions and tilts. SPACE saves a detected view; q calibrates.')
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print('Camera read failed')
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCorners(gray, (cols, rows), cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
            display = frame.copy()
            if found:
                cv2.drawChessboardCorners(display, (cols, rows), corners, found)
            cv2.putText(display, f'Saved: {len(images)} | SPACE capture | q finish', (15, 32), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 255, 0), 2)
            cv2.imshow('Fisheye calibration', display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' ') and found:
                if shape is None:
                    shape = gray.shape[::-1]
                if gray.shape[::-1] != shape:
                    print('Image size changed; skipping')
                    continue
                refined = cv2.cornerSubPix(gray, corners, (3, 3), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
                objects.append(obj.copy())
                images.append(refined.astype(np.float64))
                print(f'Captured {len(images)}')
            if key in (ord('q'), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    if len(images) < 10:
        raise RuntimeError(f'Only {len(images)} views captured; collect at least 10 varied checkerboard views')
    K = np.zeros((3, 3), np.float64)
    D = np.zeros((4, 1), np.float64)
    flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC + cv2.fisheye.CALIB_FIX_SKEW
    rms, K, D, _, _ = cv2.fisheye.calibrate(objects, images, shape, K, D, None, None, flags, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6))
    np.savez(args.output, K=K, D=D, size=np.array(shape), rms=rms)
    print(f'Calibration saved to {args.output}; RMS reprojection error: {rms:.3f} px')


def view(args):
    data = np.load(args.calibration)
    K, D = data['K'], data['D']
    calibrated_size = tuple(int(x) for x in data['size'])
    cap = camera(args.camera)
    map1 = map2 = None
    last_size = None
    saved = 0
    print('q quits; s saves comparison image')
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print('Camera read failed')
                break
            h, w = frame.shape[:2]
            if (w, h) != calibrated_size:
                raise RuntimeError(f'Live resolution {(w,h)} differs from calibration {calibrated_size}. Calibrate at the same camera mode.')
            if last_size != (w, h):
                new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K, D, (w, h), np.eye(3), balance=args.balance)
                map1, map2 = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), new_K, (w, h), cv2.CV_16SC2)
                last_size = (w, h)
            corrected = cv2.remap(frame, map1, map2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            raw = frame.copy()
            cv2.putText(raw, 'RAW', (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(corrected, 'UNDISTORTED', (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            combined = np.hstack((raw, corrected))
            scale = min(1.0, args.display_width / combined.shape[1])
            shown = cv2.resize(combined, None, fx=scale, fy=scale) if scale < 1 else combined
            cv2.imshow('Fisheye comparison (raw | corrected)', shown)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('s'):
                saved += 1
                filename = f'fisheye_comparison_{saved:03d}.png'
                cv2.imwrite(filename, combined)
                print('Saved', filename)
            if key in (ord('q'), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description='Single-camera OpenCV fisheye calibration and live comparison')
    parser.add_argument('--camera', type=int, default=0)
    sub = parser.add_subparsers(dest='command', required=True)
    cal = sub.add_parser('calibrate')
    cal.add_argument('--cols', type=int, default=9, help='Inner checkerboard corners horizontally')
    cal.add_argument('--rows', type=int, default=6, help='Inner checkerboard corners vertically')
    cal.add_argument('--square-mm', type=float, default=25, help='Printed checkerboard square size in mm')
    cal.add_argument('--output', default='fisheye_calibration.npz')
    viewer = sub.add_parser('view')
    viewer.add_argument('--calibration', default='fisheye_calibration.npz')
    viewer.add_argument('--balance', type=float, default=0.0, help='0=crop black borders; 1=retain more field of view')
    viewer.add_argument('--display-width', type=int, default=1400)
    args = parser.parse_args()
    if args.command == 'calibrate':
        calibrate(args)
    else:
        view(args)

if __name__ == '__main__':
    main()
