"""Linux/V4L2 mode probe with explicit MJPEG/YUYV selection; no GUI or motors."""
import argparse
import json
from pathlib import Path
import time
import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='/dev/video0')
    parser.add_argument('--width', type=int, required=True)
    parser.add_argument('--height', type=int, required=True)
    parser.add_argument('--fps', type=float, required=True)
    parser.add_argument('--fourcc', choices=['MJPG', 'YUYV'], default='MJPG')
    parser.add_argument('--seconds', type=float, default=8)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not np.isfinite([args.width, args.height, args.fps, args.seconds]).all() or min(args.width, args.height, args.fps, args.seconds) <= 0:
        parser.error('Mode and duration must be positive and finite')
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(requested=dict(width=args.width, height=args.height, fps=args.fps, fourcc=args.fourcc),
                  opencv_version=cv2.__version__, timestamp_basis='Host perf_counter after read', status='starting')
    cap = cv2.VideoCapture(args.source, cv2.CAP_V4L2)
    times, failures, frame = [], 0, None
    try:
        if not cap.isOpened():
            raise RuntimeError('Cannot open camera')
        report['set_accepted'] = {}
        for name, prop, value in [('fourcc', cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*args.fourcc)),
            ('width', cv2.CAP_PROP_FRAME_WIDTH, args.width), ('height', cv2.CAP_PROP_FRAME_HEIGHT, args.height),
            ('fps', cv2.CAP_PROP_FPS, args.fps)]:
            report['set_accepted'][name] = bool(cap.set(prop, value))
        code = int(cap.get(cv2.CAP_PROP_FOURCC))
        report['reported'] = dict(width=cap.get(cv2.CAP_PROP_FRAME_WIDTH), height=cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
                                 fps=cap.get(cv2.CAP_PROP_FPS), fourcc=''.join(chr((code >> (8*i)) & 255) for i in range(4)))
        print('Negotiated:', report['reported'], flush=True)
        settle = time.perf_counter()+2
        while time.perf_counter() < settle:
            cap.read()
        start = time.perf_counter()
        with (args.output/'frames.csv').open('w') as f:
            f.write('attempt,t_s,ok\n')
            attempt, consecutive = 0, 0
            while time.perf_counter()-start < args.seconds:
                ok, pixels = cap.read()
                now = time.perf_counter()-start
                valid = bool(ok and pixels is not None and pixels.size)
                attempt += 1
                f.write('{},{},{}\n'.format(attempt, now, int(valid)))
                if not valid:
                    failures += 1
                    consecutive += 1
                    if consecutive >= 10:
                        raise RuntimeError('Ten consecutive read failures')
                    time.sleep(.02)
                    continue
                consecutive = 0
                frame = pixels
                times.append(now)
        report['status'] = 'completed' if len(times) >= 2 else 'insufficient_frames'
    except Exception as error:
        report.update(status='failed', error=str(error))
    finally:
        cap.release()
        report.update(valid_frames=len(times), failed_reads=failures)
        if len(times) >= 2:
            dt = np.diff(times)
            report.update(delivered_fps=float(1/np.mean(dt)), median_interval_ms=float(np.median(dt)*1000),
                          p95_interval_ms=float(np.percentile(dt, 95)*1000), max_interval_ms=float(max(dt)*1000))
        if frame is not None:
            report['actual_image_size'] = list(frame.shape[1::-1])
            if not cv2.imwrite(str(args.output/'frame.png'), frame):
                report.update(status='failed', error='Could not save frame')
        (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(report, indent=2), flush=True)
    return 0 if report['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
