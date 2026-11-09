"""Capture native MJPEG frames and arrival timestamps. No puck detection during capture."""
import argparse
from datetime import datetime, timezone
import csv
import json
from pathlib import Path
import shutil
import sys
import time
import cv2
import numpy as np
TRACKING = Path(__file__).resolve().parents[1]/'puckTracking'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='/dev/video0')
    parser.add_argument('--seconds', type=float, default=30)
    parser.add_argument('--width', type=int, default=1280)
    parser.add_argument('--height', type=int, default=720)
    parser.add_argument('--fps', type=float, default=120)
    parser.add_argument('--air-state', choices=['on', 'off', 'unknown'], default='unknown')
    parser.add_argument('--notes', default='')
    parser.add_argument('--puck-radius-mm', type=float, default=float(json.loads((TRACKING/'configs/dry_run.json').read_text())['puck_radius_mm']))
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent/'runs')
    args = parser.parse_args()
    if sys.platform != 'linux':
        parser.error('Recording requires Linux/V4L2 raw MJPEG; offline processing runs on the Mac')
    if not np.isfinite([args.seconds, args.fps, args.width, args.height, args.puck_radius_mm]).all() or min(args.seconds, args.fps, args.width, args.height, args.puck_radius_mm) <= 0:
        parser.error('Duration, mode and radius must be positive and finite')
    run = args.output/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    run.mkdir(parents=True, exist_ok=False)
    report = dict(created_utc=datetime.now(timezone.utc).isoformat(), status='starting',
        camera=dict(source=args.source, width=args.width, height=args.height, fps=args.fps, fourcc='MJPG'),
        timestamp_basis='Host perf_counter around V4L2 read; not sensor exposure timestamps',
        air_state=args.air_state, notes=args.notes, puck_radius_mm=args.puck_radius_mm,
        puck_radius_note='Existing provisional puckTracking radius unless overridden')
    cap = cv2.VideoCapture(int(args.source) if args.source.isdecimal() else args.source, cv2.CAP_V4L2)
    times, failures, first = [], 0, None
    try:
        if not cap.isOpened():
            raise RuntimeError('Cannot open camera')
        for prop, value in [(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG')),
                            (cv2.CAP_PROP_FRAME_WIDTH, args.width), (cv2.CAP_PROP_FRAME_HEIGHT, args.height),
                            (cv2.CAP_PROP_FPS, args.fps), (cv2.CAP_PROP_CONVERT_RGB, 0)]:
            if not cap.set(prop, value):
                raise RuntimeError('Camera rejected property {}={}'.format(prop, value))
        report['reported_camera'] = dict(width=cap.get(cv2.CAP_PROP_FRAME_WIDTH), height=cap.get(cv2.CAP_PROP_FRAME_HEIGHT), fps=cap.get(cv2.CAP_PROP_FPS), fourcc=int(cap.get(cv2.CAP_PROP_FOURCC)))
        if (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FOURCC))) != (args.width, args.height, cv2.VideoWriter_fourcc(*'MJPG')):
            raise RuntimeError('Negotiated camera mode differs from request')
        deadline = time.perf_counter()+2
        while time.perf_counter() < deadline:
            ok, raw = cap.read()
            if not ok:
                raise RuntimeError('Startup read failed')
        sample = raw.tobytes()
        if not sample.startswith(b'\xff\xd8'):
            raise RuntimeError('Backend did not return native JPEG packets; refusing to record decoded pixels')
        estimate = len(sample)*args.fps*args.seconds*1.5
        if shutil.disk_usage(str(run)).free < estimate+256*1024**2:
            raise RuntimeError('Insufficient free disk space for estimated recording size')
        start = time.perf_counter()
        with (run/'frames.mjpg').open('wb') as video, (run/'frames.csv').open('w', newline='') as index:
            writer = csv.writer(index)
            writer.writerow(['frame', 'read_start_s', 't_s', 'ok', 'offset', 'nbytes'])
            attempt, consecutive = 0, 0
            while time.perf_counter()-start < args.seconds:
                before = time.perf_counter()-start
                ok, raw = cap.read()
                now = time.perf_counter()-start
                attempt += 1
                payload = raw.tobytes() if ok and raw is not None else b''
                if not payload.startswith(b'\xff\xd8'):
                    failures += 1
                    consecutive += 1
                    writer.writerow([attempt, before, now, 0, '', 0])
                    if consecutive >= 10:
                        raise RuntimeError('Ten invalid or missing MJPEG packets')
                    continue
                consecutive = 0
                if first is None:
                    first = payload
                offset = video.tell()
                video.write(payload)
                writer.writerow([attempt, before, now, 1, offset, len(payload)])
                times.append(now)
        report['status'] = 'completed' if len(times) > 1 else 'insufficient_frames'
    except KeyboardInterrupt:
        report['status'] = 'interrupted'
    except Exception as error:
        report.update(status='failed', error=str(error))
    finally:
        cap.release()
        report.update(valid_frames=len(times), failed_reads=failures)
        if len(times) > 1:
            dt = np.diff(times)
            report.update(recorded_fps=float(1/np.mean(dt)), max_interval_ms=float(max(dt)*1000), p95_interval_ms=float(np.percentile(dt, 95)*1000))
        if first is not None:
            frame = cv2.imdecode(np.frombuffer(first, np.uint8), cv2.IMREAD_COLOR)
            if frame is not None:
                cv2.imwrite(str(run/'first_frame.png'), frame)
                report['actual_image_size'] = list(frame.shape[1::-1])
        (run/'metadata.json').write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(report, indent=2), flush=True)
        print('Saved:', run, flush=True)
    return 0 if report['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
