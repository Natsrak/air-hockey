"""Part 1A: uncalibrated camera/HSV diagnostics. Never sends motor commands."""
import argparse
from collections import deque
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

from nano.vision import Camera, analyze_red

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / 'configs' / 'diagnostics.json'


def positive(value, name, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(name + ' must be positive and finite')
    if integer and int(value) != value:
        raise ValueError(name + ' must be an integer')


def load_settings(path):
    settings = json.loads(Path(path).read_text())
    if settings.get('version') != 1:
        raise ValueError('Diagnostic settings require version 1')
    camera, hsv, preview, recording = (settings[k] for k in ('camera', 'hsv', 'preview', 'recording'))
    if camera['backend'] not in ('auto', 'any', 'avfoundation', 'v4l2', 'gstreamer'):
        raise ValueError('Unknown camera backend')
    if not isinstance(camera['source'], (str, int)) or isinstance(camera['source'], bool):
        raise ValueError('camera.source must be an index or device string')
    for field in ('width', 'height', 'fps'):
        if camera[field] is not None:
            positive(camera[field], 'camera.'+field, field != 'fps')
    for field in ('attempts', 'read_failures'):
        positive(camera[field], 'camera.'+field, True)
    for field in ('warmup', 'retry_delay'):
        positive(camera[field], 'camera.'+field)
    for name, ranges in [('hsv', hsv['ranges']),
                         ('paddle_hsv', settings.get('paddle_hsv', hsv)['ranges'])]:
        if not isinstance(ranges, list) or not ranges:
            raise ValueError(name+'.ranges must contain HSV ranges')
        for band in ranges:
            lo, hi = band['lower'], band['upper']
            if len(lo) != 3 or len(hi) != 3:
                raise ValueError('HSV bounds must have three components')
            for a, b, ceiling in zip(lo, hi, (179, 255, 255)):
                if type(a) is not int or type(b) is not int or not 0 <= a <= b <= ceiling:
                    raise ValueError('Invalid '+name+' bounds')
    positive(hsv['kernel_size'], 'hsv.kernel_size', True)
    if hsv['kernel_size'] % 2 != 1:
        raise ValueError('hsv.kernel_size must be odd')
    positive(hsv['min_area_px2'], 'hsv.min_area_px2')
    if not 0 <= hsv['min_circularity'] <= 1:
        raise ValueError('hsv.min_circularity must lie between 0 and 1')
    for field in ('max_width', 'max_height', 'rows_per_page'):
        positive(preview[field], 'preview.'+field, True)
    positive(recording['max_seconds'], 'recording.max_seconds')
    positive(recording['fallback_fps'], 'recording.fallback_fps')
    # Keep every artifact in the tracking folder, even if invoked elsewhere.
    out = (ROOT / settings['output_directory']).resolve()
    try:
        out.relative_to(ROOT.resolve())
    except ValueError:
        raise ValueError('output_directory must remain inside puckTracking')
    return settings, out


def camera_args(settings, source=None):
    values = dict(settings['camera'])
    values['source'] = str(values['source'] if source is None else source)
    for field in ('width', 'height', 'attempts', 'read_failures'):
        if values[field] is not None:
            values[field] = int(values[field])
    return argparse.Namespace(**values)


def public_candidates(candidates):
    return [{key: value for key, value in item.items() if key != 'contour'} for item in candidates]


def baseline_status(candidates):
    count = sum(c['accepted'] for c in candidates)
    if count > 1:
        return 'AMBIGUOUS: {} objects pass baseline; no puck selected'.format(count)
    if count == 1:
        return '1 baseline candidate (NOT confirmed puck; paddle may also qualify)'
    return 'No objects pass baseline'


class FrameStats:
    def __init__(self):
        self.receipts = deque()
        self.count = 0
        self.last_receipt = None

    def update(self, receipt, read_ms, processing_ms, candidates, frame, camera):
        self.count += 1
        interval = None if self.last_receipt is None else (receipt-self.last_receipt)*1000
        self.last_receipt = receipt
        self.receipts.append(receipt)
        while len(self.receipts) > 2 and receipt-self.receipts[0] > 2:
            self.receipts.popleft()
        span = self.receipts[-1]-self.receipts[0]
        fps = (len(self.receipts)-1)/span if len(self.receipts) > 1 and span > 0 else 0
        return dict(frame=self.count, receipt_monotonic_s=receipt,
                    timestamp_utc=datetime.now(timezone.utc).isoformat(),
                    width=frame.shape[1], height=frame.shape[0], observed_fps=fps,
                    interval_ms=interval, read_ms=read_ms, processing_ms=processing_ms,
                    read_failures=camera.read_failures_total,
                    startup_read_failures=camera.startup_read_failures,
                    reconnects=camera.reconnects, open_attempts=camera.open_attempts,
                    baseline_status=baseline_status(candidates), candidates=public_candidates(candidates))


def annotated_frame(frame, candidates):
    shown = frame.copy()
    for item in candidates:
        color = (0, 255, 0) if item['accepted'] else (0, 165, 255)
        cv2.drawContours(shown, [item['contour']], -1, color, 2)
        point = (round(item['x_px']), round(item['y_px']))
        cv2.circle(shown, point, 3, color, -1)
        label = '#{} {}'.format(item['id'], 'BASELINE PASS' if item['accepted'] else 'REJECT')
        cv2.putText(shown, label, (max(0, point[0]+6), max(15, point[1]-8)),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1, cv2.LINE_AA)
    return shown


def scaled(frame, options):
    scale = min(1, options['max_width']/frame.shape[1], options['max_height']/frame.shape[0])
    return cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame


def measurement_panel(row, page, options, recording):
    items = row['candidates']
    size = int(options['rows_per_page'])
    pages = max(1, math.ceil(len(items)/size))
    page %= pages
    lines = [row['baseline_status'],
             '{}x{} | observed {:.1f} FPS (loop-limited) | read {:.2f} ms | HSV {:.2f} ms'.format(
                 row['width'], row['height'], row['observed_fps'], row['read_ms'], row['processing_ms']),
             'Read failures: {} | warmup failures: {} | reconnects: {} | open attempts: {}'.format(
                 row['read_failures'], row['startup_read_failures'], row['reconnects'], row['open_attempts']),
             's: snapshot | r: short recording ({}) | n/p: candidate page {}/{} | q: quit'.format(
                 'ON' if recording else 'OFF', page+1, pages),
             'Pixels only. Green = baseline pass, orange = rejected. No motor connection.']
    rows = []
    for item in items[page*size:(page+1)*size]:
        rows.append('#{} ({:.1f}, {:.1f}) px | area {:.1f} px2 | radius {:.1f} px | circ {:.3f} | {}'.format(
            item['id'], item['x_px'], item['y_px'], item['area_px2'], item['radius_px'],
            item['circularity'], 'BASELINE PASS' if item['accepted'] else ', '.join(item['reasons'])))
    lines.extend(rows or ['No red contours after morphology.'])
    panel = np.zeros((max(190, 28*len(lines)+12), 1250, 3), np.uint8)
    for i, line in enumerate(lines):
        color = (0, 210, 255) if i == 0 else (235, 235, 235)
        cv2.putText(panel, line, (10, 25+28*i), cv2.FONT_HERSHEY_SIMPLEX, .53, color, 1, cv2.LINE_AA)
    return panel, page


class Artifacts:
    def __init__(self, root, settings):
        stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
        self.path = root / stamp
        self.path.mkdir(parents=True, exist_ok=False)
        self.settings = settings
        (self.path/'settings.json').write_text(json.dumps(settings, indent=2)+'\n')
        self.metrics = (self.path/'frames.jsonl').open('w')
        self.writer = self.timeline = None
        self.recording_started = None
        self.recording_size = None
        self.counter = 0

    def log(self, row):
        self.metrics.write(json.dumps(row, allow_nan=False)+'\n')
        if row['frame'] % 15 == 0:
            self.metrics.flush()

    def snapshot(self, frame, shown, mask, row):
        stem = self.path / ('frame_{:06d}'.format(row['frame']))
        for suffix, pixels in [('_raw.png', frame), ('_preview.png', shown), ('_mask.png', mask)]:
            if not cv2.imwrite(str(stem)+suffix, pixels):
                raise OSError('Could not save snapshot '+str(stem)+suffix)
        Path(str(stem)+'_measurements.json').write_text(json.dumps(row, indent=2, allow_nan=False)+'\n')
        return stem

    def start_recording(self, frame, fps, now):
        self.stop_recording()
        self.counter += 1
        stem = self.path / ('clip_{:03d}'.format(self.counter))
        if not math.isfinite(fps) or fps <= 0:
            fps = self.settings['recording']['fallback_fps']
        writer = cv2.VideoWriter(str(stem)+'.avi', cv2.VideoWriter_fourcc(*'MJPG'), fps, frame.shape[1::-1])
        if not writer.isOpened():
            writer.release()
            raise OSError('MJPG recording could not be opened; snapshots remain available')
        self.writer = writer
        try:
            self.timeline = Path(str(stem)+'_frames.jsonl').open('w')
            Path(str(stem)+'_info.json').write_text(json.dumps(dict(
                nominal_video_fps=fps, frame_size=list(frame.shape[1::-1]),
                max_seconds=self.settings['recording']['max_seconds'],
                timing='Use frame timeline: AVI playback FPS is nominal, not sensor FPS.'), indent=2)+'\n')
        except BaseException:
            self.stop_recording()
            raise
        self.recording_started = now
        self.recording_size = frame.shape[1::-1]
        return stem

    def record(self, frame, row, now):
        if self.writer is None:
            return
        if now-self.recording_started >= self.settings['recording']['max_seconds']:
            self.stop_recording()
            return
        if frame.shape[1::-1] != self.recording_size:
            self.stop_recording()
            raise ValueError('Frame size changed; stopped recording')
        self.writer.write(frame)
        self.timeline.write(json.dumps(row, allow_nan=False)+'\n')

    def stop_recording(self):
        if self.writer is not None:
            self.writer.release()
        if self.timeline is not None:
            self.timeline.close()
        self.writer = self.timeline = None
        self.recording_started = self.recording_size = None

    def close(self):
        self.stop_recording()
        self.metrics.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--source', help='Override camera source without changing config')
    parser.add_argument('--seconds', type=float, help='Stop after this many seconds, excluding startup')
    parser.add_argument('--headless', action='store_true', help='Metrics only; no preview windows')
    args = parser.parse_args()
    if args.seconds is not None:
        positive(args.seconds, '--seconds')
    settings, output = load_settings(args.config)
    capture_args = camera_args(settings, args.source)
    effective = dict(settings)
    effective['camera'] = vars(capture_args).copy()
    camera = Camera(capture_args)
    artifacts = None
    stats = FrameStats()
    page = 0
    print('Part 1A: no calibration, markers, serial output, or motor commands.')
    print('s saves raw/annotated/mask images; r records up to {} s; n/p pages; q quits.'.format(
        settings['recording']['max_seconds']))
    try:
        camera.open()
        artifacts = Artifacts(output, effective)
        print('Diagnostics:', artifacts.path)
        if not args.headless:
            for title in ('HSV live', 'HSV red mask', 'HSV measurements'):
                cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        start = last_report = time.perf_counter()
        while args.seconds is None or time.perf_counter()-start < args.seconds:
            t0 = time.perf_counter()
            frame = camera.read()
            receipt = time.perf_counter()
            candidates, mask = analyze_red(frame, settings['hsv'])
            finished = time.perf_counter()
            row = stats.update(receipt, (receipt-t0)*1000, (finished-receipt)*1000, candidates, frame, camera)
            artifacts.log(row)
            try:
                artifacts.record(frame, row, finished)
            except (OSError, ValueError, cv2.error) as error:
                artifacts.stop_recording()
                print('Recording stopped:', error)
            if finished-last_report >= 1:
                print('{}x{} | observed {:.1f} FPS | HSV {:.2f} ms | failures {} | {}'.format(
                    row['width'], row['height'], row['observed_fps'], row['processing_ms'],
                    row['read_failures'], row['baseline_status']), flush=True)
                last_report = finished
            if args.headless:
                continue
            shown = annotated_frame(frame, candidates)
            panel, page = measurement_panel(row, page, settings['preview'], artifacts.writer is not None)
            cv2.imshow('HSV live', scaled(shown, settings['preview']))
            cv2.imshow('HSV red mask', scaled(mask, settings['preview']))
            cv2.imshow('HSV measurements', panel)
            key = cv2.waitKey(1) & 0xff
            if key in (ord('q'), 27) or cv2.getWindowProperty('HSV live', cv2.WND_PROP_VISIBLE) < 1:
                break
            try:
                if key == ord('s'):
                    print('Saved snapshot:', artifacts.snapshot(frame, shown, mask, row))
                if key == ord('r'):
                    if artifacts.writer is not None:
                        artifacts.stop_recording()
                        print('Recording stopped.')
                    else:
                        print('Recording:', artifacts.start_recording(frame, row['observed_fps'], finished))
                if key == ord('n'):
                    page += 1
                if key == ord('p'):
                    page -= 1
            except (OSError, ValueError, cv2.error) as error:
                print('Save failed:', error)
    finally:
        camera.close()
        if artifacts is not None:
            artifacts.close()
            print('Saved session:', artifacts.path)
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('Stopped; camera released.')
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, cv2.error) as error:
        raise SystemExit(str(error))
