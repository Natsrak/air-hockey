"""Headless puck tracking using a fixed, exported calibration."""
import argparse
import contextlib
import json
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import cv2
from geometry import load_calibration, project, draw_axes
from vision import Camera, detect, validate_mode
from pico_link import PicoLink


def settings(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text())
    calibration_path = Path(config['calibration'])
    if not calibration_path.is_absolute():
        calibration_path = path.parent / calibration_path
    calibration, matrix = load_calibration(calibration_path)
    camera = dict(config.get('camera', {}))
    args = argparse.Namespace(source=str(camera.get('source', '0')),
                              backend=camera.get('backend', 'auto'),
                              width=camera.get('width') or calibration['image_size'][0],
                              height=camera.get('height') or calibration['image_size'][1],
                              fps=camera.get('fps'), attempts=3, warmup=5,
                              retry_delay=1, read_failures=10)
    if args.backend not in ('auto', 'any', 'avfoundation', 'v4l2', 'gstreamer'):
        raise ValueError('Invalid camera backend')
    validate_mode(args)
    rate = float(config.get('output_hz', 10))
    if not 0 < rate <= 1000:
        raise ValueError('output_hz must be between 0 and 1000')
    output = Path(config.get('latest_output', 'latest_puck.json'))
    if not output.is_absolute():
        output = path.parent / output
    return args, calibration, matrix, rate, output


def measurement(frame, matrix):
    puck, _ = detect(frame)
    result = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), detected=puck is not None,
                  x_px=None, y_px=None, x_cm=None, y_cm=None)
    if puck is not None:
        _, x, y, radius = puck
        cm = project(matrix, [[x, y]])[0]
        result.update(x_px=float(x), y_px=float(y), x_cm=float(cm[0]), y_cm=float(cm[1]))
    return result, puck


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pico-port', help='Optional Pico USB serial device, e.g. /dev/ttyACM0')
    parser.add_argument('--config', default='runtime.json')
    parser.add_argument('--output', help='Override latest JSON output path')
    parser.add_argument('--preview', action='store_true', help='GUI for manual verification; omit for boot service')
    parser.add_argument('--seconds', type=float, help='Optional bounded test duration')
    cli = parser.parse_args()
    if cli.seconds is not None and not 0 < cli.seconds < float('inf'):
        parser.error('--seconds must be positive and finite')
    args, calibration, matrix, rate, output = settings(cli.config)
    if cli.output:
        output = Path(cli.output).resolve()
    pico = PicoLink(cli.pico_port) if cli.pico_port else None
    camera = Camera(args)
    running = True
    def stop(signum, frame):
        nonlocal running
        running = False
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.name+'.tmp')
    def publish(value):
        temp.write_text(json.dumps(value, allow_nan=False)+'\n')
        temp.replace(output)
    start = time.monotonic()
    last_output = last_log = float('-inf')
    try:
        publish(dict(status='starting', detected=False, timestamp_utc=datetime.now(timezone.utc).isoformat()))
        with contextlib.redirect_stdout(sys.stderr):
            camera.open()
        while running and (cli.seconds is None or time.monotonic()-start < cli.seconds):
            with contextlib.redirect_stdout(sys.stderr):
                frame = camera.read()
            if list(frame.shape[1::-1]) != calibration['image_size']:
                raise ValueError('Camera image size differs from calibration; select the calibrated mode or recalibrate')
            result, puck = measurement(frame, matrix)
            result['status'] = 'tracking'
            now = time.monotonic()
            if now-last_output >= 1/rate:
                if pico is not None:
                    result['pico_usb_sent'] = pico.send(result)
                    result['pico_ack_sequence'] = pico.last_ack
                publish(result)
                last_output = now
            if now-last_log >= 1:
                print(json.dumps(result, allow_nan=False), flush=True)
                last_log = now
            if cli.preview:
                draw_axes(frame, matrix)
                if puck is not None:
                    _, x, y, radius = puck
                    cv2.circle(frame, (round(x), round(y)), round(radius), (0, 255, 0), 2)
                    label = f'({x:.1f}, {y:.1f}) px | ({result["x_cm"]:.2f}, {result["y_cm"]:.2f}) cm'
                else:
                    label = 'Puck not detected'
                cv2.putText(frame, label, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 255, 0), 2)
                cv2.imshow('Fixed calibration puck tracker', frame)
                if cv2.waitKey(1) & 0xff in (ord('q'), 27):
                    break
    finally:
        camera.close()
        if cli.preview:
            cv2.destroyAllWindows()
        stopped = dict(status='stopped', detected=False, timestamp_utc=datetime.now(timezone.utc).isoformat())
        if pico is not None:
            pico.send(stopped)
            pico.close()
        publish(stopped)


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, ValueError, OSError, KeyError, cv2.error) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1)
