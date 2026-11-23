"""Jetson camera -> existing USB Pico gantry firmware; direct motor GPIO is not used."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'puckTracking'), str(ROOT)]
from puckIntercept.predictor import Predictor, minimum_duration
from puckIntercept.camera import CameraCaptureStalled, LatestCamera
from puckIntercept.controller import disable_stream, idle_state, set_motion_limits, validate_motion_limits
from puckIntercept.processing import tracking_matrix, detector_settings, trigger_y


def auto_calibrate(camera, measurements, timeout):
    import numpy as np
    from auto_calibrate import detect_landmarks, measured_profile
    from calibration import project
    deadline = time.monotonic()+timeout
    previous = None
    stable = 0
    zone = measurements['zone_dots']
    while time.monotonic() < deadline:
        frame = camera.read()
        try:
            points, _, _ = detect_landmarks(frame)
            profile = measured_profile(points, frame.shape[1::-1], zone['width_spacing_mm'],
                                       zone['length_spacing_mm'], zone['side_offset_mm'], zone['end_offset_mm'])
        except ValueError:
            stable = 0
            continue
        if np.linalg.norm(profile['center_error_xy_mm']) > 10:
            stable = 0
            continue
        # Compare in physical units to reject a moving/inconsistent solution.
        mapped = project(profile['matrix'], points[:5])
        stable = stable+1 if previous is not None and np.max(np.abs(project(previous, points[:5])-mapped)) < 3 else 1
        previous = profile['matrix']
        if stable >= 5:
            return profile
    raise TimeoutError('No stable five-dot calibration; keep all five blue dots visible')


def calibrate_for_startup(camera, measurements, calibration_path):
    import numpy as np

    try:
        profile = auto_calibrate(camera, measurements, 60)
    except CameraCaptureStalled as stall:
        try:
            profile = json.loads(calibration_path.read_text())
            matrix = np.asarray(profile['matrix'], dtype=float)
            if (profile['image_size'] != [camera.width, camera.height]
                    or matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                    or np.linalg.matrix_rank(matrix) != 3):
                raise ValueError('Saved calibration has an invalid matrix or image size')
        except (OSError, ValueError, TypeError, KeyError, OverflowError, np.linalg.LinAlgError) as error:
            raise CameraCaptureStalled(f'{stall}. Cannot use saved calibration: {error}') from error
        # The saved transform can replace calibration, but tracking still needs live frames.
        camera.read()
        print(f'CALIBRATION: {stall}; using last successful calibration', flush=True)
        return profile
    calibration_path.write_text(json.dumps(profile, indent=2)+'\n')
    return profile


def main():
    import cv2
    import numpy as np
    from calibration import project, draw_axes
    from diagnostics import load_settings, camera_args, DEFAULT_CONFIG
    from nano.vision import Camera, analyze_red
    from camera_contact import query, homed_session, validate_state
    from gantry.home_pico import run as home, send
    from trajectory_planning.serial_controller import SerialGantry, LimitSwitchRecovery

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', help='Jetson USB serial device; required with --execute')
    parser.add_argument('--execute', action='store_true', help='Home, park and intercept with real motors')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--source', help='Camera index or stable /dev/v4l/by-id path')
    parser.add_argument('--preview', action='store_true')
    parser.add_argument('--continuous', action='store_true', help='Rearm after each completed intercept; home/calibrate only at startup')
    parser.add_argument('--seconds', type=float, default=60, help='Test duration after startup; 0 means until Ctrl+C')
    parser.add_argument('--max-speed-mm-s', type=float, default=1500, help='Parking/interception motor speed limit (default 1500, protocol v=1.5)')
    parser.add_argument('--max-accel-mm-s2', type=float, default=11000, help='Parking/interception motor acceleration limit (default 11000)')
    parser.add_argument('--downsample', type=int, choices=(1, 2, 4, 8), default=2, help='Tracking JPEG decode divisor; calibration stays full resolution')
    parser.add_argument('--trigger-offset-mm', type=float, default=203.2, help='Velocity trigger distance beyond center toward opponent (default 203.2 mm)')
    parser.add_argument('--latency-ms', type=float, default=50,
                        help='Conservative camera exposure/USB/command latency allowance')
    args = parser.parse_args()
    if args.execute and not args.port:
        parser.error('--execute requires --port')
    if not np.isfinite([args.seconds, args.latency_ms]).all() or args.seconds < 0 or args.latency_ms < 0:
        parser.error('Require nonnegative duration and latency')
    validate_motion_limits(args.max_speed_mm_s, args.max_accel_mm_s2)
    measurements = json.loads((ROOT/'puckTracking/configs/rink_measurements.json').read_text())
    landmarks = measurements['landmarks_mm']
    velocity_line_y = trigger_y(landmarks['center'][1], args.trigger_offset_mm, measurements['table']['length_mm'])
    top, bottom = landmarks['defensive_upper'], landmarks['defensive_lower']
    if abs(top[1]-bottom[1]) > .1:
        raise ValueError('Defensive dots must share Y')
    vision, _ = load_settings(args.config)
    camera = LatestCamera(args.source or str(vision['camera']['source']))
    client = None
    pool = ThreadPoolExecutor(max_workers=1)
    home_job = None
    operator_abort = False
    try:
        if args.execute:
            client = SerialGantry(port=args.port)
            # Disable unsolicited state packets before HOME. STATE replies have
            # no request ID; a stream packet can otherwise masquerade as a query reply.
            client.next_id = 100
            disable_stream(client)
            home_job = pool.submit(home, client.ser, home=True)
        camera.open()
        if home_job:
            print('HOMING: waiting for home corner before calibration', flush=True)
            home_job.result()
        print('CALIBRATING: keep all five blue dots visible and puck stationary', flush=True)
        profile = calibrate_for_startup(camera, measurements, Path(__file__).parent/'last_calibration.json')
        matrix = np.asarray(profile['matrix'], dtype=float)
        full_matrix = matrix.copy()
        if home_job:
            initial, settings, config = homed_session(client, {})
            workspace = settings['workspace_mm']
            for x in (top[0], bottom[0]):
                if not (workspace['xmin'] <= x <= workspace['xmax'] and workspace['ymin'] <= top[1] <= workspace['ymax']):
                    raise ValueError('Defensive segment outside firmware workspace')
            config = set_motion_limits(client, query, args.max_speed_mm_s, args.max_accel_mm_s2,
                                       acceleration_x=11000, acceleration_y=7000)
            print('PARKING/INTERCEPTION LIMITS VERIFIED: {} mm/s, {} mm/s^2 per motor'.format(args.max_speed_mm_s, args.max_accel_mm_s2), flush=True)
            client.move_and_wait((top[0]+bottom[0])/2000, top[1]/1000, 0, timeout=10)
            idle_state(client, query)
            print('PADDLE HOMED AND PARKED', flush=True)
        else:
            print('DRY RUN: no serial port opened; predictions only', flush=True)
            workspace = json.loads((ROOT/'gantry/homing_settings.json').read_text())['measured_safe_workspace_mm']
        matrix = tracking_matrix(full_matrix, args.downsample)
        hsv = detector_settings(vision['hsv'], args.downsample)
        expected_size = [(n+args.downsample-1)//args.downsample for n in profile['image_size']]
        print('TRACKING {}x{}; velocity trigger Y={:.3f} mm (offset +{:.1f} mm toward opponent)'.format(*expected_size, velocity_line_y, args.trigger_offset_mm), flush=True)
        predictor = Predictor(velocity_line_y, top[1], workspace['xmin'], workspace['xmax'])
        print('INTERCEPT X RANGE: {:.3f} to {:.3f} mm at Y={:.3f} mm'.format(workspace['xmin'], workspace['xmax'], top[1]), flush=True)
        capture = camera.cap
        reconnects = camera.reconnects
        start = time.monotonic()
        trial_id = 0
        completed = 0
        next_safety_check = time.monotonic()
        print('READY: start puck beyond velocity trigger Y={:.3f} mm, then slide toward defense'.format(velocity_line_y), flush=True)
        while args.seconds == 0 or time.monotonic()-start < args.seconds:
            if client and time.monotonic()>=next_safety_check:
                idle_state(client,query)
                next_safety_check=time.monotonic()+.25
            frame = camera.read(args.downsample)
            received = camera.received
            if camera.cap is not capture or camera.reconnects != reconnects or list(frame.shape[1::-1]) != expected_size:
                raise RuntimeError('Camera reconnected or geometry changed; restart to recalibrate')
            detect_start = time.monotonic()
            candidates, _ = analyze_red(frame, hsv)
            detection_ms = (time.monotonic()-detect_start)*1000
            eligible = []
            for c in candidates:
                if c['accepted']:
                    xy = project(matrix, [[c['x_px'], c['y_px']]])[0]
                    # Paddle remains on defense line: exclude its entire neighborhood.
                    if 0 <= xy[0] <= measurements['table']['width_mm'] and top[1]+100 < xy[1] <= measurements['table']['length_mm']:
                        eligible.append(xy)
            prediction = predictor.update(received, eligible[0] if len(eligible) == 1 else None)
            if client and prediction:
                state = idle_state(client, query)
            if prediction:
                trial_id += 1
                report = dict(prediction)
                report['trial_id'] = trial_id
                report['decode_ms'] = camera.decode_ms
                report['decode_strategy'] = camera.decode_strategy
                report['detection_ms'] = detection_ms
                report['trigger_y_mm'] = velocity_line_y
                report['downsample'] = args.downsample
                report['status'] = 'outside_workspace' if prediction['outside_workspace'] else 'predicted'
                if client and not prediction['outside_workspace']:
                    position = validate_state(state, workspace, require_switch_homing=True)
                    remaining = prediction['arrival_monotonic_s']-time.monotonic()-args.latency_ms/1000
                    duration = minimum_duration(prediction['target_x_mm']-position[0], prediction['target_y_mm']-position[1],
                                                config['v_mm_ms']*1000, config['a_mm_ms2']*1000000,
                                                config['ax_mm_ms2']*1000000, config['ay_mm_ms2']*1000000)
                    report['observation_age_ms'] = (time.monotonic()-received)*1000
                    report['puck_time_remaining_ms'] = remaining*1000
                    report['paddle_move_time_ms'] = (duration+.01)*1000
                    if remaining < duration+.01:
                        report['status'] = 'unreachable_in_time'
                    else:
                        ident = client.next_id
                        client.next_id += 1
                        send(client.ser, dict(id=ident, cmd='MOVE', x_mm=prediction['target_x_mm'],
                                             y_mm=prediction['target_y_mm'], v_mm_ms=0,
                                             # Arrive at near-fastest feasible time,
                                             # then hold for the puck. Do not stretch
                                             # a short move across the puck deadline.
                                             t_ms=(duration+.01)*1000))
                        client.wait_for_status(ident, 'ACCEPTED', timeout=1)
                        report['status'] = 'move_accepted'
                print(json.dumps(report, allow_nan=False), flush=True)
                if report['status'] == 'move_accepted':
                    client.wait_for_status(ident, 'DONE', timeout=max(2, remaining+2))
                    final = idle_state(client, query)
                    actual = validate_state(final, workspace, require_switch_homing=True)
                    if np.linalg.norm(actual-[prediction['target_x_mm'], prediction['target_y_mm']]) > .5:
                        raise RuntimeError('Paddle did not reach the interception target')
                    wait = prediction['arrival_monotonic_s']+.15-time.monotonic()
                    if wait > 0:
                        time.sleep(wait)
                    completed += 1
                    print('INTERCEPT COMPLETE: trial={} completed={} paddle stopped'.format(trial_id, completed), flush=True)
                    if not args.continuous:
                        break
                    predictor.reset()
                    print('READY FOR NEXT TRIAL: return puck beyond trigger Y={:.3f} mm, then slide toward defense; no rehoming'.format(velocity_line_y), flush=True)
            if args.preview:
                draw_axes(frame, matrix)
                segment = project(np.linalg.inv(matrix), [[workspace['xmin'], top[1]], [workspace['xmax'], top[1]]]).astype(np.int32)
                cv2.line(frame, tuple(segment[0]), tuple(segment[1]), (255, 0, 255), 3)
                trigger = project(np.linalg.inv(matrix), [[0, velocity_line_y], [measurements['table']['width_mm'], velocity_line_y]]).astype(np.int32)
                cv2.line(frame, tuple(trigger[0]), tuple(trigger[1]), (0, 255, 255), 2)
                shown = cv2.resize(frame, None, fx=min(1, 1000/frame.shape[1]), fy=min(1, 1000/frame.shape[1]))
                cv2.imshow('Puck intercept - q quits', shown)
                if cv2.waitKey(1) & 255 in (27, ord('q')):
                    break
    except LimitSwitchRecovery as error:
        print('TRIAL STOPPED: '+str(error),flush=True)
    except KeyboardInterrupt:
        operator_abort = True
        raise
    finally:
        # Let the sole serial owner finish HOME before sending a shutdown STOP.
        if home_job is not None and not home_job.done():
            # Abort HOME through the same transport; run() will observe its failure.
            try:
                send(client.ser, dict(cmd='STOP'))
            except Exception:
                pass
        pool.shutdown(wait=True)
        if client:
            try:
                client.stop(force=operator_abort)
            finally:
                client.close()
        camera.close()
        if args.preview:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
