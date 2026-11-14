"""Live interception policy trials, optionally continuous. Default is camera-only: no serial port is opened."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'puckTracking'), str(ROOT)]
from decision_making.hardware.policy import Policy, PuckTracker, PuckCoast
from decision_making.hardware.controller import Controller


def report(**fields):
    print(json.dumps(fields, allow_nan=False), flush=True)


def verify_workspace(meta, workspace):
    if meta.get('interface') == 'interception_2d_v3':
        if workspace['ymin'] > meta['y_min']*1000+.1 or workspace['ymax'] < meta['y_max']*1000-.1:
            raise ValueError('Firmware workspace does not contain trained XY bounds')
    if (workspace['xmin'] > meta['x_min']*1000+.1
            or workspace['xmax'] < meta['x_max']*1000-.1
            or not workspace['ymin'] <= meta['defense_y']*1000 <= workspace['ymax']):
        raise ValueError('Firmware workspace does not contain the trained defensive segment')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('policy', type=Path)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--port')
    parser.add_argument('--source', default='/dev/video0')
    parser.add_argument('--config', type=Path, default=ROOT/'puckTracking/configs/diagnostics.json')
    parser.add_argument('--preview', action='store_true')
    parser.add_argument('--continuous', action='store_true', help='Center and rearm between shots')
    parser.add_argument('--seconds', type=float, default=60, help='Session duration; 0 is unlimited with --continuous')
    parser.add_argument('--trigger-y-mm', type=float, default=877.57)
    parser.add_argument('--downsample', type=int, choices=(1, 2, 4, 8), default=2)
    parser.add_argument('--tracking-grace-ms', type=float, default=120,
                        help='Constant-velocity bridge for tracking gaps, 0-120 ms (default 120)')
    parser.add_argument('--log', type=Path, help='Exclusive-create JSONL log, including observations')
    args = parser.parse_args()
    if not np.isfinite(args.tracking_grace_ms) or not 0 <= args.tracking_grace_ms <= 120:
        parser.error('--tracking-grace-ms must be between 0 and 120')
    if args.execute and not args.port:
        parser.error('--execute requires --port')
    if not np.isfinite([args.seconds, args.trigger_y_mm]).all() or args.seconds < 0 or (args.seconds == 0 and not args.continuous):
        parser.error('Finite positive --seconds (or 0 with --continuous) and finite trigger required')
    policy = Policy(args.policy)
    m = policy.meta
    center = [policy.mid, m['defense_y']] if policy.is_2d else policy.mid
    if not m['defense_y']+.12 < args.trigger_y_mm/1000 < 1.30:
        parser.error('Trigger must be ahead of exclusion zone and inside table')

    import cv2
    from calibration import project
    from diagnostics import load_settings
    from nano.vision import analyze_red
    from puckIntercept.camera import LatestCamera
    from puckIntercept.intercept import auto_calibrate
    from puckIntercept.processing import tracking_matrix, detector_settings
    from puckIntercept.controller import disable_stream, idle_state, set_motion_limits
    from camera_contact import query, homed_session
    from gantry.home_pico import run as home
    from trajectory_planning.serial_controller import SerialGantry

    vision, _ = load_settings(args.config)
    measurements = json.loads((ROOT/'puckTracking/configs/rink_measurements.json').read_text())
    if abs(measurements['landmarks_mm']['defensive_upper'][1]/1000-m['defense_y']) > .0001:
        raise ValueError('Camera defensive line differs from trained line')
    camera = LatestCamera(args.source)
    client = controller = logfile = None
    aborted = False
    shot_id = completed = 0

    def emit(**entry):
        if args.continuous:
            entry.update(shot_id=shot_id, completed=completed)
        report(**entry)
        if logfile:
            logfile.write(json.dumps(entry, allow_nan=False)+'\n')
            logfile.flush()

    try:
        if args.log:
            logfile = args.log.open('x')
        camera.open()
        if args.execute:
            client = SerialGantry(port=args.port)
            client.next_id = 100
            disable_stream(client)
            print('HOMING: paddle will remain in the home corner for calibration', flush=True)
            home(client.ser, home=True)
            _, settings, _ = homed_session(client, {})
            verify_workspace(m, settings['workspace_mm'])
        print('CALIBRATING: keep puck stationary and all five blue dots visible', flush=True)
        profile = auto_calibrate(camera, measurements, 60)
        matrix = tracking_matrix(np.asarray(profile['matrix']), args.downsample)
        hsv = detector_settings(vision['hsv'], args.downsample)
        expected_size = [(n+args.downsample-1)//args.downsample for n in profile['image_size']]
        if args.execute:
            # Recheck reference and workspace after the calibration wait, before motion.
            _, settings, _ = homed_session(client, {})
            verify_workspace(m, settings['workspace_mm'])
            set_motion_limits(client, query, m['max_speed']*1000, m['max_acceleration']*1000)
            client.move_and_wait(policy.mid, m['defense_y'], 0, timeout=10)
            initial = idle_state(client, query)
            controller = Controller(client, m, initial)
            controller.start()
        else:
            print('CAMERA ONLY: stationary virtual mallet; no serial port opened', flush=True)
        emit(event='ready', policy=m, calibration=profile, execute=args.execute,
               trigger_y_mm=args.trigger_y_mm)
        tracker = PuckTracker()
        coast = PuckCoast(args.tracking_grace_ms/1000.)
        start = time.monotonic()
        shot_start = hold_until = centering_since = None
        armed = False
        next_decision = start
        capture, reconnects = camera.cap, camera.reconnects
        while args.seconds == 0 or time.monotonic()-start < args.seconds:
            if controller:
                controller.heartbeat()
            frame = camera.read(args.downsample)
            now, received = time.monotonic(), camera.received
            if controller:
                controller.check()
                for event in controller.drain_events():
                    emit(**event)
            if camera.cap is not capture or camera.reconnects != reconnects or list(frame.shape[1::-1]) != expected_size:
                raise RuntimeError('Camera changed; recalibration required')
            if now-received > .12:
                raise RuntimeError('Camera frame too old')
            # Preview and cancellation remain responsive during hold and centering.
            if args.preview:
                cv2.imshow(('2D' if policy.is_2d else '1D')+' policy - q quits', frame)
                if cv2.waitKey(1) & 255 in (27, ord('q')):
                    aborted = True
                    break
            if centering_since is not None:
                if now-centering_since >= 10:
                    raise RuntimeError('Return to center timed out')
                if controller:
                    # A pending policy MOVE may temporarily prevent queuing center.
                    controller.target(center)
                if controller is None or controller.settled_at(center, now):
                    tracker = PuckTracker()
                    coast = PuckCoast(args.tracking_grace_ms/1000.)
                    shot_start = hold_until = centering_since = None
                    armed = False
                    next_decision = now
                    emit(event='ready_for_next_trial', trigger_y_mm=args.trigger_y_mm)
                    print('READY FOR NEXT TRIAL: centered; return puck beyond trigger', flush=True)
                continue
            if hold_until is not None:
                if now >= hold_until:
                    completed += 1
                    emit(event='trial_complete', outcome='unmeasured', reason='final_target_hold_finished')
                    if not args.continuous:
                        break
                    centering_since = now
                    emit(event='returning_to_center', target_x_m=policy.mid)
                continue
            candidates, _ = analyze_red(frame, hsv)
            eligible = []
            for candidate in candidates:
                if candidate['accepted']:
                    xy = project(matrix, [[candidate['x_px'], candidate['y_px']]])[0]/1000
                    if 0 <= xy[0] <= measurements['table']['width_mm']/1000 and (0 if policy.is_2d else m['defense_y']+.100) < xy[1] <= measurements['table']['length_mm']/1000:
                        eligible.append(xy)
            puck = tracker.update(received, eligible[0] if len(eligible) == 1 else None)
            measured_puck = puck
            estimated, tracking_age = coast.update(received, measured_puck)
            if shot_start is not None and puck is None:
                puck = estimated
                if puck is not None and not (0 <= puck[0] <= measurements['table']['width_mm']/1000
                                            and 0 <= puck[1] <= measurements['table']['length_mm']/1000):
                    puck = None
            now = time.monotonic()
            if now-received > .12:
                raise RuntimeError('Puck observation became stale during processing')
            if shot_start is not None and puck is None:
                raise RuntimeError('Lost/ambiguous puck or unreliable velocity during trial; tracking grace expired or prediction outside table')
            if puck is not None:
                if puck[1] >= args.trigger_y_mm/1000+.005:
                    armed = True
                if shot_start is None and armed and puck[1] <= args.trigger_y_mm/1000 and puck[3] < -.04:
                    shot_id += 1
                    shot_start = received
                    next_decision = now
                    emit(event='shot_started', monotonic_s=shot_start)
                if shot_start is not None:
                    elapsed = now-shot_start
                    if (elapsed >= m['episode_seconds'] or puck[3] >= 0
                            or (policy.is_2d and puck[1] < m['y_min']-m['contact_radius'])):
                        completed += 1
                        emit(event='trial_complete', outcome='unmeasured', reason=('behind_workspace' if policy.is_2d and puck[1] < m['y_min']-m['contact_radius'] else 'horizon_or_outgoing_puck'))
                        if not args.continuous:
                            break
                        centering_since = now
                        emit(event='returning_to_center', target_x_m=policy.mid)
                        continue
                    if not policy.is_2d and puck[1] <= m['defense_y']+.120:
                        hold_until = now+min(.5, (puck[1]-m['defense_y'])/max(.04, -puck[3])+.10)
                        emit(event='holding_final_target', until_monotonic_s=hold_until)
                        continue
                    if now >= next_decision:
                        late = now-next_decision
                        next_decision += m['control_period']
                        if next_decision <= now:
                            next_decision = now+m['control_period']  # No catch-up burst.
                        if controller:
                            mallet, reference = controller.snapshot(now)
                        else:
                            mallet = (policy.mid, m['defense_y'], 0., 0.)
                            reference = (policy.mid, 0., policy.mid, 0.)
                        observation = policy.observation(puck, mallet, reference, elapsed)
                        action = policy.predict(observation)
                        target = policy.target(action)
                        queued = controller.target(target) if controller else False
                        entry = dict(event='decision', monotonic_s=now, elapsed_s=elapsed,
                                     puck_extrapolated=measured_puck is None,
                                     tracking_age_ms=tracking_age*1000,
                                     observation=observation.tolist(), action=action, target_x_m=target[0] if policy.is_2d else target,
                                     frame_age_ms=(now-received)*1000, queued=queued,
                                     decision_lateness_ms=late*1000)
                        if policy.is_2d:
                            entry['target_y_m'] = target[1]
                        emit(**entry)
    except KeyboardInterrupt:
        aborted = True
        raise
    except Exception as error:
        emit(event='trial_aborted', reason=str(error))
        raise
    finally:
        try:
            if controller:
                controller.close(force=aborted)
                controller.check()
            elif client:
                client.stop(force=aborted)
        finally:
            if client:
                client.close()
            camera.close()
            if logfile:
                logfile.close()
            if args.preview:
                cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
