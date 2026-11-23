"""Live interception policy trials, optionally continuous. Default is camera-only: no serial port is opened."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'puckTracking'), str(ROOT)]
from decision_making.hardware.policy import Policy, PuckTracker, PuckCoast, XY_GOAL_INTERFACES
from decision_making.hardware.controller import Controller


def report(**fields):
    print(json.dumps(fields, allow_nan=False), flush=True)


def verify_workspace(meta, workspace):
    if (meta.get('interface') == 'interception_2d_v3' or meta.get('action_size') in (4, 5)):
        if workspace['ymin'] > meta['y_min']*1000+.1 or workspace['ymax'] < meta['y_max']*1000-.1:
            raise ValueError('Firmware workspace does not contain trained XY bounds')
    if (workspace['xmin'] > meta['x_min']*1000+.1
            or workspace['xmax'] < meta['x_max']*1000-.1
            or not workspace['ymin'] <= meta['defense_y']*1000 <= workspace['ymax']):
        raise ValueError('Firmware workspace does not contain the trained defensive segment')


def runtime_limits(meta, workspace, clamp=False):
    """Keep model metadata intact; constrain only execution to the intersection."""
    if not clamp:
        verify_workspace(meta, workspace)
        return dict(meta)
    if meta.get('interface') != 'interception_2d_v3' and meta.get('action_size') not in (4, 5):
        raise ValueError('Workspace clamping requires a 2D policy')
    result = dict(meta)
    for axis in ('x', 'y'):
        lo, hi = float(workspace[axis+'min'])/1000, float(workspace[axis+'max'])/1000
        if not np.isfinite([lo, hi]).all() or lo >= hi:
            raise ValueError('Invalid firmware workspace')
        result[axis+'_min'] = max(meta[axis+'_min'], lo)
        result[axis+'_max'] = min(meta[axis+'_max'], hi)
        if result[axis+'_min'] >= result[axis+'_max']:
            raise ValueError('Model and firmware workspaces do not overlap')
    center = ((meta['x_min']+meta['x_max'])/2, meta['defense_y'])
    if not (result['x_min'] <= center[0] <= result['x_max']
            and result['y_min'] <= center[1] <= result['y_max']):
        raise ValueError('Policy parking position outside execution workspace')
    return result


def constrain_target(target, limits):
    value = np.asarray(target, dtype=float)
    if value.shape not in ((2,), (4,), (5,)) or not np.isfinite(value).all():
        raise ValueError('Expected finite XY target')
    result = value.copy()
    result[:2] = np.clip(value[:2], [limits['x_min'], limits['y_min']], [limits['x_max'], limits['y_max']])
    return result.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('policy', type=Path)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--port')
    parser.add_argument('--source', default='/dev/video0')
    parser.add_argument('--config', type=Path, default=ROOT/'puckTracking/configs/diagnostics.json')
    parser.add_argument('--stationary-opponent-m', nargs=2, type=float, metavar=('X', 'Y'),
                        help='Measured fixed defender center in table meters for opponent-aware serve trials')
    parser.add_argument('--preview', action='store_true')
    parser.add_argument('--clamp-to-workspace', action='store_true',
                        help='2D: constrain physical targets to model/firmware workspace intersection')
    parser.add_argument('--continuous', action='store_true', help='Center and rearm between shots')
    parser.add_argument('--control-when-visible', action='store_true',
                        help='Continuous mode: control reliable pucks on the defensive side of the trigger, without requiring a crossing')
    parser.add_argument('--start-on-approach', action='store_true',
                        help='After centering, start on a measured incoming puck anywhere visible without a trigger crossing')
    aim = parser.add_mutually_exclusive_group()
    aim.add_argument('--goal-directed-speed-m-s', type=float, default=0,
                     help='Policy MOVE arrival speed toward the offensive goal center (default 0)')
    aim.add_argument('--aim-at-goal', dest='goal_directed_speed_m_s', action='store_const', const=.2,
                     help='Aim policy moves at the offensive goal center using 0.2 m/s arrival speed')
    parser.add_argument('--seconds', type=float, default=60, help='Session duration; 0 is unlimited with --continuous')
    parser.add_argument('--trigger-y-mm', type=float, default=877.57)
    parser.add_argument('--downsample', type=int, choices=(1, 2, 4, 8), default=2)
    parser.add_argument('--tracking-grace-ms', type=float, default=120,
                        help='Constant-velocity bridge for tracking gaps, 0-120 ms (default 120)')
    parser.add_argument('--log', type=Path, help='Exclusive-create JSONL log, including observations')
    args = parser.parse_args()
    if args.control_when_visible and not args.continuous:
        parser.error('--control-when-visible requires --continuous')
    if not np.isfinite(args.tracking_grace_ms) or not 0 <= args.tracking_grace_ms <= 120:
        parser.error('--tracking-grace-ms must be between 0 and 120')
    if args.execute and not args.port:
        parser.error('--execute requires --port')
    if not np.isfinite([args.seconds, args.trigger_y_mm]).all() or args.seconds < 0 or (args.seconds == 0 and not args.continuous):
        parser.error('Finite positive --seconds (or 0 with --continuous) and finite trigger required')
    policy = Policy(args.policy)
    m = policy.meta
    if m['interface'] in XY_GOAL_INTERFACES:
        parser.error('{} supports offline inference only. The live runner does not support this policy.'.format(m['interface']))
    if not np.isfinite(args.goal_directed_speed_m_s) or not 0 <= args.goal_directed_speed_m_s <= m['max_speed']:
        parser.error('--goal-directed-speed-m-s must be finite and between 0 and the model speed limit')
    execution = dict(m)
    if args.clamp_to_workspace and (not args.execute or not policy.is_2d):
        parser.error('--clamp-to-workspace requires --execute and a 2D policy')
    center = [policy.mid, m['defense_y']] if policy.is_2d else policy.mid
    if not m['defense_y']+.12 < args.trigger_y_mm/1000 < 1.30:
        parser.error('Trigger must be ahead of exclusion zone and inside table')

    opponent_features = {}
    if getattr(policy, 'observation_size', 8) == 16:
        if args.stationary_opponent_m is None:
            parser.error('This actor requires --stationary-opponent-m X Y for a fixed-defender trial')
        table = json.loads((ROOT/'puckTracking/configs/rink_measurements.json').read_text())['table']
        x, y = args.stationary_opponent_m
        if not (0 <= x <= table['width_mm']/1000 and table['length_mm']/2000 <= y <= table['length_mm']/1000):
            parser.error('Stationary defender center must be on the opponent half in table meters')
        opponent_features['opponent'] = ((x, y), True, 0.)
    elif args.stationary_opponent_m is not None:
        parser.error('This model does not use opponent observations')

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
    goal = None
    policy_move_options = {}
    if args.goal_directed_speed_m_s:
        table = measurements['table']
        goal = (table['width_mm']/2000, table['length_mm']/1000)
        policy_move_options = dict(goal=goal, arrival_speed=args.goal_directed_speed_m_s)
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
            execution = runtime_limits(m, settings['workspace_mm'], args.clamp_to_workspace)
        print('CALIBRATING: keep puck stationary and all five blue dots visible', flush=True)
        profile = auto_calibrate(camera, measurements, 60)
        matrix = tracking_matrix(np.asarray(profile['matrix']), args.downsample)
        hsv = detector_settings(vision['hsv'], args.downsample)
        expected_size = [(n+args.downsample-1)//args.downsample for n in profile['image_size']]
        if args.execute:
            # Recheck reference and workspace after the calibration wait, before motion.
            _, settings, _ = homed_session(client, {})
            execution = runtime_limits(m, settings['workspace_mm'], args.clamp_to_workspace)
            set_motion_limits(client, query, m['max_speed']*1000, m['max_acceleration']*1000,
                              acceleration_x=m['max_acceleration_x']*1000,
                              acceleration_y=m['max_acceleration_y']*1000)
            client.move_and_wait(policy.mid, m['defense_y'], 0, timeout=10)
            initial = idle_state(client, query)
            controller = Controller(client, execution, initial, workspace=settings['workspace_mm'])
            controller.start()
        else:
            print('CAMERA ONLY: stationary virtual mallet; no serial port opened', flush=True)
        emit(event='ready', policy=m, calibration=profile, execute=args.execute,
               trigger_y_mm=args.trigger_y_mm, execution_limits=execution,
               clamp_to_workspace=args.clamp_to_workspace,
               control_when_visible=args.control_when_visible,
               stationary_opponent_m=args.stationary_opponent_m, offensive_goal_m=goal, goal_directed_speed_m_s=args.goal_directed_speed_m_s)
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
                    print('READY FOR NEXT TRIAL: centered; '+('waiting for reliable visible puck'
                          if args.control_when_visible else 'waiting for incoming puck'
                          if args.start_on_approach else 'return puck beyond trigger'), flush=True)
                    continue
                continue
            if hold_until is not None:
                if now >= hold_until:
                    completed += 1
                    emit(event='trial_complete', outcome='unmeasured', reason='final_target_hold_finished')
                    if not args.continuous:
                        break
                    centering_since = now
                    shot_start = None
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
                emit(event='trial_lost', outcome='unmeasured', reason='tracking_unavailable',
                     tracking_age_ms=None if tracking_age is None else tracking_age*1000)
                if not args.continuous:
                    break
                # Stop policy updates; let the last accepted plan finish or be
                # replaced by the existing bounded return-to-center operation.
                shot_start = hold_until = None
                centering_since = now
                armed = False
                tracker = PuckTracker()
                coast = PuckCoast(args.tracking_grace_ms/1000.)
                emit(event='returning_to_center', target_x_m=policy.mid)
                continue
            if puck is not None:
                if puck[1] >= args.trigger_y_mm/1000+.005:
                    armed = True
                incoming = measured_puck is not None and puck[3] < -.04
                eligible_start = (puck[1] <= args.trigger_y_mm/1000 if args.control_when_visible
                                  else incoming and (args.start_on_approach or
                                       (armed and puck[1] <= args.trigger_y_mm/1000)))
                if shot_start is None and measured_puck is not None and eligible_start:
                    shot_id += 1
                    shot_start = received
                    centering_since = None
                    next_decision = now
                    emit(event='shot_started', monotonic_s=shot_start)
                if shot_start is not None:
                    elapsed = now-shot_start
                    if not args.control_when_visible and (elapsed >= m['episode_seconds'] or puck[3] >= 0
                            or (policy.is_2d and puck[1] < execution['y_min']-m['contact_radius'])):
                        completed += 1
                        emit(event='trial_complete', outcome='unmeasured', reason=('behind_workspace' if policy.is_2d and puck[1] < execution['y_min']-m['contact_radius'] else 'horizon_or_outgoing_puck'))
                        if not args.continuous:
                            break
                        centering_since = now
                        shot_start = None
                        emit(event='returning_to_center', target_x_m=policy.mid)
                        continue
                    if not policy.is_2d and puck[1] <= m['defense_y']+.120:
                        hold_until = now+min(.5, (puck[1]-m['defense_y'])/max(.04, -puck[3])+.10)
                        emit(event='holding_final_target', until_monotonic_s=hold_until)
                        continue
                    if args.control_when_visible and puck[1] > args.trigger_y_mm/1000:
                        # Keep tracking the entire table; no policy targets above the trigger.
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
                        observation = policy.observation(puck, mallet, reference, elapsed, **opponent_features)
                        inference_start = time.monotonic()
                        action = policy.predict(observation)
                        inference_ms = (time.monotonic()-inference_start)*1000
                        target = policy.target(action)
                        requested_target = target
                        if args.clamp_to_workspace:
                            target = constrain_target(target, execution)
                        queued = controller.target(target, **policy_move_options) if controller else False
                        entry = dict(event='decision', monotonic_s=now, elapsed_s=elapsed,
                                     target_clamped=target != requested_target,
                                     requested_target_m=requested_target,
                                     puck_extrapolated=measured_puck is None,
                                     tracking_age_ms=tracking_age*1000,
                                     observation=observation.tolist(), action=action, target_x_m=target[0] if policy.is_2d else target,
                                     frame_age_ms=(now-received)*1000, queued=queued,
                                     decision_lateness_ms=late*1000)
                        entry['inference_ms'] = inference_ms
                        if getattr(policy, 'timed_mode', False):
                            entry['requested_duration_s'] = target[4]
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
