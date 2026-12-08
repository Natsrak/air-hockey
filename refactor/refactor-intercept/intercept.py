"""Run the complete Jetson air-hockey interception pipeline."""
import argparse
from collections import Counter
import hashlib
from itertools import count
import json
import math
from pathlib import Path
import signal
import sys
import threading
import time

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.extend(str(ROOT / name) for name in ('refactor-vision', 'refactor-movement', 'refactor-homing'))

import homing
import movement
from camera_recovery import CameraReconnect
from goal_mouth import CameraGoalSweep, GOAL_MOUTH_M, GoalSweep, LostPuckSearch, SEARCH_WAIT_S
from policy import Policy, PuckTracker, PuckCoast
from score_feed import ScoreJournal, winning_side
from stall import LOW_Y_M, PuckStall, recovery_waypoints
from trajectory_video import VideoRecorder
import vision
from worker import Controller, MotionFault
from air_hockey_control.planner import MIN_MOVE_S, PlanningTimeout, clears_puck, predict
from air_hockey_control.runtime import Deterministic
from air_hockey_control.scoring import ScoreTrials, open_source


STALL_RECOVERY_HOLD_S = .25
TRAJECTORY_VIDEO_FPS = 60
CAMERA_CLOSE_RETRY_S = 10.


class CameraFault(RuntimeError):
    pass


class RehomeRequested(MotionFault):
    pass


def check_rehome_request(args):
    if getattr(args, 'rehome_requested', False):
        raise RehomeRequested('Re-home requested from the touchscreen')


def read_frame(camera, divisor):
    try:
        return camera.read(divisor)
    except (RuntimeError, TimeoutError, cv2.error) as error:
        raise CameraFault(str(error)) from error


def verify_workspace(meta, workspace):
    is_2d = meta.get('interface') == 'interception_2d_v3' or meta.get('action_size') in (2, 4, 5)
    if is_2d:
        if workspace['ymin'] > meta['y_min']*1000+.1:
            raise ValueError('Firmware minimum Y is above the trained workspace')
    # A 2D policy's x_max, like its y_max, is cut to the firmware's in runtime_limits.
    if (workspace['xmin'] > meta['x_min']*1000+.1
            or (not is_2d and workspace['xmax'] < meta['x_max']*1000-.1)
            or not workspace['xmin'] <= (meta['x_min']+meta['x_max'])*500 <= workspace['xmax']
            or not workspace['ymin'] <= meta['defense_y']*1000 <= workspace['ymax']):
        raise ValueError('Firmware workspace does not contain the trained defensive segment')


def runtime_limits(meta, workspace, clamp=False):
    """Keep model metadata intact; constrain only execution to the intersection."""
    is_2d = meta.get('interface') == 'interception_2d_v3' or meta.get('action_size') in (2, 4, 5)
    if not clamp:
        verify_workspace(meta, workspace)
        limits = dict(meta)
        if is_2d:
            limits['x_max'] = min(limits['x_max'], workspace['xmax']/1000)
            limits['y_max'] = min(limits['y_max'], workspace['ymax']/1000)
        return limits
    if not is_2d:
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


def apply_motion_y_floor(execution, workspace, config, floor_mm):
    if floor_mm is None:
        return execution
    if config.get('move_y_floor') is not True:
        raise RuntimeError('Pico firmware must support move_y_floor to enforce min_motion_y_mm')
    if not workspace['ymin'] <= floor_mm < workspace['ymax']:
        raise ValueError('min_motion_y_mm must be inside the Pico workspace')
    floor_m = floor_mm/1000
    result = dict(execution, y_min=max(execution['y_min'], floor_m),
                  defense_y=max(execution['defense_y'], floor_m), min_motion_y_mm=floor_mm)
    if result['y_min'] >= result['y_max'] or result['defense_y'] > result['y_max']:
        raise ValueError('min_motion_y_mm leaves no usable model workspace or parking point')
    return result


def lost_low_puck(stall, reason, mallet_y):
    """A lost puck counts as low when the puck was last seen low or the mallet is low."""
    return (reason == 'puck_lost' and stall.last_puck is not None
            and min(stall.last_puck[1], mallet_y) < LOW_Y_M)


def start_lost_search(search, stall, now, mallet_y, emit):
    low = bool(lost_low_puck(stall, 'puck_lost', mallet_y))  # numpy bool is not JSON
    search.start(now, low)
    emit('lost_puck_search_waiting', wait_s=SEARCH_WAIT_S, low=low)


def contact_time(puck, target, radius, horizon):
    """Seconds to first contact with a paddle at target, on the current puck ray."""
    dx, dy = puck[0]-target[0], puck[1]-target[1]
    vx, vy = puck[2], puck[3]
    speed_squared = vx*vx + vy*vy
    approach = dx*vx + dy*vy
    separation = dx*dx + dy*dy - radius*radius
    discriminant = approach*approach - speed_squared*separation
    if approach >= 0 or separation <= 0 or discriminant < 0:
        return None
    seconds = separation / (-approach + math.sqrt(discriminant))
    return float(seconds) if 0 < seconds <= horizon else None


def require_trajectory_trace(config):
    if config.get('trajectory_trace_version') != 1:
        raise RuntimeError('Pico firmware must support trajectory trace version 1')


def run_trials(args, policy, execution, camera, profile, settings, controller, emit, deadline,
               park_timeout, score=None, watchdog_s=.12, decision_ids=None, video_segment=None):
    m = policy.meta
    stop_on_win = getattr(args, 'scoreboard_game', False)
    play = policy.play(execution) if isinstance(policy, Deterministic) else None
    table = settings['table']
    center = [policy.mid, execution['defense_y']] if policy.is_2d else policy.mid
    min_y_m = 0. if policy.is_2d else m['defense_y'] + .100
    visible_y_m = min(args.trigger_y_mm, args.visible_return_y_mm) / 1000
    return_y_m = args.visible_return_y_mm / 1000
    matrix = vision.tracking_matrix(profile['matrix'], args.downsample)
    hsv = vision.detector_settings(settings['hsv'], args.downsample)
    policy_move_options = {}
    if args.goal_directed_speed_m_s:
        policy_move_options = dict(
            goal=(table['width_mm']/2000, table['length_mm']/1000),
            arrival_speed=args.goal_directed_speed_m_s,
        )
    tracker = PuckTracker()
    coast = PuckCoast(args.tracking_grace_ms/1000.)
    start = time.monotonic()
    shot_start = hold_until = centering_since = None
    search_until = None
    trial_horizon = args.trial_seconds if score else m['episode_seconds']
    search_sent = False
    armed = False
    stall = PuckStall() if args.continuous_play and controller else None
    goal_sweep = GoalSweep() if stall and policy.is_2d and controller.workspace else None
    # Lost low puck: n recovery, wait, goal-mouth sweeps, repeat until the puck is seen.
    lost_search = LostPuckSearch() if goal_sweep else None
    recovery_moves = ()
    recovery_started = recovery_reason = None
    recovery_mallet_y = math.inf
    recovery_hold_until = start
    next_decision = start
    planning_budget = min(.075, .60 * watchdog_s)
    center_goal_only = False
    next_planning_notice = start
    last_benchmark_state = -math.inf

    def video_source():
        if video_segment is None:
            return {}
        return dict(video_segment=video_segment, video_frame=camera.consumed)

    while time.monotonic() < deadline:
        if controller:
            if stop_on_win and controller.game_over:
                return
            check_rehome_request(args)
            controller.heartbeat()
        frame = read_frame(camera, args.downsample)
        if video_segment is not None and camera.received >= deadline:
            break
        check_rehome_request(args)
        if score:
            score.tick(time.monotonic())
        now, received = time.monotonic(), camera.received
        if controller:
            controller.check()
            if video_segment is not None:
                state = controller.benchmark_state(last_benchmark_state)
                if state is not None:
                    last_benchmark_state, mallet = state
                    emit('trajectory_mallet_state', monotonic_s=last_benchmark_state,
                         mallet=list(mallet), video_segment=video_segment)
            for event in controller.drain_events():
                if goal_sweep and event['event'] == 'move_rejected':
                    goal_sweep.rejected(event, emit)
                if lost_search and event['event'] == 'move_rejected' and lost_search.rejected(event, emit):
                    stall.loss_handled = False  # retry the n recovery
                if event['event'] == 'move_rejected' and recovery_moves:
                    recovery_move = recovery_moves[0]
                    recovery_xy = recovery_move if policy.is_2d else (recovery_move, execution['defense_y'])
                    if recovery_xy == (event['target_x_m'], event['target_y_m']):
                        emit('stall_recovery_rejected', target_m=recovery_move, reason=event['reason'])
                        recovery_moves = ()
                        if recovery_reason == 'stationary_puck':
                            stall.handled(recovery_reason)
                        elif lost_search and recovery_reason == 'puck_lost':
                            start_lost_search(lost_search, stall, now, recovery_mallet_y, emit)
                if play:
                    if event['event'] in ('move_rejected', 'camera_timing_skipped'):
                        play.rejected()
                    event['controller'] = 'deterministic'
                emit(**event)
            if stop_on_win and controller.game_over:
                return
        if now-received > camera.max_age_s:
            raise CameraFault('Camera frame too old')
        # Preview and cancellation remain responsive during hold and centering.
        if args.preview:
            cv2.imshow(('2D' if policy.is_2d else '1D')+' policy - q quits', frame)
            if cv2.waitKey(1) & 255 in (27, ord('q')):
                raise KeyboardInterrupt
        if centering_since is not None:
            if now-centering_since >= park_timeout:
                raise MotionFault('Return to center timed out')
            if controller:
                # A pending policy MOVE may temporarily prevent queuing center.
                controller.target(center)
            if ((controller is None or controller.settled_at(center, now))
                    and (score is None or score.active is None)):
                if play:
                    play.reset()
                tracker = PuckTracker()
                coast = PuckCoast(args.tracking_grace_ms/1000.)
                shot_start = hold_until = centering_since = None
                armed = False
                next_decision = now
                emit(event='ready_for_next_trial', trigger_y_mm=args.trigger_y_mm,
                     message=('waiting for reliable visible puck' if args.control_when_visible
                              else 'waiting for incoming puck' if args.start_on_approach
                              else 'return puck beyond trigger'))
                if not args.continuous:
                    break
                continue
            continue
        if hold_until is not None:
            if now >= hold_until:
                emit(event='trial_complete', outcome='unmeasured', reason='final_target_hold_finished',
                     **video_source())
                if score:
                    score.release(now)
                if not args.continuous and score is None:
                    break
                centering_since = now
                shot_start = None
                emit(event='returning_to_center', target_x_m=policy.mid)
            continue
        try:
            vision_options = {'goal_mouth': GOAL_MOUTH_M} if goal_sweep else {}
            reading = vision.observe(frame, matrix, hsv, table, min_y_m, **vision_options)
        except (cv2.error, ValueError) as error:
            raise CameraFault(str(error)) from error
        puck = tracker.update(received, reading['puck_xy_m'])
        measured_puck = puck
        if play:
            play.observe(measured_puck, received)
        estimated, tracking_age = coast.update(received, measured_puck)
        if shot_start is not None and puck is None:
            puck = estimated
            if puck is not None and not (0 <= puck[0] <= table['width_mm']/1000
                                        and 0 <= puck[1] <= table['length_mm']/1000):
                puck = None
        now = time.monotonic()
        if now-received > camera.max_age_s:
            raise CameraFault('Puck observation became stale during processing')
        check_rehome_request(args)
        if args.continuous_play:
            if goal_sweep:
                ready = goal_sweep.observe(reading.get('goal_puck_xy_m'), reading['puck_xy_m'], received)
                if not recovery_moves and goal_sweep.step(ready, controller, now, park_timeout, emit):
                    stall = PuckStall()
                    lost_search.cancel()
                    if play:
                        play.reset()
                    continue
            if puck is None and coast.last is not None:
                if controller and not recovery_moves:
                    controller.discard_unsent_target()
                coast = PuckCoast(args.tracking_grace_ms/1000.)
                next_decision = now
                emit(event='puck_tracking_lost', tracking_age_ms=tracking_age*1000, **video_source())
            if stall:
                stall.observe(measured_puck, received)
                if recovery_moves:
                    recovery_move = recovery_moves[0]
                    settled = controller.settled_at(recovery_move, now)
                    remaining = recovery_moves[1:]
                    if not settled or (remaining and not controller.target(remaining[0])):
                        if now - recovery_started >= park_timeout:
                            raise MotionFault('Stall recovery move timed out')
                        continue
                    recovery_moves = remaining
                    if remaining:
                        recovery_started = now
                        continue
                    recovery_hold_until = now + STALL_RECOVERY_HOLD_S
                    emit('stall_recovery_complete', target_m=recovery_move, hold_s=STALL_RECOVERY_HOLD_S)
                    if lost_search and recovery_reason == 'puck_lost':
                        start_lost_search(lost_search, stall, now, recovery_mallet_y, emit)
                if lost_search and lost_search.active:
                    # Checked every frame, so between every search move.
                    seen = measured_puck is not None or reading.get('goal_puck_xy_m') is not None
                    if lost_search.watching:
                        # Normal play runs; stall detection takes over once it re-arms.
                        if not stall.loss_handled:
                            lost_search.cancel()
                        elif lost_search.lost_again(seen, now):
                            lost_search.cancel()
                            stall.loss_handled = False
                            emit('lost_puck_search_lost_again')
                    elif lost_search.found(seen, now):
                        emit('lost_puck_search_found')
                    else:
                        if lost_search.step(controller, now, park_timeout, emit):
                            stall.loss_handled = False  # the next frame queues the recovery again
                        continue
                if now < recovery_hold_until:
                    if recovery_reason == 'stationary_puck':
                        stall.handled(recovery_reason)
                    continue
                reason = stall.reason(received)
                if shot_start is not None and reason:
                    position = controller.idle_position(now)
                    if position is not None:
                        waypoints = recovery_waypoints(stall.last_puck, position, execution, controller.workspace,
                                                       policy.is_2d, stationary_sweep=reason == 'stationary_puck')
                        if not waypoints:
                            stall.handled(reason)
                            emit('stall_recovery_unavailable', reason=reason)
                            if lost_search and reason == 'puck_lost':
                                # No recovery path from here: still wait, sweep if low, and retry.
                                start_lost_search(lost_search, stall, now, position[1], emit)
                        elif controller.target(waypoints[0]):
                            recovery_moves, recovery_started = waypoints, now
                            recovery_reason = reason
                            recovery_mallet_y = position[1]
                            stall.handled(reason)
                            next_decision = now
                            center_goal_only = False
                            if play:
                                play.reset()
                            emit('stall_recovery_queued', reason=reason, target_m=waypoints[0], waypoints_m=waypoints,
                                 last_puck_m=stall.last_puck, **video_source())
                    continue
            if puck is None:
                continue
        if shot_start is not None and puck is None:
            if (not play and args.control_when_visible and policy.is_2d and controller and args.occlusion_search_mm
                    and tracking_age is not None and tracking_age >= args.tracking_grace_ms/1000):
                if search_until is None:
                    search_until = now + .5  # Wait briefly for the previous MOVE to settle.
                if now < search_until:
                    if not search_sent and reading['eligible_count'] == 0:
                        target = controller.search_forward(args.occlusion_search_mm/1000,
                                                           args.occlusion_search_s)
                        if target is not None:
                            search_sent = True
                            search_until = now + args.occlusion_search_s + .25
                            emit(event='puck_search_started', target_m=target,
                                 duration_s=args.occlusion_search_s)
                    continue
            emit(event='trial_lost', outcome='unmeasured', reason='tracking_unavailable',
                 tracking_age_ms=None if tracking_age is None else tracking_age*1000, **video_source())
            if score:
                score.release(now)
            if not args.continuous and score is None:
                break
            # Stop policy updates; let the last accepted plan finish or be
            # replaced by the existing bounded return-to-center operation.
            shot_start = hold_until = None
            search_until, search_sent = None, False
            centering_since = now
            armed = False
            tracker = PuckTracker()
            coast = PuckCoast(args.tracking_grace_ms/1000.)
            emit(event='returning_to_center', target_x_m=policy.mid)
            continue
        if puck is not None:
            if measured_puck is not None and search_until is not None:
                if search_sent:
                    emit(event='puck_search_reacquired', puck_xy_m=measured_puck[:2].tolist())
                search_until, search_sent = None, False
            if not args.continuous_play and puck[1] >= args.trigger_y_mm/1000+.005:
                armed = True
            stalled = play is not None and play.is_stalled(received)
            incoming = measured_puck is not None and puck[3] < -.04 and not stalled
            # Deterministic visible mode plans on incoming pucks across the rink.
            # Its stationary-puck staging still starts in the defensive area.
            visible_eligible = puck[1] <= visible_y_m or (play is not None and incoming)
            eligible_start = (visible_eligible if args.control_when_visible
                              else incoming and (args.start_on_approach or
                                   (armed and puck[1] <= args.trigger_y_mm/1000)))
            if (shot_start is None and measured_puck is not None
                    and (args.continuous_play or eligible_start)):
                shot_start = received
                centering_since = None
                next_decision = now
                center_goal_only = False
                if score:
                    score.start(shot_start)
                emit(event='shot_started', monotonic_s=shot_start,
                     **({'initial_puck': measured_puck.tolist()} if play or score else {}))
            if shot_start is not None:
                elapsed = now-shot_start
                if (args.control_when_visible and measured_puck is not None
                        and measured_puck[1] > return_y_m
                        and (play is None or (measured_puck[3] > .04 and not stalled))):
                    emit(event='trial_complete', outcome='unmeasured', reason='puck_past_return_line',
                         return_y_mm=args.visible_return_y_mm, **video_source())
                    if score:
                        score.release(now)
                    centering_since, shot_start = now, None
                    emit(event='returning_to_center', target_x_m=policy.mid)
                    continue
                if not args.continuous_play and (
                        ((play or score) and elapsed >= trial_horizon) or
                        (not args.control_when_visible and (elapsed >= trial_horizon
                         or (not play and puck[3] >= 0)
                         or (policy.is_2d and puck[1] < execution['y_min']-m['contact_radius'])))):
                    emit(event='trial_complete', outcome='unmeasured',
                         reason=('behind_workspace' if policy.is_2d and puck[1] < execution['y_min']-m['contact_radius']
                                 else 'horizon_or_outgoing_puck'), **video_source())
                    if score:
                        score.release(now)
                    if not args.continuous and score is None:
                        break
                    centering_since = now
                    shot_start = None
                    emit(event='returning_to_center', target_x_m=policy.mid)
                    continue
                if not args.continuous_play and not policy.is_2d and puck[1] <= m['defense_y']+.120:
                    hold_until = now+min(.5, (puck[1]-m['defense_y'])/max(.04, -puck[3])+.10)
                    emit(event='holding_final_target', until_monotonic_s=hold_until)
                    continue
                if args.control_when_visible and not visible_eligible:
                    # Keep tracking, but wait for a measurement before ending the trial.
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
                    if play:
                        if measured_puck is not None:
                            settled = (lambda target: controller.settled_at(target, now)) if controller else lambda _: False
                            lead = args.camera_timing_lead_ms / 1000 if controller else 0.
                            planning_reserve = min(.015, m['control_period']/3) if controller else 0.
                            if controller:
                                controller.heartbeat()
                            fresh_until = received + camera.max_age_s
                            # Leave time for the final collision check and the serial worker.
                            plan_until = min(now + planning_budget, fresh_until - .010)
                            try:
                                horizon = 1.5 if args.continuous_play else min(1.5, trial_horizon - elapsed)
                                decision = play.decide(measured_puck, mallet, received, now,
                                                       lead + planning_reserve, horizon, settled,
                                                       deadline=plan_until, center_only=center_goal_only)
                                if time.monotonic() >= plan_until:
                                    raise PlanningTimeout()
                            except PlanningTimeout:
                                finished = time.monotonic()
                                center_goal_only = True
                                if finished >= next_planning_notice:
                                    emit(event='deterministic_plan_skipped', reason='planning_budget_exhausted',
                                         planning_ms=(finished-now)*1000,
                                         frame_age_ms=(finished-received)*1000)
                                    next_planning_notice = finished + 1.
                                continue
                            finished = time.monotonic()
                            check_rehome_request(args)
                            log_deterministic_decision(decision, play, controller, args, now, received,
                                                       finished, measured_puck, emit, fresh_until=fresh_until,
                                                       on_request=stall.request if stall else None)
                        continue
                    observation = policy.observation(puck, mallet, reference, elapsed)
                    inference_start = time.monotonic()
                    action = policy.predict(observation)
                    inference_ms = (time.monotonic()-inference_start)*1000
                    target = policy.target(action)
                    requested_target = target
                    trace = {}
                    if decision_ids is not None:
                        trace = dict(decision_id=next(decision_ids),
                                     model_xy_m=target[:2] if policy.is_2d else [target, m['defense_y']],
                                     model_velocity_m_s=target[2:4] if policy.velocity_mode else None,
                                     model_duration_s=target[4] if policy.timed_mode else None,
                                     **video_source())
                    if (args.clamp_to_workspace or 'min_motion_y_mm' in execution
                            or (policy.is_2d and execution['y_max'] < m['y_max'])):
                        target = constrain_target(target, execution)
                    if time.monotonic()-received > camera.max_age_s:
                        if trace:
                            emit('decision', monotonic_s=now, action=action, queued=False,
                                 timing_skipped='stale_observation', **trace)
                        raise CameraFault('Puck observation became stale during inference')
                    timing = {}
                    move_options = policy_move_options
                    if args.camera_intercept_timing:
                        eta = (contact_time(measured_puck, target, m['contact_radius'],
                                            min(5., m['episode_seconds']-elapsed))
                               if measured_puck is not None else None)
                        timing['predicted_contact_s'] = eta
                        if eta is None:
                            timing['timing_skipped'] = ('no_fresh_puck_measurement' if measured_puck is None
                                                        else 'no_future_contact_with_target')
                        else:
                            deadline_at = received + eta - args.camera_timing_lead_ms/1000
                            move_options = dict(policy_move_options, arrival_deadline=deadline_at)
                            if deadline_at-time.monotonic() < .02:
                                timing['timing_skipped'] = 'contact_too_soon'
                    if trace:
                        move_options = dict(move_options, decision_id=trace['decision_id'])
                        if 'timing_skipped' not in timing:
                            trace['queue_requested_monotonic_s'] = time.monotonic()
                    queued = False
                    if controller and 'timing_skipped' not in timing:
                        check_rehome_request(args)
                        if stall:
                            stall.request(target[:2] if policy.is_2d else (target, execution['defense_y']),
                                          received)
                        queued = controller.target(target, **move_options)
                    entry = dict(event='decision', monotonic_s=now, elapsed_s=elapsed,
                                 target_clamped=target != requested_target,
                                 requested_target_m=requested_target,
                                 puck_extrapolated=measured_puck is None,
                                 tracking_age_ms=tracking_age*1000,
                                 observation=observation.tolist(), action=action, target_x_m=target[0] if policy.is_2d else target,
                                 frame_age_ms=(now-received)*1000, queued=queued,
                                 decision_lateness_ms=late*1000, **timing, **trace)
                    entry['inference_ms'] = inference_ms
                    if getattr(policy, 'timed_mode', False):
                        entry['requested_duration_s'] = target[4]
                    if policy.is_2d:
                        entry['target_y_m'] = target[1]
                    emit(**entry)


def log_deterministic_decision(decision, play, controller, args, now, received, finished, puck, emit,
                               fresh_until=math.inf, on_request=None):
    fields = dict(event='decision', controller='deterministic', monotonic_s=now,
                  planning_ms=(finished - now) * 1000, frame_age_ms=(now-received) * 1000,
                  queued=False, puck_stalled=play.is_stalled(received))
    if time.monotonic() >= fresh_until:
        fields['timing_skipped'] = 'stale_observation'
        emit(**fields)
        return
    if decision is not None:
        candidate, index, contact_at = decision
        move = candidate.moves[index]
        lead = args.camera_timing_lead_ms / 1000
        if contact_at is not None:
            deadline = contact_at - lead
            duration = deadline - finished
            if controller and duration >= MIN_MOVE_S:
                mallet, _ = controller.snapshot(finished)
                path = play.planner.preview(mallet, move.target, move.velocity, duration)
                legs = predict(play.planner.table, puck, candidate.contact_s)
                if path is not None and clears_puck(path, finished - received + lead, duration,
                                                     legs, play.planner.table.contact_radius):
                    if time.monotonic() < fresh_until:
                        if on_request:
                            on_request(move.target, received)
                        fields['queued'] = controller.target((*move.target, *move.velocity),
                                                             arrival_deadline=deadline)
                    else:
                        fields['timing_skipped'] = 'stale_observation'
        else:
            # Pico reserves a few milliseconds to hand off before starting the cubic.
            duration = move.duration + .005
            if controller:
                if on_request:
                    on_request(move.target, received)
                fields['queued'] = controller.target((*move.target, *move.velocity),
                                                     arrival_duration=duration)
        if fields['queued']:
            play.sent(candidate, index, contact_at, finished, puck, received)
        move_kind = ('stage' if index < len(candidate.moves) - 1
                     else 'block' if candidate.family == 'block' else 'goal_strike')
        fields.update(shot_family=candidate.family, move_kind=move_kind, waypoint=index,
                      target_x_m=move.target[0],
                      target_y_m=move.target[1], strike_velocity_m_s=move.velocity,
                      path_m=candidate.path_m, predicted_contact_monotonic_s=contact_at,
                      requested_duration_s=max(0., duration))
    emit(**fields)


def diagnostic_metadata(value):
    """Represent missing training metrics as null in startup diagnostics."""
    if isinstance(value, dict):
        return {key: diagnostic_metadata(item) for key, item in value.items()}
    if isinstance(value, list):
        return [diagnostic_metadata(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class Diagnostics:
    PADDLE_ONLY_EVENTS = {
        'ready', 'trial_aborted', 'motion_fault', 'motion_paused', 'stop_failed',
        'camera_recovery_waiting', 'camera_warning',
        'waiting_for_pico_usb', 'pico_usb_lost', 'pico_usb_restored', 'session_failed',
        'resuming_after_limit_backoff',
        'manual_rehome_available', 'manual_rehome_started', 'manual_rehome_complete',
        'score_reset_available', 'score_reset_sent', 'score_reset_accepted', 'score_reset_failed',
        'scoreboard_auto_reset',
        'pico_reconnect_uptime',
        'automatic_rehome', 'automatic_rehome_complete', 'puck_search_started',
        'puck_search_reacquired', 'score_source_error', 'trial_score', 'deterministic_plan_skipped',
        'stall_recovery_queued', 'stall_recovery_complete', 'stall_recovery_rejected',
        'stall_recovery_unavailable',
        'goal_sweep_queued', 'goal_sweep_complete', 'goal_sweep_rejected',
        'goal_sweep_unavailable',
        'lost_puck_search_waiting', 'lost_puck_search_sweep', 'lost_puck_search_sweeps_done',
        'lost_puck_search_found', 'lost_puck_search_rejected', 'lost_puck_search_unavailable',
        'lost_puck_search_retry', 'lost_puck_search_lost_again',
        'scoreboard', 'scoreboard_read_failed',
    }

    def __init__(self, path, print_decisions, paddle_only=False):
        self.log = path.open('x', buffering=1) if path else None
        self.print_decisions = print_decisions
        self.paddle_only = paddle_only
        self.shot_id = self.completed = 0
        self.rejections = Counter()
        self.score_journal = ScoreJournal()

    def emit(self, event, **fields):
        if event == 'scoreboard':
            self.score_journal.append(fields)
        elif event == 'score_reset_accepted':
            # Like sync_scoreboard's reset: a later Pico reboot must not restore the old totals.
            self.score_journal.append(dict(kind='reset_requested'))
        if event == 'shot_started':
            self.shot_id += 1
        elif event == 'trial_complete':
            self.completed += 1
        show = event != 'decision' or self.print_decisions
        if event.startswith('trajectory_'):
            show = False
        if event == 'move_rejected':
            reason = fields['reason']
            self.rejections[reason] += 1
            count = self.rejections[reason]
            show = count == 1 or count % 25 == 0
            fields['count_for_reason'] = count
        if self.paddle_only:
            deterministic_motion = fields.get('controller') == 'deterministic' and (
                (event == 'decision' and fields.get('queued'))
                or (event == 'accepted' and fields.get('arrival_speed_m_s', 0.) > 0.)
                or (event == 'move_rejected' and show)
            )
            show = (deterministic_motion or event in self.PADDLE_ONLY_EVENTS
                    or (event == 'home_status' and fields['reply'].get('status') == 'ERROR')
                    or (event == 'ready_for_next_trial' and 'recovered_from' in fields))
        if event == 'home_status' and fields['reply'].get('event') == 'unexpected_home_switch_cleared':
            show = False  # Serial transport already prints this warning.
        if not show and self.log is None:
            return
        entry = json.dumps(dict(event=event, shot_id=self.shot_id, completed=self.completed, **fields),
                           allow_nan=False)
        if show:
            if event == 'ready' and (self.paddle_only or not self.print_decisions):
                timing = ' · camera timing' if fields.get('camera_intercept_timing') else ''
                mode = fields['trigger_mode']
                line = ''
                if mode == 'visible':
                    line = f' · return line {fields["visible_return_y_mm"]:g} mm'
                elif mode != 'continuous':
                    line = f' · trigger {fields["trigger_y_mm"]:g} mm'
                selected = Path(fields['model']).name if fields.get('model') else 'Deterministic'
                print(f'READY · {selected} · {mode}{line}{timing}', flush=True)
            else:
                print(entry, flush=True)
        if self.log:
            try:
                self.log.write(entry + '\n')
            except OSError as error:
                log, self.log = self.log, None
                try:
                    log.close()
                except OSError:
                    pass
                print(f'Diagnostic log unavailable: {error}', file=sys.stderr, flush=True)

    def close(self):
        if self.log:
            self.log.close()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', nargs='?', type=Path)
    parser.add_argument('--controller', choices=('rl', 'deterministic'), default='rl')
    parser.add_argument('--deterministic-config', type=Path, default=HERE / 'deterministic.json')
    parser.add_argument('--trial-seconds', default=6., type=float, help='Physical benchmark trial horizon')
    parser.add_argument('--benchmark', action='store_true', help='Log physical trial scores')
    parser.add_argument('--score-source', help='Non-blocking scoreboard adapter as module:factory')
    parser.add_argument('--scoreboard-game', action='store_true', help='Stop the robot when the Pico reports a winner')
    parser.add_argument('--reset-scoreboard', action='store_true', help='Reset the physical scoreboard before play')
    parser.add_argument('--config', type=Path)
    for section in ('vision', 'homing', 'movement'):
        parser.add_argument(f'--{section}-config', type=Path,
                            default=ROOT / f'refactor-{section}/settings.json')
    vision.add_opponent_tracking_flags(parser)
    parser.add_argument('--port')
    parser.add_argument('--source')
    parser.add_argument('--camera-format', choices=vision.CAMERA_FORMATS, help='Override the V4L2 capture format')
    parser.add_argument('--downsample', type=int, choices=(1, 2, 4, 8))
    parser.add_argument('--log', type=Path)
    parser.add_argument('--trace-trajectories', action='store_true',
                        help='Record live RL decisions and committed Pico trajectories in --log')
    parser.add_argument('--record-video', type=Path, metavar='DIR',
                        help=f'Record up to {TRAJECTORY_VIDEO_FPS} fps of rink footage for offline overlays in a new directory')
    parser.add_argument('--validate', action='store_true', help='Validate JSON and model without opening devices')
    for name in ('execute', 'continuous', 'preview', 'clamp-to-workspace', 'print-decisions',
                 'paddle-only', 'camera-intercept-timing'):
        flags = parser.add_mutually_exclusive_group()
        flags.add_argument(f'--{name}', action='store_true', default=None)
        flags.add_argument(f'--no-{name}', dest=name.replace('-', '_'), action='store_false')
    for name in ('seconds', 'trigger-y-mm', 'tracking-grace-ms', 'camera-timing-lead-ms'):
        parser.add_argument(f'--{name}', type=float)
    trigger = parser.add_mutually_exclusive_group()
    trigger.add_argument('--trigger-mode', choices=('continuous', 'crossing', 'visible', 'approach'))
    trigger.add_argument('--control-when-visible', dest='trigger_mode', action='store_const', const='visible')
    trigger.add_argument('--start-on-approach', dest='trigger_mode', action='store_const', const='approach')
    parser.add_argument('--continuous-play-default', action='store_true', help=argparse.SUPPRESS)
    aim = parser.add_mutually_exclusive_group()
    aim.add_argument('--goal-directed-speed-m-s', type=float)
    aim.add_argument('--aim-at-goal', dest='goal_directed_speed_m_s', action='store_const', const=.2)
    return parser.parse_args()


def configure(args):
    use_launcher_default = args.config is None and args.continuous_play_default
    if args.config is None:
        args.config = HERE / 'settings.json'
    settings = json.loads(args.config.read_text())
    if not math.isfinite(args.trial_seconds) or args.trial_seconds <= 0:
        raise ValueError('Trial seconds must be positive and finite')
    if args.camera_intercept_timing is None:
        args.camera_intercept_timing = settings.get('camera_intercept_timing', False)
    if args.camera_timing_lead_ms is None:
        args.camera_timing_lead_ms = settings.get('camera_timing_lead_ms', 5)
    if type(args.camera_intercept_timing) is not bool:
        raise ValueError('camera_intercept_timing must be true or false')
    if (type(args.camera_timing_lead_ms) not in (int, float)
            or not 0 <= args.camera_timing_lead_ms <= 100):
        raise ValueError('camera_timing_lead_ms must be between 0 and 100')
    for key in ('execute', 'preview', 'continuous', 'clamp_to_workspace', 'print_decisions',
                'seconds', 'trigger_y_mm', 'tracking_grace_ms', 'goal_directed_speed_m_s'):
        if getattr(args, key) is None:
            setattr(args, key, settings[key])
    for key in ('execute', 'preview', 'continuous', 'clamp_to_workspace', 'print_decisions'):
        if type(getattr(args, key)) is not bool:
            raise ValueError(f'interception.{key} must be true or false')
    for key in ('seconds', 'trigger_y_mm', 'tracking_grace_ms', 'goal_directed_speed_m_s'):
        value = getattr(args, key)
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError(f'interception.{key} must be numeric and finite')
    supports_continuous_play = args.continuous and not (args.benchmark or args.score_source)
    if args.scoreboard_game and (not args.execute or not supports_continuous_play):
        raise ValueError('Scoreboard games require live continuous play without benchmark scoring')
    if args.reset_scoreboard and not args.scoreboard_game:
        raise ValueError('--reset-scoreboard requires --scoreboard-game')
    if args.trigger_mode is None:
        args.trigger_mode = ('continuous' if use_launcher_default and supports_continuous_play
                             else settings['trigger_mode'])
    if args.trigger_mode not in ('continuous', 'crossing', 'visible', 'approach'):
        raise ValueError('trigger_mode must be continuous, crossing, visible, or approach')
    args.continuous_play = args.trigger_mode == 'continuous'
    if args.continuous_play and not supports_continuous_play:
        raise ValueError('Continuous play requires continuous mode without scored trials')
    args.control_when_visible = args.trigger_mode == 'visible'
    args.start_on_approach = args.trigger_mode == 'approach'
    if args.control_when_visible and not args.continuous:
        raise ValueError('Visible control requires continuous mode')
    if args.seconds < 0 or (args.seconds == 0 and not args.continuous):
        raise ValueError('Session seconds must be positive or 0 for unlimited continuous mode')
    if not 0 <= args.tracking_grace_ms <= 120:
        raise ValueError('Tracking grace must be between 0 and 120 ms')

    base = args.config.resolve().parent
    if args.record_video is not None and not args.trace_trajectories:
        raise ValueError('--record-video requires --trace-trajectories')
    if args.record_video is not None and not math.isfinite(args.seconds):
        raise ValueError('--record-video requires a finite --seconds value')
    if args.trace_trajectories:
        if args.log is None:
            raise ValueError('--trace-trajectories requires an explicit --log path')
        if not args.execute or args.controller != 'rl':
            raise ValueError('--trace-trajectories requires live RL execution')
    if args.log is None and settings['log'] is not None:
        args.log = base / settings['log']
    camera = vision.load_settings(args.vision_config, opponent_tracking=args.opponent_tracking,
                                  camera_format=args.camera_format)
    if args.controller == 'deterministic':
        if args.model is not None:
            raise ValueError('Deterministic mode uses --deterministic-config')
        args.camera_intercept_timing = False
        args.goal_directed_speed_m_s = 0.
        policy = Deterministic(args.deterministic_config, camera['table'], args.execute)
    else:
        if args.model is None:
            args.model = base / settings['model']
        policy = Policy(args.model)
        if policy.observation_size == 16:
            raise ValueError('Opponent-position inputs are disabled. Select an 8- or 12-input model.')
        if args.camera_intercept_timing and (args.trigger_mode != 'crossing' or not policy.is_2d
                                            or policy.timed_mode):
            raise ValueError('Camera intercept timing requires crossing mode and a 2D model without model timing')
    if policy.meta.get('action_size', 1 if not policy.is_2d else 2) != (
        5 if policy.timed_mode else 4 if policy.velocity_mode else 2 if policy.is_2d else 1
    ):
        raise ValueError('Action size does not match the controller interface')
    if not 0 <= args.goal_directed_speed_m_s <= policy.meta['max_speed']:
        raise ValueError('Goal-directed speed must be between 0 and the model speed limit')
    if args.score_source:
        module, separator, factory = args.score_source.partition(':')
        if not separator or not module or not factory:
            raise ValueError('Score source must be module:factory')
    if args.clamp_to_workspace and (not args.execute or not policy.is_2d):
        raise ValueError('Workspace clamping requires --execute and a 2D controller')

    motors = movement.load_settings(args.movement_config)
    home = homing.load_settings(args.homing_config)
    if args.port is not None:
        if not args.port.strip():
            raise ValueError('Serial port override must be nonempty')
        motors['port'] = args.port
    if args.source is not None:
        if not args.source.strip():
            raise ValueError('Camera source override must be nonempty')
        camera['camera']['source'] = args.source
    args.downsample = camera['camera']['downsample'] if args.downsample is None else args.downsample
    table = camera['table']
    args.min_motion_y_mm = settings.get('min_motion_y_mm')
    floor = args.min_motion_y_mm
    if floor is not None and (not policy.is_2d or type(floor) not in (int, float)
                              or not 0 <= floor < table['length_mm']):
        raise ValueError('min_motion_y_mm must be null or a Y position inside the rink for a 2D policy')
    return_y = settings.get('visible_return_y_mm')
    args.visible_return_y_mm = table['length_mm']/2 if return_y is None else return_y
    if (type(args.visible_return_y_mm) not in (int, float)
            or not 0 < args.visible_return_y_mm < table['length_mm']):
        raise ValueError('visible_return_y_mm must be null or a position inside the rink')
    args.occlusion_search_mm = settings.get('occlusion_search_mm', 25)
    args.occlusion_search_s = settings.get('occlusion_search_s', 1)
    if (type(args.occlusion_search_mm) not in (int, float) or not 0 <= args.occlusion_search_mm <= 100
            or type(args.occlusion_search_s) not in (int, float) or not .25 <= args.occlusion_search_s <= 3
            or args.occlusion_search_mm/args.occlusion_search_s > 50):
        raise ValueError('Occlusion search requires 0–100 mm, 0.25–3 seconds, and at most 50 mm/s average')
    meta = policy.meta
    line_mm = camera['zone_dots']['end_offset_mm']
    # Goal-aware position policies use absolute XY and their own parking line.
    if (not isinstance(policy, Deterministic) and meta['interface'] not in Policy.GOAL_POSITION_INTERFACES
            and abs(line_mm - meta['defense_y'] * 1000) > .1):
        raise ValueError(f'Camera defensive line {line_mm:g} mm differs from model {meta["defense_y"]*1000:g} mm')
    if not args.continuous_play and not line_mm + 120 < args.trigger_y_mm < table['length_mm']:
        raise ValueError('Trigger must be ahead of the exclusion zone and inside the rink')
    if not 0 <= meta['x_min'] < meta['x_max'] <= table['width_mm']/1000 or (
        policy.is_2d and not 0 <= meta['y_min'] < meta['y_max'] <= table['length_mm']/1000
    ):
        raise ValueError('Trained workspace exceeds the measured rink')
    if isinstance(policy, Deterministic):
        movement.motion_limits(policy.meta)
    return policy, camera, motors, home


def new_camera(settings):
    fields = settings['camera']
    return vision.LatestCamera(fields['source'], fields['width'], fields['height'], fields['fps'],
                               fields['stall_timeout_s'], fields['max_age_ms']/1000,
                               camera_format=fields['format'])


def calibration(camera, settings, args, emit):
    emit('calibrating', message='Keep all five blue dots visible')
    profile, rejected, reason = vision.calibrate(camera, settings)
    check_camera(camera, args)
    emit('calibrated', profile=profile, rejected_frames=rejected, last_reason=reason)
    return profile


def check_camera(camera, args):
    read_frame(camera, args.downsample)
    if time.monotonic() - camera.received > camera.max_age_s:
        raise CameraFault('Camera could not supply a fresh frame')


def recover_game_camera(reconnect, controller, args, execution, deadline, park_timeout, emit, warn):
    sweep = CameraGoalSweep(controller, execution)
    last_error = None
    while time.monotonic() < deadline:
        check_rehome_request(args)
        for event in controller.drain_events():
            if event['event'] == 'move_rejected':
                sweep.rejected(event)
            emit(**event)
        if controller.game_over:
            return
        controller.heartbeat()
        receiving = reconnect.receiving()
        warn(not receiving)
        finished = not reconnect.thread.is_alive()
        result = reconnect.take()
        if result is not None:
            controller.discard_unsent_target()
            return result
        if finished:
            raise CameraFault(reconnect.error or 'Camera recovery worker exited')
        if reconnect.error and reconnect.error != last_error:
            last_error = reconnect.error
            emit('camera_recovery_retry', reason=last_error)
        if not receiving:
            target = sweep.step(time.monotonic(), park_timeout)
            if target is not None:
                emit('camera_recovery_sweep', target_m=target)
        else:
            controller.discard_unsent_target()
        time.sleep(min(.02, controller.timeout / 4))


def arm_motion(client, policy, execution, workspace, settings):
    center = [policy.mid, execution['defense_y']]
    state = movement.move(client, center, workspace, settings['park_timeout_s'])
    floor = execution.get('min_motion_y_mm')
    if floor is not None and state['y_mm'] < floor-.001:
        raise RuntimeError(f'Parked Y {state["y_mm"]} mm is below the configured {floor} mm floor')
    return state


def prepare_recovery(client, workspace, settings):
    client.ser.timeout = .1
    movement.disable_stream(client)
    recovering = client.limit_recovery_seen
    state = movement.verify_recovery(client, workspace, settings['recovery_timeout_s'])
    homing.switches(client, require_clear=True)
    client.limit_recovery_seen = False
    return state if recovering and state.get('limit_recovery_phase') == 'backoff_complete' else None


def sync_scoreboard(client, firmware, emit, journal=None, reset=False, resolve=False, new_game=False):
    """Read the score with a snapshot and return it.

    reset: zero the score now (--reset-scoreboard). Raises if the Pico can't confirm 0-0.
    resolve: touchscreen games. Never leave the Pico waiting for a score it doesn't know:
    after a Pico reboot, restore the journal's score, otherwise zero it. A failure here
    is reported and play goes on without a score.
    new_game: with resolve, also zero a board that still shows the last game's win.
    """
    version = firmware.get('scoreboard_version')
    if reset and version != 2:
        raise RuntimeError('Install scoreboard firmware version 2 to start a new game')
    if version not in (1, 2):
        return

    def read():
        update = client.score_feed.receive(movement.read_scoreboard(client), snapshot=True)
        if update is None:
            raise ValueError('Invalid scoreboard snapshot')
        return update

    try:
        update = read()
        if version == 2:
            journal = journal if journal is not None else ScoreJournal()
            deadline = time.monotonic() + 9
            while update['state'] in ('boot', 'power_pulse', 'reset_pulse'):
                if time.monotonic() >= deadline:
                    raise TimeoutError('Scoreboard did not settle')
                time.sleep(.05)
                update = read()
            if update['state'] == 'awaiting_restore' and not reset:
                # The Pico rebooted while the scoreboard stayed on: adopt the last saved score.
                saved = journal.latest_totals()
                if saved is not None:
                    movement.restore_scoreboard(client, *saved)
                    update = read()
            waiting = update['state'] in ('awaiting_restore', 'awaiting_reset')
            if reset or (resolve and (waiting or (new_game and update['state'] == 'won'))):
                if update['state'] not in ('awaiting_restore', 'awaiting_reset', 'playing', 'won'):
                    raise RuntimeError('Turn on the commissioned scoreboard before starting a new game')
                if not reset:
                    emit('scoreboard_auto_reset', state=update['state'])
                if not journal.append(dict(kind='reset_requested')):
                    raise RuntimeError('Could not record the scoreboard reset request')
                movement.reset_scoreboard(client)
                deadline = time.monotonic() + 4
                update = read()
                while update['state'] == 'reset_pulse' and time.monotonic() < deadline:
                    time.sleep(.05)
                    update = read()
                if (update['state'], update['robot'], update['opponent']) != ('playing', 0, 0):
                    raise RuntimeError('Physical scoreboard did not confirm a reset')
    except (OSError, RuntimeError, ValueError) as error:
        emit('scoreboard_read_failed', reason=str(error))
        if reset:
            raise
    else:
        emit(**update)
        return update


def report_reconnect_uptime(client, previous_uptime_ms, previous_received_at, emit):
    fields = dict(before_t_ms=previous_uptime_ms, after_t_ms=None,
                  host_elapsed_ms=None, result='inconclusive')
    try:
        state = movement.query(client, 'STATE', 'state', timeout=min(client.query_timeout, .5))
    except (OSError, RuntimeError, ValueError) as error:
        emit('pico_reconnect_uptime', **fields, reason=str(error))
        return

    uptime_ms = state.get('t_ms')
    fields.update(after_t_ms=uptime_ms, homed=state.get('homed'))
    if previous_received_at is not None:
        elapsed_ms = round((time.monotonic() - previous_received_at) * 1000)
        fields['host_elapsed_ms'] = elapsed_ms
        counter_range = 1 << 32
        if all(type(value) is int and 0 <= value < counter_range
               for value in (previous_uptime_ms, uptime_ms)):
            advance_ms = (uptime_ms - previous_uptime_ms) % counter_range
            fields['pico_elapsed_ms'] = advance_ms
            # Allow for USB buffering and host scheduling around the two samples.
            tolerance_ms = 1000
            continuous = abs(advance_ms - elapsed_ms) <= tolerance_ms
            reset_possible = uptime_ms <= elapsed_ms + tolerance_ms
            if continuous and not reset_possible:
                fields['result'] = 'uptime_continued'
            elif reset_possible and not continuous:
                fields['result'] = 'likely_reset'
    emit('pico_reconnect_uptime', **fields)


def rehome_after_reset(client, workspace, settings, deadline, emit):
    state = movement.query(client, 'STATE', 'state')
    if (state.get('homed') is not False or state.get('position_source') != 'unknown'
            or state.get('moving') is not False or state.get('homing') is not False
            or state.get('limit_recovery_phase') != 'idle' or state.get('faults')
            or state.get('recovery_failed') or 'move_id' in state or client.limit_recovery_seen):
        return
    homing.switches(client)
    if time.monotonic() >= deadline:
        raise RuntimeError('Session expired before automatic re-home')
    emit('automatic_rehome', reason='Reconnected Pico lost its home reference')
    try:
        state = homing.home(client, workspace, settings,
                            lambda reply: emit('home_status', reply=reply))
    except Exception:
        try:
            client.stop()
        except Exception as stop_error:
            emit('stop_failed', reason=str(stop_error))
        raise
    emit('automatic_rehome_complete', state=state)


def manual_rehome(client, workspace, motors, home_cfg, emit):
    emit('manual_rehome_started')
    client.ser.timeout = .1
    movement.disable_stream(client)
    client.stop()
    movement.wait_stopped(client, motors['recovery_timeout_s'])
    homing.home(client, workspace, home_cfg, lambda reply: emit('home_status', reply=reply))
    client.limit_recovery_seen = False


def paused(emit, error, args=None):
    emit('motion_paused', reason=str(error), can_rehome=args is not None,
         action='Inspect the reported fault before continuing')
    while not getattr(args, 'rehome_requested', False):
        time.sleep(.25)


def finish_if_won(args, client, motors, update):
    if not args.scoreboard_game or not winning_side(update):
        return False
    movement.stop_game_motion(client)
    movement.wait_stopped(client, motors['park_timeout_s'])
    return True


def run(args, policy, vision_cfg, motors, home_cfg, limits, emit, score_journal=None):
    camera = new_camera(vision_cfg)
    client = controller = None
    aborted = False
    motion_authorized = False
    execution = dict(policy.meta)
    model_sha = hashlib.sha256(args.model.read_bytes()).hexdigest() if args.model else None
    score = None
    recorder = None
    deadline = math.inf
    decision_ids = count(1) if args.trace_trajectories else None
    generations = count(1)
    video_segments = count(1)
    segment = None
    reconnect = None
    camera_warning = False

    def warn_camera(active):
        nonlocal camera_warning
        if active != camera_warning:
            camera_warning = active
            emit('camera_warning', active=active)

    def start_reconnect(old_camera):
        warn_camera(True)
        return CameraReconnect(old_camera, lambda: new_camera(vision_cfg),
                               lambda opened: calibration(opened, vision_cfg, args, lambda *a, **kw: None))

    def start_video_segment():
        number = next(video_segments)
        emit('trajectory_video_segment', video_segment=number,
             pixel_to_table_mm=np.asarray(profile['matrix']).tolist())

        def record_frame(frame, received, packet):
            if received < deadline:
                recorder.offer(number, frame, received, packet)

        camera.set_packet_sink(record_frame)
        return number

    def emit_controller_event(event, **fields):
        if event == 'trajectory_limit_trip' and segment is not None:
            fields['video_segment'] = segment
        emit(event, **fields)

    try:
        if decision_ids is not None:
            emit('trajectory_trace_started', version=1)
        if args.record_video is not None:
            mode = vision_cfg['camera']
            recorder = VideoRecorder(args.record_video, mode['width'], mode['height'], mode['fps'],
                                     camera_format=mode['format'], seconds=args.seconds, max_fps=TRAJECTORY_VIDEO_FPS)
            emit('trajectory_video_started', capture_id=recorder.capture_id)
        if args.benchmark or args.score_source:
            score = ScoreTrials(open_source(args.score_source) if args.score_source else None, emit)
        if args.execute:
            client = movement.connect_when_available(motors, emit)
            usb_serial = movement.usb_serial_number(client)
            emit('serial_startup', port=getattr(client.ser, 'port', None) or motors['port'],
                 baudrate=motors['baudrate'])
            movement.disable_stream(client)
            firmware, workspace = movement.configuration(client, motors)
            update = sync_scoreboard(client, firmware, emit, score_journal, reset=args.reset_scoreboard,
                                     resolve=args.scoreboard_game, new_game=True)
            if finish_if_won(args, client, motors, update):
                return
        camera.open()
        if sys.platform == 'darwin':
            check_camera(camera, args)
        if client:
            homing.verify_config(firmware, home_cfg)
            if decision_ids is not None:
                require_trajectory_trace(firmware)
            execution = runtime_limits(policy.meta, workspace, args.clamp_to_workspace)
            execution = apply_motion_y_floor(execution, workspace, firmware, args.min_motion_y_mm)
            emit('firmware_config', config=firmware, switches=homing.switches(client))
            emit('homing')
            motion_authorized = True
            emit('homed', state=homing.home(
                client, workspace, home_cfg, lambda reply: emit('home_status', reply=reply)
            ))
        profile = calibration(camera, vision_cfg, args, emit)
        if client:
            if args.scoreboard_game:
                update = sync_scoreboard(client, firmware, emit, score_journal, resolve=True)
                if finish_if_won(args, client, motors, update):
                    return
            movement.set_motion_limits(client, limits, workspace, motors)
            initial = arm_motion(client, policy, execution, workspace, motors)
            emit('parked', state=initial)
            controller = Controller(client, execution, initial, motors['watchdog_ms']/1000,
                                    workspace=workspace, stream_hz=motors['stream_hz'],
                                    connection_generation=next(generations), stop_on_win=args.scoreboard_game,
                                    score_reset=getattr(args, 'score_reset_requested', None))
            controller.start()
        emit('ready', controller=args.controller, model=str(args.model.resolve()) if args.model else None,
             sha256=model_sha, policy=diagnostic_metadata(policy.meta),
             vision_settings=vision_cfg, downsample=args.downsample,
             execute=args.execute, trigger_mode=args.trigger_mode, trigger_y_mm=args.trigger_y_mm,
             execution_limits=diagnostic_metadata(execution), clamp_to_workspace=args.clamp_to_workspace,
             goal_directed_speed_m_s=args.goal_directed_speed_m_s,
             camera_intercept_timing=args.camera_intercept_timing,
             visible_return_y_mm=args.visible_return_y_mm,
             **({'deterministic_table': policy.table._asdict()} if isinstance(policy, Deterministic) else {}))
        if client and hasattr(args, 'rehome_requested'):
            emit('manual_rehome_available')
        if (client and getattr(args, 'score_reset_requested', None) is not None
                and firmware.get('scoreboard_version') == 2):
            emit('score_reset_available')
        if args.seconds:
            deadline = time.monotonic() + args.seconds
        if recorder is not None:
            segment = start_video_segment()
        while time.monotonic() < deadline:
            try:
                check_rehome_request(args)
                run_trials(args, policy, execution, camera, profile, vision_cfg, controller, emit_controller_event,
                           deadline, motors['park_timeout_s'], score=score,
                           watchdog_s=motors['watchdog_ms']/1000, decision_ids=decision_ids,
                           video_segment=segment)
                break
            except (CameraFault, MotionFault) as error:
                camera_fault = isinstance(error, CameraFault) or reconnect is not None
                if segment is not None:
                    emit('trajectory_video_recovery', phase='camera' if camera_fault else 'motion',
                         monotonic_s=time.monotonic(), video_segment=segment)
                    if camera_fault and camera is not None:
                        camera.set_packet_sink(None)
                if score:
                    score.finish(valid=False)
                emit('trial_aborted', reason=str(error))
                try:
                    if camera_fault and args.scoreboard_game and reconnect is None:
                        reconnect, camera = start_reconnect(camera), None
                    backed_off_state = None
                    requested_home = False
                    previous_uptime_ms = previous_received_at = None
                    if controller:
                        controller.close()
                        previous_uptime_ms = controller.state.get('t_ms')
                        previous_received_at = controller.state_at
                        for event in controller.drain_events():
                            emit_controller_event(**event)
                        if controller.game_over:
                            break  # The worker's STOP result is handled during cleanup.
                        controller = None
                    if client:
                        try:
                            if getattr(args, 'rehome_requested', False):
                                args.rehome_requested = False
                                requested_home = True
                                manual_rehome(client, workspace, motors, home_cfg, emit)
                            else:
                                backed_off_state = prepare_recovery(client, workspace, motors)
                        except OSError as serial_error:
                            if not movement.usb_unavailable(serial_error):
                                raise
                            limit_recovery_seen = client.limit_recovery_seen
                            disconnected, client = client, None
                            disconnected.close()
                            emit('pico_usb_lost', reason=str(serial_error))
                            if not usb_serial and '/by-id/' not in motors['port']:
                                raise RuntimeError('Pico USB identity unavailable. Restart with its /dev/serial/by-id path.')
                            client = movement.connect_when_available(motors, emit, usb_serial)
                            client.limit_recovery_seen = limit_recovery_seen
                            report_reconnect_uptime(client, previous_uptime_ms, previous_received_at, emit)
                            movement.disable_stream(client)
                            config, current_workspace = movement.configuration(client, motors)
                            firmware = config
                            homing.verify_config(config, home_cfg)
                            if decision_ids is not None:
                                require_trajectory_trace(config)
                            if current_workspace != workspace:
                                raise RuntimeError('Pico workspace changed after reconnect')
                            if args.min_motion_y_mm is not None and config.get('move_y_floor') is not True:
                                raise RuntimeError('Pico firmware no longer supports min_motion_y_mm')
                            update = sync_scoreboard(client, config, emit, score_journal,
                                                     resolve=args.scoreboard_game)
                            if finish_if_won(args, client, motors, update):
                                return
                            rehome_after_reset(client, workspace, home_cfg, deadline, emit)
                            prepare_recovery(client, workspace, motors)
                            movement.set_motion_limits(client, limits, workspace, motors)
                            emit('pico_usb_restored')
                    if not camera_fault:
                        try:
                            check_camera(camera, args)
                        except CameraFault:
                            camera_fault = True
                            if segment is not None:
                                camera.set_packet_sink(None)
                    if camera_fault and args.scoreboard_game:
                        if reconnect is None:
                            reconnect, camera = start_reconnect(camera), None
                        update = sync_scoreboard(client, firmware, emit, score_journal)
                        if finish_if_won(args, client, motors, update):
                            return
                        initial = movement.idle_state(client, workspace)
                        controller = Controller(client, execution, initial, motors['watchdog_ms']/1000,
                                                workspace=workspace, stream_hz=motors['stream_hz'],
                                                connection_generation=next(generations), stop_on_win=True)
                        controller.start()
                        if requested_home:
                            emit('manual_rehome_complete')
                        result = recover_game_camera(reconnect, controller, args, execution, deadline,
                                                     motors['park_timeout_s'], emit_controller_event, warn_camera)
                        if result is None:
                            break
                        camera, profile = result
                        reconnect = None
                        warn_camera(False)
                        emit('calibrated', profile=profile)
                        if recorder is not None:
                            segment = start_video_segment()
                            emit('trajectory_video_recovery', phase='camera', video_segment=segment,
                                 monotonic_s=time.monotonic())
                            emit('trajectory_video_recovery', phase='resumed', video_segment=segment,
                                 monotonic_s=time.monotonic())
                        emit('ready_for_next_trial', recovered_from=str(error))
                        continue
                    if camera_fault:
                        camera.close()
                        if camera.cap is not None and time.monotonic() < deadline:
                            wait_s = min(CAMERA_CLOSE_RETRY_S, max(0., deadline - time.monotonic()))
                            emit('camera_recovery_waiting', reason='Waiting for the camera read to return',
                                 timeout_s=wait_s)
                            camera.close(timeout=wait_s)
                        if time.monotonic() >= deadline:
                            break
                        if camera.cap is not None:
                            raise RuntimeError('Camera native read is still blocked')
                        camera = new_camera(vision_cfg)
                        camera.open()
                        profile = calibration(camera, vision_cfg, args, emit)
                        if recorder is not None:
                            camera_ready_at = time.monotonic()
                            segment = start_video_segment()
                            emit('trajectory_video_recovery', phase='camera',
                                 monotonic_s=camera_ready_at, video_segment=segment)
                    if time.monotonic() >= deadline:
                        break
                    if client:
                        update = sync_scoreboard(client, firmware, emit, score_journal,
                                                 resolve=args.scoreboard_game)
                        if finish_if_won(args, client, motors, update):
                            return
                        try:
                            if not requested_home and getattr(args, 'rehome_requested', False):
                                args.rehome_requested = False
                                requested_home = True
                                backed_off_state = None
                                manual_rehome(client, workspace, motors, home_cfg, emit)
                                update = sync_scoreboard(client, firmware, emit, score_journal,
                                                         resolve=args.scoreboard_game)
                                if finish_if_won(args, client, motors, update):
                                    return
                            floor = execution.get('min_motion_y_mm')
                            if (args.continuous_play and policy.is_2d and backed_off_state
                                    and (floor is None or backed_off_state['y_mm'] >= floor)):
                                initial = backed_off_state
                                emit('resuming_after_limit_backoff', state=initial)
                            else:
                                initial = arm_motion(client, policy, execution, workspace, motors)
                                emit('parked', state=initial)
                        except Exception:
                            client.stop()
                            raise
                        controller = Controller(client, execution, initial, motors['watchdog_ms']/1000,
                                                workspace=workspace, stream_hz=motors['stream_hz'],
                                                connection_generation=next(generations),
                                                stop_on_win=args.scoreboard_game,
                                                score_reset=getattr(args, 'score_reset_requested', None))
                        controller.start()
                    if requested_home:
                        emit('manual_rehome_complete')
                    if segment is not None:
                        emit('trajectory_video_recovery', phase='resumed',
                             monotonic_s=time.monotonic(), video_segment=segment)
                    emit('ready_for_next_trial', recovered_from=str(error))
                except RehomeRequested:
                    continue
                except Exception as recovery_error:
                    if reconnect is not None and controller is not None:
                        controller.close()
                        if controller.game_over:
                            break
                        for event in controller.drain_events():
                            emit_controller_event(**event)
                        controller = None
                    paused(emit, recovery_error,
                           args if client and hasattr(args, 'rehome_requested') else None)
    except KeyboardInterrupt:
        aborted = True
        raise
    finally:
        try:
            if segment is not None and camera is not None:
                camera.set_packet_sink(None)
            if controller:
                controller.close(force=aborted)
                for event in controller.drain_events():
                    emit_controller_event(**event)
                if controller.game_over:
                    if controller.error:
                        raise MotionFault(controller.error)
                    movement.wait_stopped(client, motors['park_timeout_s'])
            elif client and motion_authorized:
                try:
                    client.stop(force=aborted)
                except Exception as error:
                    emit('stop_failed', reason=str(error))
        finally:
            try:
                if client:
                    client.close()
                if reconnect is not None:
                    reconnect.close()
                if camera is not None:
                    camera.close()
                if args.preview:
                    cv2.destroyAllWindows()
                if score:
                    score.close()
            finally:
                if recorder is not None:
                    status = recorder.close()
                    emit('trajectory_video_finished', **status)
                    if status['error'] or status['dropped_frames']:
                        detail = status['error'] or 'recording queue was full'
                        print(f"Video recording reported {status['dropped_frames']} dropped frames ({detail})",
                              file=sys.stderr, flush=True)


def main():
    args = parse_args()
    diagnostics = None
    previous_rehome_handler = previous_score_reset_handler = None
    try:
        policy, camera, motors, home = configure(args)
        limits = movement.motion_limits(policy.meta) if args.execute else None
        if args.validate:
            print(json.dumps(dict(event='validated', execute=args.execute, controller=args.controller,
                                  trigger_mode=args.trigger_mode, camera_format=camera['camera']['format'],
                                  model=str(args.model.resolve()) if args.model else None,
                                  interface=policy.meta['interface'])), flush=True)
            return 0
        diagnostics = Diagnostics(args.log, args.print_decisions, args.paddle_only)
        if args.scoreboard_game and hasattr(signal, 'SIGUSR1'):
            args.rehome_requested = False

            def request_rehome(_signum, _frame):
                args.rehome_requested = True

            previous_rehome_handler = signal.signal(signal.SIGUSR1, request_rehome)
        if args.scoreboard_game and hasattr(signal, 'SIGUSR2'):
            # The touchscreen's Reset score button. The serial worker sends SCORE_RESET.
            args.score_reset_requested = threading.Event()
            previous_score_reset_handler = signal.signal(
                signal.SIGUSR2, lambda _signum, _frame: args.score_reset_requested.set())
        run(args, policy, camera, motors, home, limits, diagnostics.emit, diagnostics.score_journal)
        diagnostics.emit('session_complete', move_rejections=dict(diagnostics.rejections))
        return 0
    except KeyboardInterrupt:
        if diagnostics:
            diagnostics.emit('interrupted', move_rejections=dict(diagnostics.rejections))
        return 130
    except Exception as error:
        if diagnostics:
            diagnostics.emit('session_failed', reason=str(error))
        else:
            print(f'Interception failed: {error}', file=sys.stderr)
        return 1
    finally:
        if previous_rehome_handler is not None:
            signal.signal(signal.SIGUSR1, previous_rehome_handler)
        if previous_score_reset_handler is not None:
            signal.signal(signal.SIGUSR2, previous_score_reset_handler)
        if diagnostics:
            diagnostics.close()


if __name__ == '__main__':
    raise SystemExit(main())
