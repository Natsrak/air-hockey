"""Single-owner serial loop for repeated targets; no simulation dependencies."""
import json
import math
import threading
import time
from movement import send, stop_game_motion
from score_feed import winning_side


# A SCORE_RESET with no reply by then is reported as failed. The game keeps going.
SCORE_RESET_REPLY_S = 1.


class Reference:
    """Host approximation of the accepted cubic, anchored to send time.

    ACCEPTED duration includes firmware handoff delay. This is intentionally an
    approximation; firmware does not transmit the exact polynomial/start time.
    """
    def __init__(self, x):
        """Start at rest at x."""
        self.target, self.started, self.duration = float(x), 0., 0.
        self.c = (float(x), 0., 0., 0.)
        self.arrival_velocity = self.brake_seconds = 0.

    def state(self, now):
        """Return (position, velocity, target, time remaining) at time now."""
        t = max(0., now-self.started)
        remaining = max(0., self.duration-t)
        # After arrival: linear braking from the arrival velocity, then hold
        if remaining == 0:
            b = min(max(0., t-self.duration), self.brake_seconds)
            if self.brake_seconds > 0:  # arrived moving: braking phase
                return (self.target+self.arrival_velocity*(b-b*b/(2*self.brake_seconds)),
                        self.arrival_velocity*(1-b/self.brake_seconds), self.target, 0.)
            return self.target, 0., self.target, 0.
        a, b, c, d = self.c
        return a+t*(b+t*(c+t*d)), b+t*(2*c+3*t*d), self.target, remaining

    def accept(self, target, sent_at, duration, velocity=0., brake_seconds=0.):
        """Replace the cubic with one from the current state to target, as the Pico does."""
        if not all(math.isfinite(value) for value in (target, sent_at, duration)) or duration <= 0:  # bad reply
            raise ValueError('Invalid accepted move duration')
        x, v = self.state(sent_at)[:2]
        delta = target-x
        self.c = (x, v, (3*delta-(2*v+velocity)*duration)/duration**2,
                  (-2*delta+(v+velocity)*duration)/duration**3)
        self.target, self.started, self.duration = target, sent_at, duration
        self.arrival_velocity, self.brake_seconds = velocity, brake_seconds


class MotionFault(RuntimeError):
    """The serial worker stopped on an error."""
    pass


def validate_state(state, meta, workspace=None):
    """Check a STATE is homed, fault-free and in bounds; return (x m, y m, vx, vy)."""
    # Not homed, homing, faulted, tripped or recovering is unsafe
    if (state.get('homed') is not True or state.get('position_source') != 'switch_homing'
            or state.get('homing', False) or state.get('faults', 0) or state.get('limits', 0)
            or state.get('recovery_failed', False)
            or state.get('limit_recovery_phase') in ('settling', 'homing')):
        raise RuntimeError('Unsafe controller state: '+str(state))
    values = [state[k] for k in ('x_mm', 'y_mm', 'vx_mm_ms', 'vy_mm_ms')]
    if not all(type(v) in (int, float) and math.isfinite(v) for v in values):  # non-numeric telemetry
        raise RuntimeError('Invalid controller position/velocity')
    x, y = values[0]/1000, values[1]/1000
    if workspace is not None:  # firmware workspace known
        # Use the Pico's fault state for travel limits. Its planner has its own boundary tolerance.
        return (x, y, values[2], values[3])
    # Otherwise stay in the model's X range and its Y range (2D) or defense line (1D)
    if not meta['x_min']-.0001 <= x <= meta['x_max']+.0001 or (not meta['y_min']-.0001 <= y <= meta['y_max']+.0001 if (meta.get('interface') == 'interception_2d_v3' or meta.get('action_size') in (2, 4, 5)) else abs(y-meta['defense_y']) > .002):
        raise RuntimeError('Gantry outside trained defensive segment')
    return (x, y, values[2], values[3])  # mm/ms is numerically m/s


class Controller:
    """All runtime serial reads/writes belong to this worker after startup.

    At most one outstanding MOVE. Watchdog runs even if the camera/main thread
    blocks. USB/OS failures can still prevent STOP; this is not a hardware watchdog.
    """
    def __init__(self, client, meta, initial_state, timeout=.12, clock=time.monotonic,
                 workspace=None, stream_hz=20, connection_generation=0, stop_on_win=False,
                 score_reset=None):
        """Validate the starting state and set up references, locks and modes."""
        self.client, self.meta, self.clock, self.timeout = client, meta, clock, timeout
        self.workspace = dict(workspace) if workspace is not None else None
        validate_state(initial_state, meta, self.workspace)
        self.reference = Reference(initial_state['x_mm']/1000)
        self.is_2d = (meta.get('interface') == 'interception_2d_v3' or meta.get('action_size') in (2, 4, 5))
        self.y_reference = Reference(initial_state['y_mm']/1000)
        self.state = initial_state
        self.state_at = self.heartbeat_at = clock()
        self.accepted_at = self.state_at
        self.arrival_velocity = (0., 0.)
        self.lock = threading.RLock()
        self.pending = self.queued = self.error = None
        self.closed = threading.Event()
        self.thread = None
        self.force_stop = False
        self.events = []
        self.timed_mode = meta.get("action_size") == 5
        self.velocity_mode = meta.get("action_size") in (4, 5)
        self.last_request = None
        self.receive_buffer = b''
        self.stream_hz = stream_hz
        self.connection_generation = connection_generation
        self.stop_on_win = stop_on_win
        self.game_over = False
        self.traced_active = None
        # A threading.Event the touchscreen's score reset request sets. The worker sends
        # SCORE_RESET itself, since it owns the serial port during play.
        self.score_reset = score_reset
        self.score_reset_sent = None  # (id, send time) of the SCORE_RESET awaiting a reply

    def _send(self, packet):
        """Write one JSON command to the Pico."""
        send(self.client.ser, packet)

    def start(self):
        """Start the serial worker thread with a 5 ms read timeout."""
        self.client.ser.timeout = .005
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def heartbeat(self):
        """Feed the policy/camera watchdog; raise if the worker faulted."""
        with self.lock:
            self.check()
            self.heartbeat_at = self.clock()

    def check(self):
        """Raise MotionFault if the worker has stopped on an error."""
        if self.error:  # worker thread faulted
            raise MotionFault(self.error)

    def snapshot(self, now):
        """Return the latest measured state and the host reference at now."""
        with self.lock:
            self.check()
            if now-self.state_at > self.timeout:  # telemetry too old to trust
                raise MotionFault('Stale controller telemetry')
            return validate_state(self.state, self.meta, self.workspace), self.reference.state(now)

    def benchmark_state(self, after):
        """Return (time, state) if telemetry arrived after the given time, else None."""
        with self.lock:
            if self.state_at <= after:  # nothing new yet
                return None
            return self.state_at, validate_state(self.state, self.meta, self.workspace)

    def in_scripted_workspace(self, point):
        """Return True if a point is inside the firmware workspace above the Y floor."""
        if not self.is_2d or self.workspace is None:  # scripted moves need 2D and a workspace
            return False
        x, y = point
        floor = self.meta.get('min_motion_y_mm', self.workspace['ymin'])
        return (self.workspace['xmin'] <= x * 1000 <= self.workspace['xmax']
                and max(floor, self.workspace['ymin']) <= y * 1000 <= self.workspace['ymax'])

    def target(self, x, goal=None, arrival_speed=0., arrival_deadline=None, arrival_duration=None,
               decision_id=None, scripted=False):
        """Validate a policy or scripted target and queue it; return False if skipped."""
        duration = 0. if arrival_duration is None else arrival_duration
        # A fixed duration must be 20 ms-5 s and exclusive of a deadline
        if arrival_duration is not None and (arrival_deadline is not None
                                             or not .02 <= duration <= 5.):
            raise ValueError('Invalid fixed MOVE duration')
        # Scripted moves: timed, at rest, inside the firmware workspace
        if scripted and (not self.in_scripted_workspace(x) or goal is not None or arrival_duration is None):
            raise ValueError('Expected a timed, stationary-arrival target inside the scripted workspace')
        # Timed policies append an arrival time to the action
        if self.timed_mode and len(x) != 2:
            if len(x) != 5 or arrival_duration is not None:  # wrong action shape
                raise ValueError("Expected five timed target values")
            duration = x[4]
            lo, hi = self.meta["arrival_time_range_s"]
            if not math.isfinite(duration) or not lo <= duration <= hi:  # outside trained range
                raise ValueError("Invalid arrival duration")
            x = x[:4]
        velocity = (0., 0.)
        # Velocity policies give an arrival velocity within the motor speed diamond
        if self.velocity_mode:
            if len(x) == 2:  # position only: arrive at rest
                x = tuple(x) + (0., 0.)
            x, y, vx, vy = x
            velocity = (vx, vy)
            if not all(math.isfinite(v) for v in velocity) or max(abs(vx+vy), abs(vx-vy)) > self.meta['max_speed']+1e-9:  # per-motor cap
                raise ValueError('Invalid arrival velocity')
            x = (x, y)
        y = self.meta['defense_y']
        # 2D targets carry Y; 1D policies stay on the defense line
        if self.is_2d:
            x, y = x
            if not scripted and (not math.isfinite(y) or not self.meta['y_min'] <= y <= self.meta['y_max']):  # outside training
                raise ValueError('Target outside trained workspace')
        # Aim the arrival velocity at a goal point, capped by speed limits
        if goal is not None:
            dx, dy = goal[0]-x, goal[1]-y
            peak = max(abs(dx+dy), abs(dx-dy))
            if peak:  # goal differs from target
                scale = min(arrival_speed/math.hypot(dx, dy), self.meta['max_speed']/peak)
                velocity = (dx*scale, dy*scale)
            else:
                velocity = (0., 0.)
        request = (x, y, velocity, duration, arrival_deadline)
        with self.lock:
            self.check()
            if self.game_over:  # no moves after a win
                return False
            if not scripted and (not math.isfinite(x) or not self.meta['x_min'] <= x <= self.meta['x_max']):  # X outside training
                raise ValueError('Target outside trained workspace')
            if self.pending is not None or self.queued is not None:  # one MOVE at a time
                self._trace(decision_id, 'trajectory_skip', reason='worker_busy')
                return False
            # Do not repeatedly restart an unchanged target (wire resolution 0.01 mm).
            if (arrival_deadline is None and not self.velocity_mode and goal is None
                    and abs(x-self.reference.target) < .00001
                    and abs(y-self.y_reference.target) < .00001 and not any(self.arrival_velocity)):
                self._trace(decision_id, 'trajectory_skip', reason='unchanged_target')
                return False
            # Same untimed request as the last accepted one, including velocity
            if (arrival_deadline is None and duration == 0 and self.last_request is not None
                    and max(abs(a-b) for a, b in zip(
                        request[:2] + velocity, self.last_request[:2] + self.last_request[2]
                    )) < 1e-10 and self.last_request[3] == 0):
                self._trace(decision_id, 'trajectory_skip', reason='unchanged_target')
                return False
            self.queued = (*request, decision_id)
            return True

    def discard_unsent_target(self):
        """Drop a queued MOVE that has not been sent yet."""
        with self.lock:
            if self.queued is not None:  # only unsent targets can be dropped
                self._trace(self.queued[5], 'trajectory_skip', reason='puck_tracking_lost')
                self.queued = None

    def settled_at(self, x, now):
        """Require telemetry newer than the last acceptance, never a queued MOVE."""
        y = self.meta['defense_y']
        if self.is_2d:  # 2D targets carry Y
            x, y = x
        with self.lock:
            mallet, _ = self.snapshot(now)
            return (self.pending is None and self.queued is None
                    and abs(self.reference.target-x) < .00001
                    and self.state_at > self.accepted_at
                    and self.state.get('moving') is False
                    and abs(mallet[0]-x) <= .0005
                    and abs(mallet[1]-y) <= .0005
                    and abs(self.y_reference.target-y) < .00001
                    and abs(mallet[2]) <= .00001 and abs(mallet[3]) <= .00001)

    def idle_position(self, now):
        """Return the gantry position only after the worker and Pico have settled."""
        with self.lock:
            (x, y, vx, vy), _ = self.snapshot(now)
            # Busy, moving, stale since the last ACCEPTED, or not at rest
            if (self.pending is not None or self.queued is not None
                    or self.state.get('moving') is not False or 'move_id' in self.state
                    or self.state_at <= self.accepted_at or abs(vx) > 1e-5 or abs(vy) > 1e-5):
                return None
            return x, y

    def search_forward(self, distance_m, duration):
        """Queue one slow, rest-to-rest move toward +Y from fresh idle telemetry."""
        with self.lock:
            if self.game_over:  # no moves after a win
                return None
            position = self.idle_position(self.clock())
            if position is None:  # not settled yet
                return None
            x, y = position
            lo, hi = self.meta['y_min'], self.meta['y_max']
            if self.workspace:  # also respect the firmware Y bounds
                lo = max(lo, self.workspace['ymin']/1000)
                hi = min(hi, self.workspace['ymax']/1000)
            if not self.meta['x_min'] <= x <= self.meta['x_max'] or not lo <= y <= hi:  # start out of range
                return None
            target_y = min(y+distance_m, hi)
            if target_y-y < .001:  # already at the Y limit
                return None
            self.queued = (x, target_y, (0., 0.), duration, None, None)
            return [x, target_y]

    def drain_events(self):
        """Return and clear the queued log events."""
        with self.lock:
            events, self.events = self.events, []
            return events

    def _trace(self, decision_id, event, **fields):
        """Log a trajectory trace event for a traced decision."""
        if decision_id is not None:  # only traced decisions are logged
            self.events.append(dict(event=event, decision_id=decision_id,
                                    connection_generation=self.connection_generation, **fields))

    def _trace_reply(self, message):
        """Log replies to traced MOVEs: ACCEPTED/ERROR, then DONE/PREEMPTED."""
        ident, status = message.get('id'), message.get('status')
        # First reply to the pending MOVE, or the final reply to the active one
        if self.pending is not None and ident == self.pending['id'] and status in ('ACCEPTED', 'ERROR'):
            decision_id = self.pending.get('decision_id')
            self._trace(decision_id, 'trajectory_reply', move_id=ident, reply=message)
            if status == 'ACCEPTED' and decision_id is not None:  # follow it until it ends
                self.traced_active = (ident, decision_id)
        elif (self.traced_active is not None and ident == self.traced_active[0]
              and status in ('DONE', 'PREEMPTED')):
            self._trace(self.traced_active[1], 'trajectory_reply', move_id=ident, reply=message)
            self.traced_active = None

    def _receive(self, message, now):
        """Handle one Pico message: replies, trips, telemetry and scoreboard."""
        self.client.observe_response(message)
        if not isinstance(message, dict):  # protocol violation
            raise RuntimeError('Expected a serial JSON object')
        self._trace_reply(message)
        if self.score_reset_sent is not None and message.get('id') == self.score_reset_sent[0]:
            # A rejected score reset leaves the game running: report it instead of faulting.
            self.score_reset_sent = None
            if message.get('status') == 'ACCEPTED':  # reset pressed
                self.events.append(dict(event='score_reset_accepted', monotonic_s=now))
            else:
                self.events.append(dict(event='score_reset_failed', monotonic_s=now,
                                        reason=str(message.get('reason') or message)))
            return
        limit_state = message.get('type') == 'state' and message.get('limits')
        # Log any limit-switch trip with the last known mallet position
        if (message.get('reason') == 'limit_switch' or limit_state
                or message.get('event') in ('limit_recovery_settling', 'limit_recovery_started')):
            move_id = message.get('move_id' if limit_state else 'id')
            self.events.append(dict(
                event='trajectory_limit_trip', monotonic_s=now,
                connection_generation=self.connection_generation,
                switch=message.get('switch'), switch_mask=message.get('limits' if limit_state else 'switch_mask'),
                move_id=move_id if type(move_id) is int and move_id >= 0 else None,
                mallet_x_mm=self.state['x_mm'], mallet_y_mm=self.state['y_mm'],
                mallet_age_ms=max(0., now-self.state_at)*1000,
            ))
        # Any recovery ends the trial: the firmware owns motion
        if (self.client.safety_recovery_active
                or message.get('event') in ('limit_recovery_complete', 'limit_recovery_failed')):
            self.client.limit_recovery_seen = True
            raise RuntimeError('Firmware owns limit recovery; trial stopped')
        # A planning rejection of our MOVE is logged, not fatal
        if (message.get('status') == 'ERROR' and message.get('reason') in
                ('no_solution', 'out_of_bounds', 'too_fast', 'too_hard', 'bad_time', 'too_late')
                and self.pending is not None and message.get('id') == self.pending['id']):
            # cmdMove returns before commit on planning failure: prior motion survives.
            p = self.pending
            self.events.append(dict(event='move_rejected', id=p['id'], reason=message['reason'],
                                    target_x_m=p['x'], target_y_m=p.get('y', self.meta['defense_y']),
                                    requested_duration_s=p.get('duration', 0.),
                                    previous_trajectory_preserved=True))
            self.pending = None
            return
        if message.get('status') == 'ERROR' or message.get('event') == 'limit_recovery_failed':  # any other error
            raise RuntimeError('Firmware rejected command: '+str(message))
        # Telemetry: validate, store, and pass on scoreboard updates
        if message.get('type') == 'state':
            validate_state(message, self.meta, self.workspace)
            self.state, self.state_at = message, now
            if 'scoreboard' in message:  # scoreboard rides along with STATE
                score = self.client.score_feed.receive(message['scoreboard'])
                if score is not None:  # new, valid scoreboard update
                    self.events.append(dict(score, monotonic_s=now))
                    if score['state'] == 'awaiting_reset' and self.score_reset is not None:
                        # Scoreboard power came back mid-game: its digits no longer match the
                        # Pico's, so start over at 0-0 instead of waiting for a tap.
                        self.events.append(dict(event='scoreboard_auto_reset', state=score['state'],
                                                monotonic_s=now))
                        self.score_reset.set()
                    if self.stop_on_win and winning_side(score):  # game won: stop the worker
                        self.game_over = True
                        self.closed.set()
        # Reply to the pending MOVE: adopt the accepted trajectory as the reference
        if self.pending is not None and message.get('id') == self.pending['id']:
            if message.get('status') == 'ACCEPTED':
                p = self.pending
                if now-p['sent'] > self.timeout:  # too late to trust
                    raise RuntimeError('MOVE acknowledgement arrived after watchdog deadline')
                duration = message['t_ms']/1000.
                if duration > 5.1:  # longer than any requested move
                    raise RuntimeError('Unexpected accepted trajectory duration')
                vx, vy = p.get('velocity', (0., 0.))
                brake = max(abs(vx+vy)/self.meta['max_acceleration'], abs(vx-vy)/self.meta['max_acceleration'], abs(vx)/self.meta.get('max_acceleration_x', self.meta['max_acceleration']), abs(vy)/self.meta.get('max_acceleration_y', self.meta['max_acceleration']))
                self.reference.accept(p['x'], p['sent'], duration, vx, brake)
                self.last_request = (p['x'], p['y'], (vx, vy), p['duration'])
                self.arrival_velocity = (vx, vy)
                self.y_reference.accept(p.get('y', self.meta['defense_y']), p['sent'], duration, vy, brake)
                self.accepted_at = now
                self.events.append(dict(event='accepted', id=p['id'], target_x_m=p['x'],
                                        target_y_m=p.get('y', self.meta['defense_y']),
                                        arrival_speed_m_s=math.hypot(vx, vy),
                                        arrival_angle_rad=math.atan2(vy, vx) if (vx or vy) else None,
                                        duration_s=duration, requested_duration_s=p.get('duration', 0.), ack_latency_s=now-p['sent']))
                self.pending = None
            elif message.get('status') in ('DONE', 'PREEMPTED'):
                raise RuntimeError('MOVE completed/preempted before acceptance')

    def _service(self, now):
        """Run the watchdogs, send a requested SCORE_RESET, and dispatch a queued MOVE."""
        # Watchdogs: policy heartbeat, telemetry and MOVE acknowledgement
        if now-self.heartbeat_at > self.timeout:
            raise RuntimeError('Policy/camera watchdog expired')
        if now-self.state_at > self.timeout:
            raise RuntimeError('Controller telemetry watchdog expired')
        if self.pending is not None and now-self.pending['sent'] > self.timeout:
            raise RuntimeError('MOVE acknowledgement timed out; no retry')
        if self.score_reset_sent is not None and now-self.score_reset_sent[1] > SCORE_RESET_REPLY_S:  # no reply
            self.score_reset_sent = None
            self.events.append(dict(event='score_reset_failed', monotonic_s=now,
                                    reason='No reply to SCORE_RESET'))
        # Touchscreen asked for a reset and none is in flight
        if (self.score_reset is not None and self.score_reset.is_set()
                and self.score_reset_sent is None and not self.game_over):
            self.score_reset.clear()
            ident = self.client.next_id
            self.client.next_id += 1
            self.score_reset_sent = (ident, now)
            self._send(dict(id=ident, cmd='SCORE_RESET'))
            self.events.append(dict(event='score_reset_sent', id=ident, monotonic_s=now))
        # Send the queued MOVE once nothing is awaiting acknowledgement
        if self.queued is not None and self.pending is None:
            x, y, velocity, duration, deadline, decision_id = self.queued
            self.queued = None
            if deadline is not None:  # convert an absolute deadline to a duration
                now = self.clock()
                duration = deadline-now
                if not .02 <= duration <= 5.:  # too soon or too far away
                    self._trace(decision_id, 'trajectory_skip', reason='deadline_outside_dispatch_window')
                    self.events.append(dict(event='camera_timing_skipped',
                                            reason='deadline_outside_dispatch_window',
                                            remaining_ms=duration*1000))
                    return
            ident = self.client.next_id
            self.client.next_id += 1
            self.pending = dict(id=ident, x=x, y=y, sent=now, velocity=velocity, duration=duration,
                                decision_id=decision_id)
            packet = dict(id=ident, cmd='MOVE', x_mm=x*1000,
                            y_mm=y*1000, v_mm_ms=math.hypot(*velocity),
                            angle_rad=math.atan2(velocity[1], velocity[0]) if any(velocity) else 0., t_ms=duration*1000)
            if 'min_motion_y_mm' in self.meta:  # model's Y floor
                packet['min_y_mm'] = self.meta['min_motion_y_mm']
            if not self.velocity_mode and not any(velocity):  # heading unused when arriving at rest
                packet.pop('angle_rad')
            if decision_id is not None:  # ask the Pico for a trajectory trace
                packet['trace_trajectory'] = True
            dispatch_at = self.clock() if decision_id is not None else now
            try:
                self._send(packet)
            except Exception:
                self._trace(decision_id, 'trajectory_dispatch_failed', move_id=ident,
                            packet=packet, monotonic_s=dispatch_at)
                raise
            self._trace(decision_id, 'trajectory_dispatch', move_id=ident,
                        packet=packet, monotonic_s=dispatch_at)

    def _run(self):
        """Worker thread: read and handle telemetry, service watchdogs, STOP on exit."""
        try:
            # No synchronous query consumer remains; streaming cannot steal replies.
            # Leave 115200-baud bandwidth for MOVE acknowledgements as well as
            # verbose safety telemetry. Policy decisions still run at 50 Hz.
            self._send(dict(cmd='STREAM', hz=self.stream_hz))
            while not self.closed.is_set():  # until close() or a win
                line = self.client.ser.readline()
                now = self.clock()
                with self.lock:
                    if line:  # got serial bytes
                        # A short serial timeout can split one JSON line across
                        # reads. Never discard the partial prefix.
                        self.receive_buffer += line
                        if len(self.receive_buffer) > 16384:  # no newline in sight
                            raise RuntimeError('Unbounded serial frame')
                        while b'\n' in self.receive_buffer:  # handle each complete line
                            packet, self.receive_buffer = self.receive_buffer.split(b'\n', 1)
                            try:
                                message = json.loads(packet.decode('utf-8'))
                            except (ValueError, UnicodeDecodeError):
                                raise RuntimeError('Malformed serial telemetry')
                            self._receive(message, now)
                    if not self.closed.is_set():  # a win may have just closed the loop
                        self._service(now)
        except Exception as error:
            with self.lock:
                self.error = str(error)
                self.events.append(dict(
                    event='motion_fault', reason=self.error,
                    telemetry_age_ms=(self.clock()-self.state_at)*1000,
                    pending_id=self.pending['id'] if self.pending else None,
                ))
                self.pending = None
        finally:
            with self.lock:
                if self.queued is not None:  # log a MOVE that was never sent
                    self._trace(self.queued[5], 'trajectory_skip', reason='worker_stopped_before_dispatch')
                    self.queued = None
            try:
                if self.game_over:  # after a win, let an in-bounds move finish
                    stop_game_motion(self.client, force=self.force_stop)
                else:
                    self.client.stop(force=self.force_stop)
            except Exception as error:
                with self.lock:
                    self.error = (self.error or '')+'; STOP failed: '+str(error)
                    self.events.append(dict(event='stop_failed', reason=str(error)))

    def close(self, force=False):
        """Stop the worker (which sends STOP) and wait up to 2 s for it."""
        self.force_stop = force
        self.closed.set()
        if self.thread:  # only if start() ran
            self.thread.join(timeout=2)
            if self.thread.is_alive():  # stuck, likely in a USB write
                raise RuntimeError('Serial worker did not stop; USB write may be blocked')
