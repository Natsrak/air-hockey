# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Single-owner serial loop for repeated targets; no simulation dependencies."""
import json
import math
import threading
import time
from decision_making.hardware.policy import Reference


def validate_state(state, meta, workspace=None):
    """Raise unless Pico telemetry is homed, fault-free and in bounds; return (x, y, vx, vy)."""
    # Refuse to run unless homed on the switches with no faults or recovery
    if (state.get('homed') is not True or state.get('position_source') != 'switch_homing'
            or state.get('homing', False) or state.get('faults', 0) or state.get('limits', 0)
            or state.get('recovery_failed', False)
            or state.get('limit_recovery_phase') in ('settling', 'homing')):
        raise RuntimeError('Unsafe controller state: '+str(state))
    values = [state[k] for k in ('x_mm', 'y_mm', 'vx_mm_ms', 'vy_mm_ms')]
    if not all(type(v) in (int, float) and math.isfinite(v) for v in values):  # numeric, finite
        raise RuntimeError('Invalid controller position/velocity')
    x, y = values[0]/1000, values[1]/1000
    # With a firmware workspace, check against it (mm, 0.1 mm slack)
    if workspace is not None:
        if not (workspace['xmin']-.1 <= values[0] <= workspace['xmax']+.1
                and workspace['ymin']-.1 <= values[1] <= workspace['ymax']+.1):
            raise RuntimeError('Gantry outside firmware workspace')
        return (x, y, values[2], values[3])
    # Otherwise check the trained range: XY box for 2D, defense line for 1D
    if not meta['x_min']-.0001 <= x <= meta['x_max']+.0001 or (not meta['y_min']-.0001 <= y <= meta['y_max']+.0001 if (meta.get('interface') == 'interception_2d_v3' or meta.get('action_size') in (4, 5)) else abs(y-meta['defense_y']) > .002):
        raise RuntimeError('Gantry outside trained defensive segment')
    return (x, y, values[2], values[3])  # mm/ms is numerically m/s


class Controller:
    """All runtime serial reads/writes belong to this worker after startup.

    At most one outstanding MOVE. Watchdog runs even if the camera/main thread
    blocks. USB/OS failures can still prevent STOP; this is not a hardware watchdog.
    """
    def __init__(self, client, meta, initial_state, timeout=.12, clock=time.monotonic,
                 workspace=None):
        """Validate the starting telemetry and seed the host-side trajectory references."""
        self.client, self.meta, self.clock, self.timeout = client, meta, clock, timeout
        self.workspace = dict(workspace) if workspace is not None else None
        validate_state(initial_state, meta, self.workspace)
        self.reference = Reference(initial_state['x_mm']/1000)
        self.is_2d = (meta.get('interface') == 'interception_2d_v3' or meta.get('action_size') in (4, 5))
        self.y_reference = Reference(initial_state['y_mm']/1000)
        self.state = initial_state
        self.state_at = self.heartbeat_at = clock()
        self.accepted_at = self.state_at
        self.arrival_velocity = (0, None)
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

    def _send(self, packet):
        """Write one JSON command line to the Pico."""
        self.client.ser.write((json.dumps(packet, allow_nan=False)+'\n').encode('utf-8'))
        self.client.ser.flush()

    def start(self):
        """Start the background serial worker thread."""
        self.client.ser.timeout = .005
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def heartbeat(self):
        """Feed the policy/camera watchdog."""
        with self.lock:
            self.check()
            self.heartbeat_at = self.clock()

    def check(self):
        """Re-raise any error the serial worker recorded."""
        if self.error:  # worker has failed
            raise RuntimeError(self.error)

    def snapshot(self, now):
        """Return the validated mallet state and the reference trajectory state."""
        with self.lock:
            self.check()
            if now-self.state_at > self.timeout:  # telemetry too old to trust
                raise RuntimeError('Stale controller telemetry')
            return validate_state(self.state, self.meta, self.workspace), self.reference.state(now)

    def target(self, x):
        """Validate a policy target and queue it as the next MOVE; True if queued."""
        duration = 0.
        # Timed policies: split off and check the arrival time
        if self.timed_mode and len(x) != 2:
            if len(x) != 5:
                raise ValueError("Expected five timed target values")
            duration = x[4]
            lo, hi = self.meta["arrival_time_range_s"]
            if not math.isfinite(duration) or not lo <= duration <= hi:
                raise ValueError("Invalid arrival duration")
            x = x[:4]
        velocity = (0., 0.)
        # Velocity policies: split off arrival velocity, capped per CoreXY motor
        if self.velocity_mode:
            if len(x) == 2:  # bare XY means arrive at rest
                x = tuple(x) + (0., 0.)
            x, y, vx, vy = x
            velocity = (vx, vy)
            if not all(math.isfinite(v) for v in velocity) or max(abs(vx+vy), abs(vx-vy)) > self.meta['max_speed']+1e-9:
                raise ValueError('Invalid arrival velocity')
            x = (x, y)
        y = self.meta['defense_y']
        # 2D targets carry Y, which must lie in the trained range
        if self.is_2d:
            x, y = x
            if not math.isfinite(y) or not self.meta['y_min'] <= y <= self.meta['y_max']:
                raise ValueError('Target outside trained workspace')
        with self.lock:
            self.check()
            if not math.isfinite(x) or not self.meta['x_min'] <= x <= self.meta['x_max']:  # X out of range
                raise ValueError('Target outside trained workspace')
            # Allow only one outstanding MOVE at a time
            if self.pending is not None or self.queued is not None:
                return False
            # Do not repeatedly restart an unchanged target (wire resolution 0.01 mm).
            if not self.velocity_mode and abs(x-self.reference.target) < .00001 and abs(y-self.y_reference.target) < .00001:
                return False
            # Queue the full request, skipping an untimed repeat of the last one
            if self.velocity_mode:
                request = (x, y) + velocity + ((duration,) if self.timed_mode else ())
                if duration == 0 and self.last_request is not None and max(abs(a-b) for a,b in zip(request,self.last_request)) < 1e-10:
                    return False
                self.queued = request
            else:
                self.queued = (x, y) if self.is_2d else x
            return True

    def settled_at(self, x, now):
        """Require telemetry newer than the last acceptance, never a queued MOVE."""
        y = self.meta['defense_y']
        if self.is_2d:  # 2D targets carry their own Y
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

    def drain_events(self):
        """Return and clear the accepted/rejected MOVE event log."""
        with self.lock:
            events, self.events = self.events, []
            return events

    def _receive(self, message, now):
        """Handle one Pico message: telemetry, MOVE acknowledgements, or errors."""
        self.client.observe_response(message)
        if not isinstance(message, dict):  # ignore non-object lines
            return
        if self.client.safety_recovery_active:  # a limit switch tripped
            raise RuntimeError('Firmware owns limit recovery; trial stopped')
        # Planner rejected our MOVE: log it and keep the previous trajectory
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
        # Any other error, or failed limit recovery, ends the trial
        if message.get('status') == 'ERROR' or message.get('event') == 'limit_recovery_failed':
            raise RuntimeError('Firmware rejected command: '+str(message))
        # Streamed state: validate and store as latest telemetry
        if message.get('type') == 'state':
            validate_state(message, self.meta, self.workspace)
            self.state, self.state_at = message, now
        # Reply to our outstanding MOVE
        if self.pending is not None and message.get('id') == self.pending['id']:
            # Accepted: start tracking the new trajectory on the host
            if message.get('status') == 'ACCEPTED':
                p = self.pending
                duration = message['t_ms']/1000.
                if duration > 5.1:  # beyond the 5 s arrival-time limit
                    raise RuntimeError('Unexpected accepted trajectory duration')
                vx, vy = p.get('velocity', (0., 0.))
                brake = max(abs(vx+vy)/self.meta['max_acceleration'], abs(vx-vy)/self.meta['max_acceleration'], abs(vx)/self.meta.get('max_acceleration_x', self.meta['max_acceleration']), abs(vy)/self.meta.get('max_acceleration_y', self.meta['max_acceleration']))
                self.reference.accept(p['x'], p['sent'], duration, vx, brake)
                if self.velocity_mode:  # remember it to suppress duplicates
                    self.last_request = (p['x'], p['y'], vx, vy) + ((p.get('duration', 0.),) if self.timed_mode else ())
                self.y_reference.accept(p.get('y', self.meta['defense_y']), p['sent'], duration, vy, brake)
                self.accepted_at = now
                self.events.append(dict(event='accepted', id=p['id'], target_x_m=p['x'],
                                        target_y_m=p.get('y', self.meta['defense_y']),
                                        duration_s=duration, requested_duration_s=p.get('duration', 0.), ack_latency_s=now-p['sent']))
                self.pending = None
            elif message.get('status') in ('DONE', 'PREEMPTED'):
                raise RuntimeError('MOVE completed/preempted before acceptance')

    def _service(self, now):
        """Enforce watchdogs and send the queued MOVE once nothing is pending."""
        # Watchdogs: policy heartbeat, Pico telemetry, and MOVE acknowledgement
        if now-self.heartbeat_at > self.timeout:
            raise RuntimeError('Policy/camera watchdog expired')
        if now-self.state_at > self.timeout:
            raise RuntimeError('Controller telemetry watchdog expired')
        if self.pending is not None and now-self.pending['sent'] > self.timeout:
            raise RuntimeError('MOVE acknowledgement timed out; no retry')
        # Send the queued target as a MOVE (m to mm on the wire)
        if self.queued is not None and self.pending is None:
            x, self.queued = self.queued, None
            y = self.meta['defense_y']
            velocity = (0., 0.)
            duration = 0.
            if self.timed_mode:  # split off arrival time
                duration = x[4]
                x = x[:4]
            # Unpack by layout: XY plus velocity, XY, or X only
            if self.velocity_mode:
                x, y, vx, vy = x
                velocity = (vx, vy)
            elif self.is_2d:
                x, y = x
            ident = self.client.next_id
            self.client.next_id += 1
            self.pending = dict(id=ident, x=x, y=y, sent=now, velocity=velocity, duration=duration)
            packet = dict(id=ident, cmd='MOVE', x_mm=x*1000,
                            y_mm=y*1000, v_mm_ms=math.hypot(*velocity),
                            angle_rad=math.atan2(velocity[1], velocity[0]) if any(velocity) else 0., t_ms=duration*1000)
            if not self.velocity_mode:  # position-only policies send no heading
                packet.pop('angle_rad')
            self._send(packet)

    def _run(self):
        """Serial worker: read telemetry, service MOVEs, and STOP on exit or error."""
        try:
            # No synchronous query consumer remains; streaming cannot steal replies.
            # Leave 115200-baud bandwidth for MOVE acknowledgements as well as
            # verbose safety telemetry. Policy decisions still run at 50 Hz.
            self._send(dict(cmd='STREAM', hz=20))
            # Run until close() is called
            while not self.closed.is_set():
                line = self.client.ser.readline()
                now = self.clock()
                with self.lock:
                    if line:  # readline returns b'' on timeout
                        # A short serial timeout can split one JSON line across
                        # reads. Never discard the partial prefix.
                        self.receive_buffer += line
                        if len(self.receive_buffer) > 16384:  # no newline in 16 KiB: corrupt stream
                            raise RuntimeError('Unbounded serial frame')
                        # Handle every complete line in the buffer
                        while b'\n' in self.receive_buffer:
                            packet, self.receive_buffer = self.receive_buffer.split(b'\n', 1)
                            try:
                                message = json.loads(packet.decode('utf-8'))
                            except (ValueError, UnicodeDecodeError):
                                raise RuntimeError('Malformed serial telemetry')
                            self._receive(message, now)
                    if not self.closed.is_set():  # don't send after close
                        self._service(now)
        except Exception as error:
            with self.lock:
                self.error = str(error)
        finally:
            try:
                self.client.stop(force=self.force_stop)
            except Exception as error:
                with self.lock:
                    self.error = (self.error or '')+'; STOP failed: '+str(error)

    def close(self, force=False):
        """Stop the worker (which sends STOP) and wait up to 2 s for it."""
        self.force_stop = force
        self.closed.set()
        # Join the worker if it was started
        if self.thread:
            self.thread.join(timeout=2)
            if self.thread.is_alive():  # likely stuck in a blocking USB write
                raise RuntimeError('Serial worker did not stop; USB write may be blocked')
