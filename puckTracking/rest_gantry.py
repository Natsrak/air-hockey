"""Scoped initialization wrapper around an existing SerialGantry instance.

Construction never opens a port. The caller supplies the real client or a fake.
SET_POS declares a manually placed paddle position; it is not homing.
"""
import json
import math
import time
import numpy as np
from shot_bridge import point, bounds, inside, encode_packet


class RestGantry:
    def __init__(self, client, start_position_m, workspace_mm):
        self.client = client
        self.start_position_m = point(start_position_m, 'hardcoded paddle start in meters')
        self.workspace_mm = bounds(workspace_mm, 'gantry workspace')
        if not inside(self.start_position_m*1000, self.workspace_mm):
            raise ValueError('Hardcoded paddle start is outside the configured workspace')
        self.initialized = False

    @classmethod
    def from_settings(cls, client, settings):
        """Use the single hardcoded meter-valued start from the shot settings."""
        return cls(client, settings['start_position_gantry_m'], settings['workspace_mm'])

    def _write(self, message):
        payload = encode_packet(message)
        if self.client.ser.write(payload) != len(payload):
            raise OSError('Partial serial write during initialization')
        self.client.ser.flush()

    def initialize_start(self, timeout=2.0):
        """Declare known stopped position, then verify the controller adopted it."""
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('Initialization timeout must be positive and finite')
        if self.initialized:
            raise RuntimeError('Already initialized; do not redefine position for every shot')
        command_id = self.client.next_id
        self.client.next_id += 1
        mm = np.round(self.start_position_m*1000,6)
        self._write(dict(id=command_id, cmd='SET_POS', x_mm=float(mm[0]), y_mm=float(mm[1])))
        self.client.wait_for_status(command_id, 'ACCEPTED', timeout=timeout)
        # SET_POS acknowledgment can precede the scheduled core-1 step-counter
        # reset. Do not issue MOVE until stopped/homed STATE agrees with it.
        deadline = time.monotonic()+timeout
        next_query = float('-inf')
        while time.monotonic() < deadline:
            now = time.monotonic()
            if now >= next_query:
                self._write(dict(cmd='STATE'))
                next_query = now+.05
            line = self.client.ser.readline()
            if not line:
                continue
            try:
                state = json.loads(line.decode('utf8').strip())
            except (UnicodeDecodeError, ValueError):
                continue
            if not isinstance(state, dict) or state.get('type') != 'state':
                continue
            if state.get('homed') is not True or state.get('moving') is not False:
                continue
            try:
                xy = point([state['x_mm'], state['y_mm']], 'controller position')
            except (ValueError, KeyError, TypeError):
                continue
            if np.max(np.abs(xy-mm)) <= .2:
                self.initialized = True
                return state
        raise TimeoutError('Controller did not confirm the hardcoded stopped start position; no MOVE sent')

    def send_contact_and_wait(self, goal, timeout=5.0):
        """Reuse unchanged SerialGantry meter API, with default zero arrival speed."""
        if not self.initialized:
            raise RuntimeError('Initialize and verify the hardcoded paddle start before MOVE')
        if goal['speed_mm_ms'] != 0 or goal.get('arrival_time_ms') is not None:
            raise ValueError('Existing SerialGantry supports only rest arrival without an explicit arrival time')
        target = point(goal['contact_gantry_mm'], 'contact target in mm')
        if not inside(target, self.workspace_mm):
            raise ValueError('Contact target outside configured workspace')
        angle = float(goal['angle_gantry_rad'])
        if not math.isfinite(angle) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('Heading and timeout must be valid')
        try:
            return self.client.move_and_wait(x_m=float(target[0]/1000),
                                             y_m=float(target[1]/1000),
                                             angle_rad=angle, timeout=timeout)
        except BaseException as error:
            self.initialized = False
            try:
                self.client.stop(force=isinstance(error,KeyboardInterrupt))
            except (OSError, RuntimeError):
                pass
            raise
