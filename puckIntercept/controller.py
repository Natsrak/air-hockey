"""Fresh controller snapshots for a stopped, single-move interception test."""
import time
import math
from pathlib import Path
import re


def validate_motion_limits(speed, acceleration):
    text = (Path(__file__).resolve().parents[1]/'gantry/config.h').read_text()
    caps = [float(re.search(r'const float\s+'+name+r'\s*=\s*([0-9.]+)f', text).group(1))
            for name in ('HARD_V_MAX', 'HARD_A_MAX')]
    for value, cap, label in zip((speed, acceleration), caps, ('speed', 'acceleration')):
        if not math.isfinite(value) or not 1 <= value <= cap:
            raise ValueError('{} must be between 1 and {} in gantry units'.format(label, cap))


def set_motion_limits(client, query_fn, speed, acceleration, *,
                      acceleration_x=None, acceleration_y=None):
    """Set runtime limits only when idle; verify CONFIG before planning a shot."""
    from gantry.home_pico import send
    validate_motion_limits(speed, acceleration)
    requested = dict(v_mm_ms=speed/1000, a_mm_ms2=acceleration/1000000)
    text = (Path(__file__).resolve().parents[1]/'gantry/config.h').read_text()
    cap = float(re.search(r'const float\s+HARD_AXIS_A_MAX\s*=\s*([0-9.]+)f', text).group(1))
    for field, value in [('ax_mm_ms2', acceleration_x), ('ay_mm_ms2', acceleration_y)]:
        if value is not None:
            if not math.isfinite(value) or not 0 < value <= cap:
                raise ValueError('Invalid axis acceleration')
            requested[field] = value/1000000
    idle_state(client, query_fn)
    ident = client.next_id
    client.next_id += 1
    send(client.ser, dict(id=ident, cmd='LIMITS', **requested))
    client.wait_for_status(ident, 'ACCEPTED', timeout=2)
    config = query_fn(client, 'CONFIG', 'CONFIG')
    for field, expected in requested.items():
        actual = config.get(field)
        if not isinstance(actual, (int, float)) or not math.isclose(actual, expected, rel_tol=1e-4, abs_tol=1e-8):
            raise RuntimeError('Controller did not adopt requested '+field)
    return config


def disable_stream(client):
    """Bounded retry of an idempotent startup command; never retry motion."""
    from gantry.home_pico import send
    ident = client.next_id
    client.next_id += 1
    last_error = None
    for attempt in range(3):
        send(client.ser, dict(id=ident, cmd='STREAM', hz=0))
        try:
            client.wait_for_status(ident, 'ACCEPTED', timeout=2)
            return
        except TimeoutError as error:
            last_error = error
            if attempt < 2:
                print('Startup STREAM acknowledgement missing; retrying ({}/3)'.format(attempt+2), flush=True)
    raise TimeoutError('Pico did not acknowledge STREAM after 3 attempts; no HOME or MOVE sent. '
                       'Check gantry firmware, USB connection and other serial applications.') from last_error


def idle_state(client, query_fn, timeout=.2):
    """Drain transient moving reports; never reinterpret actual motion as stopped."""
    deadline = time.monotonic()+timeout
    while True:
        state = query_fn(client, 'STATE', 'state')
        if state.get('homing') is True or state.get('limit_recovery_phase') in ('settling','homing'):
            from trajectory_planning.serial_controller import LimitSwitchRecovery
            raise LimitSwitchRecovery('Pico owns home-only recovery (phase {}). Trial stopped; homing continues.'.format(state.get('limit_recovery_phase','homing')))
        if state.get('homed') is not True or state.get('position_source') != 'switch_homing' or state.get('faults', 0) or state.get('limits', 0):
            detail=state.get('last_home_error') or getattr(client,'last_safety_error',None)
            raise RuntimeError('Gantry lost reference or reported a fault/limit: '+str(state)+'; recovery reason: '+str(detail))
        if state.get('moving') is False and not state.get('homing', False):
            return state
        if time.monotonic() >= deadline:
            raise RuntimeError('Controller still reports unexpected motion; stopping test: '+str(state))
        time.sleep(.01)
