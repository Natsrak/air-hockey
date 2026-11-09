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


def set_motion_limits(client, query_fn, speed, acceleration):
    """Set runtime limits only when idle; verify CONFIG before planning a shot."""
    from gantry.home_pico import send
    validate_motion_limits(speed, acceleration)
    idle_state(client, query_fn)
    ident = client.next_id
    client.next_id += 1
    send(client.ser, dict(id=ident, cmd='LIMITS', v_mm_ms=speed/1000,
                         a_mm_ms2=acceleration/1000000))
    client.wait_for_status(ident, 'ACCEPTED', timeout=2)
    config = query_fn(client, 'CONFIG', 'CONFIG')
    for field, expected in [('v_mm_ms', speed/1000), ('a_mm_ms2', acceleration/1000000)]:
        actual = config.get(field)
        if not isinstance(actual, (int, float)) or not math.isclose(actual, expected, rel_tol=1e-4, abs_tol=1e-8):
            raise RuntimeError('Controller did not adopt requested '+field)
    return config


def disable_stream(client):
    from gantry.home_pico import send
    ident = client.next_id
    client.next_id += 1
    send(client.ser, dict(id=ident, cmd='STREAM', hz=0))
    client.wait_for_status(ident, 'ACCEPTED', timeout=2)


def idle_state(client, query_fn, timeout=.2):
    """Drain transient moving reports; never reinterpret actual motion as stopped."""
    deadline = time.monotonic()+timeout
    while True:
        state = query_fn(client, 'STATE', 'state')
        if state.get('homed') is not True or state.get('position_source') != 'switch_homing' or state.get('faults', 0) or state.get('limits', 0):
            raise RuntimeError('Gantry lost reference or reported a fault/limit: '+str(state))
        if state.get('moving') is False and not state.get('homing', False):
            return state
        if time.monotonic() >= deadline:
            raise RuntimeError('Controller still reports unexpected motion; stopping test: '+str(state))
        time.sleep(.01)
