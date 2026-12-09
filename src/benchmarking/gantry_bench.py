"""Pico gantry helpers shared by the K3-K6 motion benchmarks (Python 3.6)."""
import sys
import time

from benchmark_io import REFACTOR

# Make the Jetson runtime's movement and homing modules importable.
for _folder in ('refactor-movement', 'refactor-homing'):
    if str(REFACTOR / _folder) not in sys.path:  # avoid duplicate entries
        sys.path.insert(0, str(REFACTOR / _folder))
import homing  # noqa: E402
import movement  # noqa: E402
from transport import send  # noqa: E402

# Square-and-diagonals route: A B C D are the square's corners, visited
# A->B->C->D->A->D->C->B->A->C->A->B->D->B->A (sides both ways, both diagonals both ways).
ROUTE = 'ABCDADCBACABDBA'
SIDE_MM = 254.0


def square(origin, workspace, side=SIDE_MM):
    """Return the square's corners A-D (mm), refusing any outside the Pico workspace."""
    x, y = origin
    points = {'A': (x, y), 'B': (x + side, y), 'C': (x + side, y + side), 'D': (x, y + side)}
    # Every corner coordinate must lie within the soft walls.
    for name, point in points.items():
        for axis, value in zip('xy', point):
            if not workspace[axis + 'min'] <= value <= workspace[axis + 'max']:  # past a wall
                raise ValueError('Target {} {}={} mm is outside the Pico workspace'.format(
                    name, axis.upper(), value))
    return points


def open_gantry(port):
    """Connect to the gantry Pico ('auto' finds its USB port); return client and settings."""
    settings = movement.load_settings()
    settings['port'] = movement.pico_port() if port == 'auto' else port
    if not settings['port']:  # auto-detect found no Pico
        raise RuntimeError('No gantry Pico USB port found')
    return movement.connect(settings), settings


def preflight(client, settings, capability=None):
    """Check homing digest and gantry safety; capability names a required benchmark CONFIG flag."""
    movement.disable_stream(client)
    config, workspace = movement.configuration(client, settings)
    home = homing.load_settings()
    homing.verify_config(config, home)
    # Require the benchmark build plus motor pull-downs and limit recovery.
    if ((capability and config.get(capability) is not True) or config.get('motor_pulldowns') is not True
            or config.get('limit_recovery') != 'backoff_or_pause'):
        raise RuntimeError('Expected motion benchmark firmware with {} and current gantry safety. '
                           'CONFIG: {}'.format(capability, config))
    return config, workspace, home


def fault_count(state):
    """The Pico's cumulative step-timing fault counter (STATE omits it when zero)."""
    value = state.get('faults', 0)
    return value if type(value) is int else -1


def checked_state(client, reference):
    """Query STATE and fail unless the gantry is homed, idle, fault-free and limit-free."""
    state = movement.query(client, 'STATE', 'state')
    # Any fault, limit trip, homing or recovery invalidates the benchmark.
    if (state.get('homed') is not True or state.get('position_source') != reference
            or state.get('moving') is not False or 'move_id' in state or state.get('faults')
            or state.get('limits') or state.get('homing') or state.get('recovery_failed')
            or client.limit_recovery_seen or client.safety_recovery_active):
        raise RuntimeError('Unexpected gantry state or recovery event: {}'.format(state))
    return state


def collect_move(client, point, timeout, duration_ms=0, arrival=False, trace=False):
    """Send one MOVE and wait for DONE (and ARRIVAL when requested).

    Returns (ACCEPTED reply, ARRIVAL reply or None). ARRIVAL may arrive before or
    after DONE. It needs firmware built with COREXY_BENCH_MOTION_TIMING.
    """
    ident = client.next_id
    client.next_id += 1
    samples = []

    def collect(reply):
        """Keep ARRIVAL replies and fail on an interrupted MOVE."""
        if reply.get('status') == 'ARRIVAL':  # may come before or after DONE
            samples.append(reply)
        if reply.get('status') in ('PREEMPTED', 'ABORTED'):  # move cut short
            raise RuntimeError('MOVE interrupted: {}'.format(reply))

    send(client.ser, dict(id=ident, cmd='MOVE', x_mm=point[0], y_mm=point[1],
                          t_ms=duration_ms, measure_arrival=arrival, trace_trajectory=trace))
    accepted = client.wait_for_status(ident, 'ACCEPTED', timeout, collect)
    client.wait_for_status(ident, 'DONE', timeout, collect)
    if arrival and not samples:  # ARRIVAL still pending after DONE
        client.wait_for_status(ident, 'ARRIVAL', timeout, collect)
    return accepted, samples[0] if samples else None


def set_reference(client, point, timeout):
    """SET_POS for an unpowered or relative run; returns the settled state."""
    movement.query(client, 'SET_POS', 'ACCEPTED', x_mm=point[0], y_mm=point[1])
    deadline = time.monotonic() + timeout
    # Poll STATE every 10 ms until the gantry is idle.
    while time.monotonic() < deadline:
        state = movement.query(client, 'STATE', 'state')
        if state.get('moving') is False and 'move_id' not in state:  # settled
            return checked_state(client, 'manual_set_pos')
        time.sleep(.01)
    raise TimeoutError('Pico did not settle after SET_POS')
