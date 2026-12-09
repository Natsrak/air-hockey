"""Gantry transport, bounded motion checks, and firmware build."""
import argparse
import errno
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from transport import LIMIT_RECOVERY_MODES, CommandRejected, SerialGantry, send

HERE = Path(__file__).resolve().parent
DEFAULT_SETTINGS = HERE / 'settings.json'
SKETCH = HERE / 'gantry'
SCOREBOARD_ADC_KEYS = ('robot_off_edge', 'robot_on_edge', 'opponent_off_edge', 'opponent_on_edge')


def scoreboard_bands(settings):
    """Return the validated scoreboard power ADC edges, or {} if not configured."""
    limits = settings.get('scoreboard_power_adc')
    if limits is None:  # scoreboard not calibrated
        return {}
    # All four keys, 12-bit integers, distinct off/on edges per side
    if (not isinstance(limits, dict) or set(limits) != set(SCOREBOARD_ADC_KEYS)
            or any(type(value) is not int or not 0 <= value <= 4095 for value in limits.values())
            or any(limits[side + '_off_edge'] == limits[side + '_on_edge'] for side in ('robot', 'opponent'))):
        raise ValueError('scoreboard_power_adc needs distinct 12-bit off_edge and on_edge values for both sides')
    return limits


def load_settings(path=DEFAULT_SETTINGS):
    """Load and validate the movement settings JSON."""
    settings = json.loads(path.read_text())
    settings.setdefault('usb_reconnect_timeout_s', 30)
    # Timeouts must be positive and finite
    for key in ('query_timeout_s', 'watchdog_ms', 'park_timeout_s', 'recovery_timeout_s',
                'usb_reconnect_timeout_s'):
        value = settings[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'movement.{key} must be positive and finite')
    # Integer settings must fall in their allowed ranges
    for key, lo, hi in (
        ('baudrate', 1, 1000000), ('stream_hz', 1, 20), ('limit_debounce_us', 1, 1000000),
    ):
        if type(settings[key]) is not int or not lo <= settings[key] <= hi:
            raise ValueError(f'movement.{key} must be an integer from {lo} to {hi}')
    if settings['stream_hz'] * settings['watchdog_ms'] <= 1000:  # watchdog shorter than one frame
        raise ValueError('Watchdog must exceed the telemetry stream interval')
    # Board FQBN and port must be nonempty strings
    for key in ('board', 'port'):
        if not isinstance(settings[key], str) or not settings[key].strip():
            raise ValueError(f'movement.{key} must be a nonempty string')
    scoreboard_bands(settings)
    return settings


def connect(settings):
    """Open the Pico serial port and set the command id and query timeout."""
    client = SerialGantry(settings['port'], settings['baudrate'])
    client.next_id = 100
    client.query_timeout = settings['query_timeout_s']
    return client


def usb_serial_number(client):
    """Return the USB serial number of the client's port, or None."""
    port = getattr(client.ser, 'port', None)
    if port:  # real serial port (not a test stub)
        from serial.tools import list_ports
        for device in list_ports.comports():  # find the enumerated device behind the port
            if os.path.realpath(device.device) == os.path.realpath(port):
                return device.serial_number
    return None


def pico_port(serial_number=None):
    """Return the one Pico serial port (optionally by serial number), or None; raise if several."""
    from serial.tools import list_ports

    matches = sorted({device.device for device in list_ports.comports()
                      if device.vid == 0x2e8a
                      and (serial_number is None or device.serial_number == serial_number)})
    if len(matches) > 1:  # ambiguous: refuse to guess
        raise RuntimeError('Multiple Pico USB serial devices: ' + ', '.join(matches)
                           + '. Set PORT to the gantry Pico’s /dev/serial/by-id/ path.')
    return matches[0] if matches else None


def usb_unavailable(error):
    """Return True if the error (or one it wraps) means the USB device is gone."""
    missing_device = (
        errno.ENOENT, errno.EIO, errno.ENODEV, errno.ENXIO, errno.EPIPE,
    )
    # Walk the exception chain looking for a missing-device errno
    while error is not None:
        if getattr(error, 'errno', None) in missing_device:
            return True
        # pyserial wraps termios errors from changing settings on a dead tty.
        if type(error).__module__ == 'termios' and error.args and error.args[0] in missing_device:
            return True
        error = error.__cause__ or error.__context__
    return False


def connect_when_available(settings, emit, serial_number=None):
    """Connect, waiting up to usb_reconnect_timeout_s for the Pico to re-enumerate."""
    deadline = time.monotonic() + settings['usb_reconnect_timeout_s']
    reported = False
    # Retry every 0.5 s while the USB device is missing
    while True:
        port = settings['port']
        if serial_number or port == 'auto':  # look the port up again each try
            port = pico_port(serial_number)
        try:
            if port is None:  # not enumerated yet
                detail = 'Waiting for the same Pico USB serial number' if serial_number else 'No Pico USB serial device found'
                raise OSError(errno.ENODEV, detail)
            return connect(dict(settings, port=port))
        except OSError as error:
            if not usb_unavailable(error):  # a real error, not a missing device
                raise
            if time.monotonic() >= deadline:  # gave up waiting
                raise TimeoutError(f'Pico USB did not return within {settings["usb_reconnect_timeout_s"]:g} s '
                                   f'(configured port {settings["port"]}): {error}') from error
            if not reported:  # log the wait once
                emit('waiting_for_pico_usb', port=settings['port'], reason=str(error))
                reported = True
            time.sleep(.5)


def query(client, cmd, kind, timeout=None, on_message=None, **fields):
    """Send a command and return the reply with its id and the given status or type."""
    token = client.query_sequence
    client.query_sequence += 1
    send(client.ser, dict(id=token, cmd=cmd, **fields))
    deadline = time.monotonic() + (client.query_timeout if timeout is None else timeout)
    partial = b''
    malformed = unmatched = 0
    # Read lines until the matching reply or the deadline
    while time.monotonic() < deadline:
        chunk = client.ser.readline()
        if not chunk:  # read timed out
            continue
        partial += chunk
        if len(partial) > 16384:  # runaway line: give up
            raise RuntimeError(f'Oversized serial frame while waiting for {kind}')
        if not partial.endswith(b'\n'):  # wait for the rest of the line
            continue
        line, partial = partial, b''
        try:
            reply = json.loads(line.decode())
        except (ValueError, UnicodeDecodeError):
            malformed += 1
            continue
        client.observe_response(reply)
        if on_message is not None and isinstance(reply, dict) and reply.get('type') == 'homing':  # progress
            on_message(reply)
        if not isinstance(reply, dict) or reply.get('id') != token:  # someone else's message
            unmatched += 1
            continue
        if reply.get('status') == 'ERROR':  # Pico rejected the command
            raise RuntimeError(f'{cmd} rejected: {reply}')
        if reply.get('status') == kind or reply.get('type') == kind:  # the reply we wanted
            return reply
    raise TimeoutError(f'No matching {kind} reply ({malformed} malformed frames, '
                       f'{unmatched} unrelated replies, {len(partial)} partial bytes)')


def read_scoreboard(client):
    """Return the Pico's scoreboard snapshot."""
    return query(client, 'SCORE_STATE', 'scoreboard', timeout=min(client.query_timeout, .5))


def restore_scoreboard(client, robot, opponent):
    """Tell the Pico the score currently shown on the scoreboard."""
    query(client, 'SCORE_SET', 'ACCEPTED', timeout=min(client.query_timeout, .5),
          robot=robot, opponent=opponent)


def reset_scoreboard(client):
    """Ask the Pico to press the scoreboard's RESET for a new game."""
    query(client, 'SCORE_RESET', 'ACCEPTED', timeout=min(client.query_timeout, .5))


def stop_game_motion(client, force=False):
    """Send a confirmed STOP, tolerating a move the Pico lets finish inside the walls."""
    try:
        client.stop(force=force, confirm=True)
    except CommandRejected as error:
        # The Pico completes the existing bounded move if braking in place would exit the workspace.
        if error.response.get('reason') != 'stop_leaves_bounds':
            raise


def wait_stopped(client, timeout):
    """Poll STATE until the gantry is not moving, homing or recovering."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:  # poll every 20 ms
        state = query(client, 'STATE', 'state', min(client.query_timeout, deadline - time.monotonic()))
        # Fully idle: no motion, homing, active MOVE or recovery
        if (state.get('moving') is False and state.get('homing') is False and 'move_id' not in state
                and state.get('limit_recovery_phase') not in ('settling', 'homing')):
            return state
        time.sleep(.02)
    raise TimeoutError('Gantry did not report that it stopped')


def configuration(client, settings):
    """Read CONFIG, check the firmware's safety features, and return (config, workspace mm)."""
    # Retry the read-only CONFIG query up to three times
    for attempt in range(3):
        try:
            config = query(client, 'CONFIG', 'CONFIG')
            break
        except TimeoutError as error:
            if attempt == 2:  # out of retries
                raise TimeoutError(f'CONFIG failed after 3 requests: {error}') from error
            print(f'{error}. Retrying read-only CONFIG ({attempt+2}/3).', flush=True)
    # Require homing, the limit interrupt and limit safety revision 2+
    if (config.get('firmware') != 'gantry' or config.get('homing_enabled') is not True
            or config.get('limit_interrupt') is not True or config.get('limit_recovery') not in LIMIT_RECOVERY_MODES
            or config.get('limit_safety_revision', 0) < 2):
        raise ValueError('Configured gantry firmware with switch homing and limit safety revision 2 required')
    expected = settings['limit_debounce_us']
    if config.get('limit_debounce_us') != expected:  # firmware built from different settings
        raise ValueError(f"Pico limit debounce is {config.get('limit_debounce_us')} us; JSON expects {expected} us")
    workspace = {}
    # Each axis needs finite, ordered soft-wall bounds
    for axis in 'xy':
        lo, hi = (config[axis + '_' + edge] for edge in ('min', 'max'))
        if not all(type(v) in (int, float) and math.isfinite(v) for v in (lo, hi)) or lo >= hi:  # bad bounds
            raise ValueError(f'Invalid firmware {axis.upper()} workspace')
        workspace.update({axis + 'min': lo, axis + 'max': hi})
    client.safety_verified = True
    return config, workspace


def disable_stream(client):
    """Turn off the Pico's state stream, retrying up to three times."""
    for attempt in range(3):  # up to three STREAM hz=0 requests
        ident = client.next_id
        client.next_id += 1
        send(client.ser, dict(id=ident, cmd='STREAM', hz=0))
        try:
            client.wait_for_status(ident, 'ACCEPTED', client.query_timeout)
            return
        except TimeoutError:
            if attempt == 2:  # out of retries
                raise TimeoutError('Pico did not acknowledge STREAM after 3 attempts')
            print(f'Pico STREAM acknowledgement missing. Retrying ({attempt+2}/3).', flush=True)


def idle_state(client, workspace):
    """Return STATE, requiring an idle, switch-homed, fault-free gantry at rest."""
    # The Pico checks travel bounds. Its step position can be slightly outside
    # the nominal workspace because its planner uses a boundary tolerance.
    state = query(client, 'STATE', 'state')
    # Any motion, recovery, trip, fault or missing home is not idle
    if (client.safety_recovery_active or state.get('moving') is not False
            or state.get('homed') is not True or state.get('position_source') != 'switch_homing'
            or state.get('limit_recovery_phase') in ('settling', 'homing')
            or state.get('homing') or state.get('limits') or state.get('faults')
            or state.get('recovery_failed') or 'move_id' in state):
        raise RuntimeError(f'Expected idle, switch-homed gantry: {state}')
    # Position must be finite and velocity effectively zero on both axes
    for axis in 'xy':
        value = state.get(axis + '_mm')
        if type(value) not in (int, float) or not math.isfinite(value):
            raise RuntimeError(f'Invalid current {axis.upper()} position: {state}')
        velocity = state.get('v' + axis + '_mm_ms')
        if type(velocity) not in (int, float) or not math.isfinite(velocity) or abs(velocity) > 1e-5:  # still moving
            raise RuntimeError(f'Invalid idle {axis.upper()} velocity: {state}')
    return state


def motion_limits(meta):
    """Convert a model's SI motion limits to LIMITS wire units, checked against config.h caps."""
    source = (SKETCH / 'config.h').read_text()
    fields = (
        ('v_mm_ms', 'max_speed', 1000, 'HARD_V_MAX'),
        ('a_mm_ms2', 'max_acceleration', 1000000, 'HARD_A_MAX'),
        ('ax_mm_ms2', 'max_acceleration_x', 1000000, 'HARD_AXIS_A_MAX'),
        ('ay_mm_ms2', 'max_acceleration_y', 1000000, 'HARD_AXIS_A_MAX'),
    )
    result = {}
    # Read each hard cap from config.h and check the model's value against it
    for wire, key, divisor, cap in fields:
        maximum = float(re.search(r'\b' + cap + r'\s*=\s*([0-9.]+)f', source).group(1))
        value = meta[key] * 1000
        minimum = 1 if wire in ('v_mm_ms', 'a_mm_ms2') else 0
        if not math.isfinite(value) or not 0 < value <= maximum or value < minimum:  # out of range
            raise ValueError(f'Model {key} exceeds firmware capability ({maximum / 1000:g} SI)')
        result[wire] = value / divisor
    return result


def set_motion_limits(client, limits, workspace, settings):
    """Send LIMITS while idle and confirm via CONFIG that the Pico adopted them."""
    idle_state(client, workspace)
    ident = client.next_id
    client.next_id += 1
    send(client.ser, dict(id=ident, cmd='LIMITS', **limits))
    client.wait_for_status(ident, 'ACCEPTED', client.query_timeout)
    actual, _ = configuration(client, settings)
    # Each limit must read back as sent
    for key, expected in limits.items():
        if not math.isclose(actual[key], expected, rel_tol=1e-4, abs_tol=1e-8):
            raise RuntimeError(f'Pico did not adopt {key}: {actual[key]} vs {expected}')


def move(client, xy, workspace, timeout):
    """Move to an XY target in meters from idle and check it stopped within 0.5 mm."""
    # Target must be two finite values inside the firmware workspace
    if len(xy) != 2 or any(
        not math.isfinite(value) or not workspace[axis + 'min'] <= value * 1000 <= workspace[axis + 'max']
        for axis, value in zip('xy', xy)
    ):
        raise ValueError('Move target must be inside the firmware workspace')
    idle_state(client, workspace)
    client.move_and_wait(*xy, 0, timeout=timeout)
    state = idle_state(client, workspace)
    if any(abs(state[axis + '_mm'] - value * 1000) > .5 for axis, value in zip('xy', xy)):  # missed target
        raise RuntimeError(f'Final gantry position differs from target {xy}: {state}')
    return state


def verify_recovery(client, workspace, timeout):
    """Require fresh firmware state before any new park; never repeat HOME or MOVE."""
    deadline = time.monotonic() + timeout
    # Poll STATE every 50 ms until recovery has finished and the gantry is idle
    while time.monotonic() < deadline:
        state = query(client, 'STATE', 'state', min(client.query_timeout, deadline - time.monotonic()))
        phase = state.get('limit_recovery_phase')
        if state.get('recovery_failed') or phase in ('failed', 'blocked'):  # needs a manual HOME
            raise RuntimeError(f'Firmware limit recovery failed: {state}')
        if state.get('homing') or phase in ('settling', 'homing'):  # still recovering
            client.limit_recovery_seen = True
            time.sleep(.05)
            continue
        # After a recovery, require a fresh home and a completed phase
        if client.limit_recovery_seen:
            if state.get('homed') is not True or state.get('limits') or state.get('faults'):
                raise RuntimeError(f'Firmware did not restore a safe home reference: {state}')
            # A solicited, post-recovery STATE may follow a lost autonomous event.
            # Revision 2 reports the completed phase in STATE as well.
            if phase not in ('complete', 'backoff_complete'):
                raise RuntimeError(f'Firmware did not confirm completion of limit recovery: {state}')
            client.safety_recovery_active = False
        if state.get('moving') is False and 'move_id' not in state:  # stopped: final idle check
            return idle_state(client, workspace)
        time.sleep(.05)
    raise TimeoutError('Gantry did not reach a verified idle, homed state')


def generate_debounce(settings):
    """Write movement_config_generated.h with the limit debounce and scoreboard ADC edges."""
    bands = scoreboard_bands(settings)
    header = SKETCH / 'movement_config_generated.h'
    header.write_text(
        '// Generated from movement settings.json by movement.py.\n'
        '#pragma once\n'
        f"#define GANTRY_NORMAL_DEBOUNCE_US {settings['limit_debounce_us']}u\n"
        + ''.join(f'#define SCOREBOARD_{key.upper()} {bands[key]}\n'
                  for key in SCOREBOARD_ADC_KEYS if key in bands)
    )


def build(settings):
    """Generate the config headers and compile the firmware with arduino-cli; return the UF2 path."""
    generate_debounce(settings)
    subprocess.run([sys.executable, str(SKETCH / 'generate_homing_config.py')], check=True)
    output = HERE / 'build'
    bundled = '/Applications/Arduino IDE.app/Contents/Resources/app/lib/backend/resources/arduino-cli'
    cli = shutil.which('arduino-cli') or (bundled if Path(bundled).is_file() else 'arduino-cli')
    # macOS framework Python otherwise points Arduino's bundled Python at itself.
    env = dict(os.environ)
    env.pop('__PYVENV_LAUNCHER__', None)
    subprocess.run([cli, 'compile', '--fqbn', settings['board'], '--output-dir',
                    str(output), str(SKETCH)], check=True, env=env)
    return output / 'gantry.ino.uf2'



def main():
    """Run one action: inspect, scoreboard, move, stop, generate, build or flash."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('inspect', 'scoreboard', 'move', 'stop', 'generate', 'build', 'flash'),
                        default='inspect', nargs='?')
    parser.add_argument('--config', type=Path, default=DEFAULT_SETTINGS)
    parser.add_argument('--port', help='Serial device path, or auto to select one Pico')
    parser.add_argument('--xy-mm', type=float, nargs=2)
    parser.add_argument('--uf2', type=Path, help='Use a prepared image for flash')
    parser.add_argument('--motor-power-off', action='store_true',
                        help='Confirm motor power is off for the USB firmware update')
    args = parser.parse_args()
    try:
        settings = load_settings(args.config)
        if args.port is not None:  # --port overrides the JSON
            settings['port'] = args.port
        # Offline actions: generate headers, build, or flash
        if args.action == 'generate':
            generate_debounce(settings)
            subprocess.run([sys.executable, str(SKETCH / 'generate_homing_config.py')], check=True)
            return 0
        if args.action in ('build', 'flash'):
            if args.action == 'flash' and not args.motor_power_off:  # never flash with 36 V on
                parser.error('flash requires --motor-power-off')
            binary = build(settings) if args.uf2 is None or args.action == 'build' else args.uf2
            # Flash: check the homing settings and pass their digest to verify the board
            if args.action == 'flash':
                from flash import flash

                from gantry.generate_homing_config import render

                header, errors = render(json.loads((SKETCH / 'homing_settings.json').read_text()))
                if errors:  # refuse to flash firmware with homing disabled
                    raise ValueError('Invalid firmware homing settings: ' + '; '.join(errors))
                digest = re.search(r'DIGEST="([0-9a-f]+)"', header).group(1)
                if settings['port'] == 'auto':  # resolve auto now if a Pico is enumerated
                    port = pico_port()
                    if port is not None:  # may already be in BOOTSEL with no serial port
                        settings['port'] = port
                print(f'Using prepared image {binary}', flush=True)
                print(json.dumps(flash(binary, settings, digest, connect, configuration), indent=2))
            else:
                print(binary)
            return 0
        # Online actions need a Pico serial port
        if settings['port'] == 'auto':
            port = pico_port()
            if port is None:  # nothing plugged in
                raise RuntimeError('No Pico USB serial device found. Check the USB connection.')
            settings['port'] = port
        client = connect(settings)
        try:
            if args.action == 'scoreboard':  # read-only scoreboard snapshot
                disable_stream(client)
                print(json.dumps(read_scoreboard(client), indent=2))
                return 0
            if args.action == 'stop':  # forced STOP, then wait for rest
                client.stop(force=True, confirm=True)
                print(json.dumps(wait_stopped(client, settings['park_timeout_s']), indent=2))
                return 0
            config, workspace = configuration(client, settings)
            print(json.dumps(config, indent=2))
            if args.action == 'move':  # one checked move; STOP on any error
                if args.xy_mm is None:
                    parser.error('move requires --xy-mm X Y')
                try:
                    print(json.dumps(move(client, [v / 1000 for v in args.xy_mm], workspace,
                                          settings['park_timeout_s']), indent=2))
                except BaseException:
                    client.stop()
                    raise
        finally:
            client.close()
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        parser.exit(1, f'Movement failed: {error}\n')
    return 0


if __name__ == '__main__':  # command-line entry point
    raise SystemExit(main())
