"""Read Pico switch status or explicitly run the gantry HOME sequence."""
import argparse
import json
import math
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'refactor-movement'))
from movement import (configuration, connect, disable_stream, idle_state, load_settings as movement_settings,
                      query, send)
from transport import CommandRejected


def load_settings(path=HERE / 'settings.json'):
    """Load homing settings, checking the timeout and expected firmware digest."""
    settings = json.loads(path.read_text())
    timeout, digest = settings['timeout_s'], settings['expected_homing_digest']
    # Positive finite timeout; digest is null or a nonempty string
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('homing.timeout_s must be positive and finite')
    if digest is not None and (not isinstance(digest, str) or not digest.strip()):
        raise ValueError('homing.expected_homing_digest must be null or a nonempty string')
    return settings


def verify_config(config, settings):
    """Raise if the Pico's homing config digest differs from the expected one."""
    expected = settings['expected_homing_digest']
    if expected is not None and config.get('homing_config') != expected:
        raise ValueError(f"Pico homing digest {config.get('homing_config')} differs from {expected}")


def switches(client, require_clear=False):
    """Read limit switch states; optionally require every enabled switch released."""
    reply = query(client, 'SWITCHES', 'SWITCHES')
    entries = reply.get('switches')
    # Reply must be a well-formed list with at least one enabled switch
    if not isinstance(entries, list) or not all(
        isinstance(item, dict) and type(item.get('enabled')) is bool
        and isinstance(item.get('name'), str)
        and (not item['enabled'] or type(item.get('pressed')) is bool)
        for item in entries
    ) or not any(item['enabled'] for item in entries):
        raise RuntimeError(f'Invalid switch readback: {reply}')
    if require_clear:  # after homing, no enabled switch may still be pressed
        pressed = [item['name'] for item in entries if item['enabled'] and item['pressed']]
        if pressed:
            raise RuntimeError(f'Enabled switches still pressed: {pressed}')
    return reply


def home(client, workspace, settings, on_message=None):
    """Run or wait out HOME, check the switches released, and return the idle state."""
    deadline = time.monotonic() + settings['timeout_s']

    def remaining():
        """Return seconds left before the HOME timeout, raising once it passes."""
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise TimeoutError('Timed out waiting for HOME')
        return seconds

    def read_state():
        """Query the Pico STATE within the remaining time."""
        return query(client, 'STATE', 'state', timeout=min(client.query_timeout, remaining()),
                     on_message=on_message)

    def homing_active(state):
        """Return True while HOME or a limit-recovery re-home is in progress."""
        return state.get('homing') is True or state.get('limit_recovery_phase') in ('settling', 'homing')

    def wait_for_home(state):
        """Poll STATE every 0.1 s until homing ends, then require success."""
        while homing_active(state):  # poll until homing finishes
            time.sleep(min(.1, remaining()))
            state = read_state()
        # Homing ended: it must have homed without a failed recovery
        if state.get('homed') is not True or state.get('recovery_failed'):
            raise RuntimeError(f"HOME failed: {state.get('last_home_error') or state}")

    state = read_state()
    # Join a HOME already running, refuse if moving, else send HOME
    if homing_active(state):
        wait_for_home(state)
    elif state.get('moving') is not False:
        raise RuntimeError(f'Gantry is busy before HOME: {state}')
    else:
        token = client.next_id
        client.next_id += 1
        send(client.ser, dict(id=token, cmd='HOME'))
        try:
            client.wait_for_status(token, 'DONE', remaining(), on_message)
        except CommandRejected as error:
            if error.response.get('reason') != 'homing_busy':  # only homing_busy is recoverable
                raise
            # A limit trip can begin automatic HOME between STATE and our HOME.
            wait_for_home(read_state())
    switches(client, require_clear=True)
    return idle_state(client, workspace)


def main():
    """Print the Pico config and switches; with --execute, run HOME."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=HERE / 'settings.json')
    parser.add_argument('--movement-config', type=Path, default=HERE.parent / 'refactor-movement/settings.json')
    parser.add_argument('--execute', action='store_true', help='Explicitly request HOME after inspection')
    args = parser.parse_args()
    try:
        settings = load_settings(args.config)
        movement = movement_settings(args.movement_config)
        client = connect(movement)
        try:
            config, workspace = configuration(client, movement)
            verify_config(config, settings)
            print(json.dumps(config, indent=2))
            print(json.dumps(switches(client), indent=2))
            if args.execute:  # HOME only when explicitly requested
                disable_stream(client)
                try:
                    def print_progress(reply):
                        """Print homing progress messages, skipping switch-cleared noise."""
                        if reply.get('event') != 'unexpected_home_switch_cleared':
                            print(json.dumps(reply), flush=True)

                    state = home(client, workspace, settings, on_message=print_progress)
                    print(json.dumps(state, indent=2))
                except BaseException as error:
                    client.stop(force=isinstance(error, KeyboardInterrupt))
                    raise
        finally:
            client.close()
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        parser.exit(1, f'Homing failed: {error}\n')
    return 0


if __name__ == '__main__':  # command-line entry point
    raise SystemExit(main())
