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
    settings = json.loads(path.read_text())
    timeout, digest = settings['timeout_s'], settings['expected_homing_digest']
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('homing.timeout_s must be positive and finite')
    if digest is not None and (not isinstance(digest, str) or not digest.strip()):
        raise ValueError('homing.expected_homing_digest must be null or a nonempty string')
    return settings


def verify_config(config, settings):
    expected = settings['expected_homing_digest']
    if expected is not None and config.get('homing_config') != expected:
        raise ValueError(f"Pico homing digest {config.get('homing_config')} differs from {expected}")


def switches(client, require_clear=False):
    reply = query(client, 'SWITCHES', 'SWITCHES')
    entries = reply.get('switches')
    if not isinstance(entries, list) or not all(
        isinstance(item, dict) and type(item.get('enabled')) is bool
        and isinstance(item.get('name'), str)
        and (not item['enabled'] or type(item.get('pressed')) is bool)
        for item in entries
    ) or not any(item['enabled'] for item in entries):
        raise RuntimeError(f'Invalid switch readback: {reply}')
    if require_clear:
        pressed = [item['name'] for item in entries if item['enabled'] and item['pressed']]
        if pressed:
            raise RuntimeError(f'Enabled switches still pressed: {pressed}')
    return reply


def home(client, workspace, settings, on_message=None):
    deadline = time.monotonic() + settings['timeout_s']

    def remaining():
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise TimeoutError('Timed out waiting for HOME')
        return seconds

    def read_state():
        return query(client, 'STATE', 'state', timeout=min(client.query_timeout, remaining()),
                     on_message=on_message)

    def homing_active(state):
        return state.get('homing') is True or state.get('limit_recovery_phase') in ('settling', 'homing')

    def wait_for_home(state):
        while homing_active(state):
            time.sleep(min(.1, remaining()))
            state = read_state()
        if state.get('homed') is not True or state.get('recovery_failed'):
            raise RuntimeError(f"HOME failed: {state.get('last_home_error') or state}")

    state = read_state()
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
            if error.response.get('reason') != 'homing_busy':
                raise
            # A limit trip can begin automatic HOME between STATE and our HOME.
            wait_for_home(read_state())
    switches(client, require_clear=True)
    return idle_state(client, workspace)


def main():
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
            if args.execute:
                disable_stream(client)
                try:
                    def print_progress(reply):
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


if __name__ == '__main__':
    raise SystemExit(main())
