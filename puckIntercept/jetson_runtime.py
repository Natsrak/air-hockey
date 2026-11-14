#!/usr/bin/env python3
"""Jetson-side inventory and USB UF2 flashing. Never homes or moves the paddle."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory():
    return dict(root=str(ROOT), files={str(p.relative_to(ROOT)): dict(sha256=sha(p), bytes=p.stat().st_size)
                for p in sorted(ROOT.rglob('*')) if p.is_file() and '__pycache__' not in p.parts
                and '.git' not in p.parts})


def select_port(requested):
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    if requested != 'auto':
        requested_path = str(Path(requested).resolve())
        choices = [p.device for p in ports if str(Path(p.device).resolve()) == requested_path and p.vid == 0x2e8a]
        if len(choices) != 1:
            raise RuntimeError('Requested device is not an enumerated Raspberry Pi USB serial board: '+requested)
        return choices[0]
    choices = [p.device for p in ports if p.vid == 0x2e8a]
    if len(choices) != 1:
        raise RuntimeError('Expected one Raspberry Pi USB serial board; found {}. Specify --port.'.format(choices))
    return choices[0]


def configuration(port, timeout=5):
    import serial
    with serial.Serial(port, 115200, timeout=.1, write_timeout=1) as connection:
        connection.reset_input_buffer()
        connection.write(b'{"id":91234,"cmd":"CONFIG"}\n')
        deadline = time.monotonic()+timeout
        while time.monotonic() < deadline:
            try:
                obj = json.loads(connection.readline().decode())
            except (ValueError, UnicodeDecodeError):
                continue
            if isinstance(obj, dict) and obj.get('status') == 'CONFIG' and obj.get('id') == 91234:
                return obj
    raise TimeoutError('No gantry CONFIG response; current firmware may be another sketch')


def bootsel_devices():
    result = subprocess.run(['lsblk', '-J', '-p', '-o', 'NAME,LABEL,MOUNTPOINT'], check=True,
                            stdout=subprocess.PIPE, universal_newlines=True)
    found = []
    def visit(items):
        for item in items:
            if item.get('label') == 'RPI-RP2':
                item['path'] = item['name']
                found.append(item)
            visit(item.get('children', []))
    visit(json.loads(result.stdout)['blockdevices'])
    return found


def bootsel_mount(sudo_mount=False):
    devices = bootsel_devices()
    if len(devices) > 1:
        raise RuntimeError('Multiple RPI-RP2 volumes; connect only the intended Pico before flashing')
    if not devices:
        return None
    device = devices[0]
    if not device.get('mountpoint'):
        if not shutil.which('udisksctl'):
            raise RuntimeError('BOOTSEL volume is unmounted; install udisks2 or mount RPI-RP2, then retry')
        result = subprocess.run(['udisksctl', 'mount', '--block-device', device['path'], '--no-user-interaction'],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        if result.returncode:
            if not sudo_mount:
                raise RuntimeError('Jetson refused to mount RPI-RP2: '+result.stderr.strip()+
                                   '. Mount /dev/disk/by-label/RPI-RP2 with write access in the Jetson terminal, then retry.')
            subprocess.run(['sudo','-n','mkdir','-p','/mnt/pico'],check=True)
            subprocess.run(['sudo','-n','mount','-t','vfat','-o',
                            'uid={},gid={},nodev,nosuid,noexec'.format(os.getuid(),os.getgid()),
                            device['path'],'/mnt/pico'],check=True)
        devices = bootsel_devices()
        if len(devices) != 1:
            raise RuntimeError('Pico BOOTSEL volume disappeared before upload')
        device = devices[0]
    if not device.get('mountpoint'):
        raise RuntimeError('Mount RPI-RP2 with write access, then retry')
    path = Path(device['mountpoint'])
    info = path/'INFO_UF2.TXT'
    if not info.is_file() or 'RPI-RP2' not in info.read_text():
        raise RuntimeError('Unexpected UF2 volume identity; refusing to copy firmware')
    return path


def checked_binary(path, metadata):
    if sha(path) != metadata['uf2_sha256']:
        raise ValueError('UF2 checksum differs from build record')
    data = path.read_bytes()
    if not data or len(data) % 512:
        raise ValueError('Invalid UF2 size')
    for offset in range(0, len(data), 512):
        block = data[offset:offset+512]
        words = struct.unpack('<8I', block[:32])
        if words[:2] != (0x0a324655, 0x9e5d5157) or struct.unpack('<I', block[-4:])[0] != 0x0ab16f30:
            raise ValueError('Invalid UF2 magic')
        if not words[2] & 0x2000 or words[7] != 0xe48bff56:
            raise ValueError('Firmware must be an RP2040 family UF2')
    return data


def demo_info(port):
    import serial
    config=configuration(port,timeout=3)
    if config.get('firmware')!='corexy_pico' or config.get('limit_interrupt') is not True or config.get('limit_recovery')!='home_only' or config.get('limit_safety_revision',0)<2:
        raise RuntimeError('Updated shared interrupt/home-only demo firmware required')
    with serial.Serial(port, 115200, timeout=.1, write_timeout=1) as connection:
        connection.reset_input_buffer()
        connection.write(b'?\n')  # Prints help; no movement.
        lines = []
        deadline = time.monotonic()+3
        while time.monotonic() < deadline:
            line = connection.readline().decode('utf8', errors='replace').strip()
            if line:
                lines.append(line)
            text = '\n'.join(lines)
            if 'sq <mm>' in text and 'v <mm/ms>' in text and 'send anything during a move = stop' in text:
                return dict(firmware='corexy_pico', help=lines, safety_config=config)
    raise RuntimeError('No corexy_pico help response')


def scoreboard_info(port, timeout=3):
    import serial
    import sys
    sys.path.insert(0, str(ROOT/'scoreboard'))
    from scoreboard import parse_score
    with serial.Serial(port, 115200, timeout=.1, write_timeout=1) as connection:
        connection.reset_input_buffer()
        # Listen to periodic reports; never send a reset command.
        deadline = time.monotonic()+timeout
        while time.monotonic() < deadline:
            try:
                opponent, robot, gp26, gp27 = parse_score(connection.read_until(b'\n', 256).decode('ascii'))
            except (ValueError, UnicodeDecodeError):
                continue
            return dict(firmware='scoreboard', opponent=opponent, robot=robot,
                        gp26_adc=gp26, gp27_adc=gp27)
    raise TimeoutError('No valid SCORE response from scoreboard firmware')


def firmware_info(port, firmware):
    if firmware == 'scoreboard':
        return scoreboard_info(port)
    return configuration(port, timeout=2) if firmware == 'gantry' else demo_info(port)


def flash(requested, firmware='gantry', sudo_mount=False):
    import serial
    if firmware not in ('gantry', 'corexy_pico', 'scoreboard'):
        raise ValueError('Unknown firmware')
    metadata = json.loads((ROOT/('firmware/build.json' if firmware == 'gantry' else 'firmware/'+firmware+'.build.json')).read_text())
    binary = ROOT/('firmware/'+firmware+'.ino.uf2')
    data = checked_binary(binary, metadata)
    # A blank/crashed board may already be in BOOTSEL, with no serial port.
    volume = bootsel_mount(sudo_mount) if sudo_mount else bootsel_mount()
    if volume is None:
        port = select_port(requested)
        # Arduino-Pico USB firmware normally enters BOOTSEL on a 1200-baud touch.
        with serial.Serial(port, 1200, timeout=.1) as connection:
            connection.dtr = False
        deadline = time.monotonic()+15
        while time.monotonic() < deadline:
            volume = bootsel_mount(sudo_mount) if sudo_mount else bootsel_mount()
            if volume is not None:
                break
            time.sleep(.25)
    if volume is None:
        raise RuntimeError('No RPI-RP2 volume. Hold BOOTSEL while reconnecting the Pico to Jetson, then retry flash.')
    # Boot ROM checks UF2 and reboots automatically after receiving all blocks.
    with (volume/(firmware+'.uf2')).open('wb') as output:
        output.write(data)
        output.flush()
        os.fsync(output.fileno())
    deadline = time.monotonic()+25
    config = None
    last_error = None
    while time.monotonic() < deadline:
        try:
            port = select_port(requested)
            config = firmware_info(port, firmware)
            break
        except (RuntimeError, OSError, TimeoutError, serial.SerialException) as error:
            last_error = str(error)
            time.sleep(.5)
    if config is None:
        raise RuntimeError('UF2 copied but firmware boot unverified: '+str(last_error)+
                           '. Keep motor power OFF; unplug/reconnect Pico USB WITHOUT BOOTSEL, then use verify --firmware '+firmware+'. Do not assume another flash is needed.')
    if firmware == 'gantry' and (config.get('homing_config') != metadata['homing_config'] or config.get('homing_enabled') is not True):
        raise RuntimeError('Running firmware homing digest/enabled state differs from build')
    if firmware == 'gantry' and config.get('motor_pulldowns') is not True:
        raise RuntimeError('Running firmware did not confirm GP2-GP5 pull-downs')
    if firmware == 'gantry' and (config.get('limit_interrupt') is not True or config.get('limit_recovery')!='home_only' or config.get('limit_safety_revision',0)<2):
        raise RuntimeError('Running firmware did not confirm interrupt/home-only recovery')
    report = dict(flashed_utc=datetime.now(timezone.utc).isoformat(), uf2_sha256=sha(binary),
                  firmware_config=config, result='flashed_and_config_verified')
    report['firmware'] = firmware
    if firmware == 'corexy_pico':
        report['result'] = 'flashed_and_demo_help_verified'
    if firmware == 'scoreboard':
        report['result'] = 'flashed_and_score_verified'
    (ROOT/'flash_receipt.json').write_text(json.dumps(report, indent=2)+'\n')
    return report


def verify_running(requested, firmware):
    """Verify an already-written image after a manual USB reconnect; no reset/motion."""
    if firmware == 'gantry':
        metadata = json.loads((ROOT/'firmware/build.json').read_text())
        info = configuration(select_port(requested))
        if info.get('homing_config') != metadata['homing_config'] or info.get('homing_enabled') is not True or info.get('motor_pulldowns') is not True or info.get('limit_interrupt') is not True or info.get('limit_recovery')!='home_only' or info.get('limit_safety_revision',0)<2:
            raise RuntimeError('Running gantry configuration does not match the prepared image')
    else:
        info = firmware_info(select_port(requested), firmware)
    report = dict(verified_utc=datetime.now(timezone.utc).isoformat(), firmware=firmware,
                  firmware_config=info, result='running_firmware_verified_after_reconnect')
    (ROOT/'flash_receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def inspect(requested, firmware='gantry'):
    if firmware == 'scoreboard':
        port = select_port(requested)
        return dict(port=port, firmware_config=scoreboard_info(port))
    import cv2
    import numpy
    import serial
    from serial.tools import list_ports
    report = dict(python=__import__('sys').version, opencv=cv2.__version__, numpy=numpy.__version__,
                  pyserial=serial.__version__, ports=[dict(device=p.device, vid=p.vid, pid=p.pid,
                  serial_number=p.serial_number) for p in list_ports.comports()],
                  cameras=sorted(str(p) for p in Path('/dev').glob('video*')))
    report['firmware_config'] = configuration(select_port(requested))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['inventory', 'inspect', 'flash', 'verify'])
    parser.add_argument('--port', default='auto')
    parser.add_argument('--firmware', choices=['gantry', 'corexy_pico', 'scoreboard'], default='gantry')
    parser.add_argument('--motor-power-off', action='store_true')
    parser.add_argument('--sudo-mount', action='store_true', help='Allow sudo -n only to mount the identified BOOTSEL volume; run sudo -v first in the same terminal')
    args = parser.parse_args()
    if args.action == 'flash' and not args.motor_power_off:
        parser.error('gantry/MOTOR_PULLDOWNS.md requires motor supply OFF; pass --motor-power-off only after switching it off')
    result = inventory() if args.action == 'inventory' else inspect(args.port, args.firmware) if args.action == 'inspect' else verify_running(args.port,args.firmware) if args.action == 'verify' else flash(args.port, args.firmware, args.sudo_mount)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
