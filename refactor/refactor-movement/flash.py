"""Jetson-side RP2040 UF2 upload and CONFIG verification."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import time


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


def bootsel_mount():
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
            raise RuntimeError('Cannot mount Pico BOOTSEL volume: '+result.stderr.strip())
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


def checked_binary(path):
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


def flash(binary, settings, digest, connect, configuration):
    import serial
    from serial.tools import list_ports

    payload = checked_binary(binary)

    def pico_ports():
        return [port for port in list_ports.comports() if port.vid == 0x2e8a]

    candidates = [port for port in pico_ports()
                  if Path(port.device).resolve() == Path(settings['port']).resolve()]
    if len(candidates) != 1:
        raise RuntimeError('Configured movement port must identify one enumerated Raspberry Pi Pico')
    pico = candidates[0]
    if not pico.serial_number:
        raise RuntimeError('Pico USB serial number is required to verify the same board after flashing')
    if bootsel_devices():
        raise RuntimeError('Disconnect any other Pico already in BOOTSEL before flashing')
    with serial.Serial(pico.device, 1200, timeout=.1) as connection:
        connection.dtr = False

    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        volume = bootsel_mount()
        if volume is not None:
            break
        time.sleep(.25)
    else:
        raise RuntimeError('Pico did not enter BOOTSEL after the 1200-baud touch')

    with (volume / 'gantry.uf2').open('wb') as output:
        output.write(payload)
        output.flush()
        os.fsync(output.fileno())

    deadline = time.monotonic() + 25
    last_error = 'Pico did not re-enumerate'
    while time.monotonic() < deadline:
        matches = [port for port in pico_ports() if port.serial_number == pico.serial_number]
        if len(matches) == 1:
            client = None
            try:
                client = connect(dict(settings, port=matches[0].device))
                config, _ = configuration(client, settings)
                if config.get('homing_config') != digest or config.get('motor_pulldowns') is not True:
                    raise RuntimeError('Running digest or motor pull-downs differ from the build')
                return dict(port=matches[0].device, config=config,
                            uf2_sha256=hashlib.sha256(payload).hexdigest())
            except (OSError, ValueError, RuntimeError, TimeoutError) as error:
                last_error = str(error)
            finally:
                if client:
                    client.close()
        time.sleep(.5)
    raise RuntimeError(f'UF2 copied but running configuration is unverified: {last_error}')
