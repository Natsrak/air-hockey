"""Jetson-side RP2040 UF2 upload and CONFIG verification."""
from contextlib import contextmanager
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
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


@contextmanager
def sudo_bootsel_mount(device):
    if not shutil.which('sudo'):
        raise RuntimeError('UDisks denied the BOOTSEL mount and sudo is unavailable')
    path = Path(tempfile.mkdtemp(prefix='pico-bootsel-', dir='/tmp'))
    options = f'uid={os.getuid()},gid={os.getgid()},nodev,nosuid,noexec'
    try:
        print(f'UDisks denied the mount. Requesting sudo to mount {device}.', flush=True)
        result = subprocess.run(['sudo', 'mount', '-t', 'vfat', '-o', options, '--', device, str(path)])
        if result.returncode:
            raise RuntimeError(f'Could not mount Pico BOOTSEL volume {device} with sudo')
        yield path
    finally:
        if os.path.ismount(path):
            subprocess.run(['sudo', 'umount', '--', str(path)], check=False)
        try:
            path.rmdir()
        except OSError:
            print(f'Could not remove temporary BOOTSEL mount directory {path}', flush=True)


@contextmanager
def bootsel_mount(expected_location=None):
    devices = bootsel_devices()
    if len(devices) > 1:
        raise RuntimeError('Multiple RPI-RP2 volumes; connect only the intended Pico before flashing')
    if not devices:
        yield None
        return
    device = devices[0]
    if expected_location is not None and pico_usb_location(device['path'], 'block') != expected_location:
        raise RuntimeError('BOOTSEL drive changed USB location before mounting')
    if not device.get('mountpoint'):
        if not shutil.which('udisksctl'):
            raise RuntimeError('BOOTSEL volume is unmounted; install udisks2 or mount RPI-RP2, then retry')
        result = subprocess.run(['udisksctl', 'mount', '--block-device', device['path'], '--no-user-interaction'],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        if result.returncode:
            if 'NotAuthorized' in result.stderr:
                with sudo_bootsel_mount(device['path']) as path:
                    yield verify_bootsel_volume(path)
                return
            raise RuntimeError('Cannot mount Pico BOOTSEL volume: '+result.stderr.strip())
        devices = bootsel_devices()
        if len(devices) != 1 or devices[0]['path'] != device['path']:
            raise RuntimeError('Pico BOOTSEL volume disappeared before upload')
        device = devices[0]
    if not device.get('mountpoint'):
        raise RuntimeError('Mount RPI-RP2 with write access, then retry')
    yield verify_bootsel_volume(Path(device['mountpoint']))


def verify_bootsel_volume(path):
    info = path/'INFO_UF2.TXT'
    try:
        identity = info.read_text() if info.is_file() else ''
    except OSError as error:
        raise RuntimeError(f'Cannot read BOOTSEL identity at {info}: {error}') from error
    if 'RPI-RP2' not in identity:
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


def pico_usb_location(device, device_class):
    """Identify the Linux USB connection even if BOOTSEL uses a different serial."""
    name = Path(device).resolve().name
    entry = (Path('/sys/class') / device_class / name).resolve()
    for parent in (entry, *entry.parents):
        vendor = parent / 'idVendor'
        if vendor.is_file():
            return parent if vendor.read_text().strip() == '2e8a' else None
    return None


def flash(binary, settings, digest, connect, configuration):
    import serial
    from serial.tools import list_ports

    payload = checked_binary(binary)

    def pico_ports():
        return [port for port in list_ports.comports() if port.vid == 0x2e8a]

    requested = settings['port']
    candidates = [port for port in pico_ports()
                  if Path(port.device).resolve() == Path(settings['port']).resolve()]
    volumes = bootsel_devices()
    usb_location = serial_number = None
    if len(candidates) == 1:
        pico = candidates[0]
        serial_number = pico.serial_number
        if not serial_number:
            raise RuntimeError('Pico USB serial number is required to verify the same board after flashing')
        if volumes:
            raise RuntimeError('Disconnect any other Pico already in BOOTSEL before flashing')
        print(f'Requesting BOOTSEL on {pico.device}', flush=True)
        with serial.Serial(pico.device, 1200, timeout=.1) as connection:
            connection.dtr = False
    elif requested == 'auto' and not pico_ports() and len(volumes) == 1:
        boot_device = volumes[0]['path']
        usb_location = pico_usb_location(boot_device, 'block')
        if usb_location is None:
            raise RuntimeError('Could not identify the BOOTSEL drive as a Pico USB device')
        print(f'Pico already in BOOTSEL on {boot_device}. Continuing the flash.', flush=True)
    elif requested == 'auto':
        raise RuntimeError('Expected one Pico serial port or one Pico BOOTSEL drive. Disconnect other Picos.')
    else:
        raise RuntimeError('Configured movement port must identify one enumerated Raspberry Pi Pico')

    deadline = time.monotonic() + 15
    upload_error = None
    while time.monotonic() < deadline:
        with bootsel_mount(usb_location) as volume:
            if volume is not None:
                print(f'Writing UF2 to {volume}', flush=True)
                try:
                    with (volume / 'gantry.uf2').open('wb') as output:
                        output.write(payload)
                        output.flush()
                        os.fsync(output.fileno())
                except OSError as error:
                    if error.errno not in (errno.EIO, errno.ENODEV, errno.ENXIO):
                        raise
                    # The boot ROM can drop the volume before Linux finishes
                    # flushing it. Only a verified running CONFIG is success.
                    upload_error = str(error)
                    print(f'USB write or flush ended with {error}. Checking the rebooted Pico.',
                          flush=True)
                break
        time.sleep(.25)
    else:
        raise RuntimeError('Pico did not enter BOOTSEL after the 1200-baud touch')

    deadline = time.monotonic() + 25
    if upload_error is None:
        print('UF2 write finished. Waiting for the Pico to reboot.', flush=True)
    last_error = 'Pico did not re-enumerate'
    while time.monotonic() < deadline:
        matches = [
            port for port in pico_ports()
            if (port.serial_number == serial_number if serial_number else
                pico_usb_location(port.device, 'tty') == usb_location)
        ]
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
    if upload_error is not None:
        raise RuntimeError(f'UF2 write or flush reported {upload_error}; running configuration '
                           f'could not be verified: {last_error}')
    raise RuntimeError(f'UF2 copied but running configuration is unverified: {last_error}')
