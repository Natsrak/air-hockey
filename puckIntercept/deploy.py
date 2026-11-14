#!/usr/bin/env python3
"""Maintain a local Jetson mirror; build locally, transfer and flash from the Jetson."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MIRROR = ROOT/'puckIntercept/jetson'
TREE = MIRROR/'rootfs'
FILES = [
    'scoreboard/scoreboard.py', 'scoreboard/README.md', 'scoreboard/requirements.txt',
    'puckIntercept/intercept.py', 'puckIntercept/predictor.py', 'puckIntercept/jetson_runtime.py',
    'puckIntercept/camera.py', 'puckIntercept/run_once.sh',
    'puckIntercept/run_continuous.sh',
    'puckIntercept/controller.py',
    'puckIntercept/processing.py', 'puckIntercept/benchmark_downsampling.py',
    'puckIntercept/RUN_ONCE.md',
    'puckIntercept/CONTINUOUS.md',
    'puckIntercept/DOWNSAMPLING.md',
    'puckIntercept/DEMO_FLASH.md',
    'puckIntercept/JETSON_LAYOUT.md',
    'puckIntercept/setup_jetson.sh',
    'puckIntercept/99-pico-gantry.rules',
    'puckIntercept/README.md', 'puckIntercept/DEPLOYMENT.md', 'gantry/home_pico.py',
    'trajectory_planning/serial_controller.py', 'trajectory_planning/units.py',
    'puckTracking/auto_calibrate.py', 'puckTracking/calibration.py',
    'puckTracking/diagnostics.py', 'puckTracking/camera_contact.py', 'puckTracking/shot_bridge.py',
    'puckTracking/rest_gantry.py','puckTracking/park_paddle.py','puckTracking/stationary_puck_test.py',
    'gantry/LIMIT_INTERRUPTS.md',
    'gantry/check_switches.py',
    'puckTracking/nano/vision.py', 'puckTracking/nano/geometry.py',
    'puckTracking/configs/rink_measurements.json', 'puckTracking/configs/dry_run.json',
]
FIRMWARE = ['gantry.ino', 'config.h', 'homing.cpp', 'homing.h', 'motion.cpp', 'motion.h',
            'trajectory.cpp', 'trajectory.h', 'homing_settings.json', 'limit_safety.h','text_demo.h']
REMOTE = 'air-hockey-intercept'


def stamp():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True)+'\n')


def stage(check_binaries=True):
    # Refresh only maintained files; runtime outputs fetched from Nano live separately.
    TREE.mkdir(parents=True, exist_ok=True)
    # pySerial is pure Python and can be staged offline for the Nano's Python 3.6.
    candidates = [ROOT/'puckTracking/.venv/bin/python', Path(sys.executable)]
    serial_source = None
    for python in candidates:
        if not python.exists():
            continue
        result = subprocess.run([str(python), '-c',
            'import pathlib, serial; print(pathlib.Path(serial.__file__).parent)'],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        if result.returncode == 0:
            serial_source = Path(result.stdout.strip())
            break
    if serial_source is None:
        raise RuntimeError('Install pySerial locally to prepare the offline Jetson bundle')
    for source in serial_source.rglob('*.py'):
        target = TREE/'vendor/serial'/source.relative_to(serial_source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    license_file = next(serial_source.parent.glob('pyserial-*.dist-info/LICENSE*'), ROOT/'puckIntercept/pyserial-LICENSE.txt')
    if not license_file.is_file():
        raise RuntimeError('Missing pySerial license for offline redistribution')
    shutil.copy2(license_file, TREE/'vendor/pyserial-LICENSE.txt')
    for relative in FILES:
        target = TREE/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/relative, target)
    settings = json.loads((ROOT/'puckTracking/configs/diagnostics.json').read_text())
    settings['camera']['backend'] = 'v4l2'
    save(TREE/'puckIntercept/jetson_camera.json', settings)
    # Keep the complete firmware source on the Nano, even when compilation is local.
    for name in FIRMWARE + ['generate_homing_config.py', 'generate_switch_check.py', 'validate_homing.py']:
        target = TREE/'gantry'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/'gantry'/name, target)
    import importlib.util
    spec=importlib.util.spec_from_file_location('prepare_demo', ROOT/'gantry/prepare_demo.py')
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    subprocess.run([sys.executable, str(TREE/'gantry/generate_homing_config.py')], check=True)
    diagnostic=TREE/'gantry/limit_switch_check'
    diagnostic.mkdir(parents=True,exist_ok=True)
    for name in ['limit_switch_check.ino','README.md']:
        shutil.copy2(ROOT/'gantry/limit_switch_check'/name,diagnostic/name)
    subprocess.run([sys.executable,str(TREE/'gantry/generate_switch_check.py'),
                    '--settings',str(TREE/'gantry/homing_settings.json'),
                    '--output',str(diagnostic/'switch_inputs_generated.h')],check=True)
    module.prepare(TREE/'corexy_pico',ROOT,TREE/'gantry')
    scoreboard = TREE/'scoreboard'
    shutil.copy2(ROOT/'scoreboard/pico_scoreboard/pico_scoreboard.ino', scoreboard/'scoreboard.ino')
    shutil.copy2(ROOT/'scoreboard/pico_scoreboard/goal_detector.h', scoreboard/'goal_detector.h')
    scoreboard_metadata = TREE/'firmware/scoreboard.build.json'
    if check_binaries and scoreboard_metadata.exists() and json.loads(scoreboard_metadata.read_text())['source_sha256'] != firmware_hashes('scoreboard'):
        raise RuntimeError('Scoreboard source changed: run build --firmware scoreboard before deploy')
    # Never deploy an old binary after staging newer source.
    metadata = TREE/'firmware/build.json'
    if check_binaries and metadata.exists():
        built = json.loads(metadata.read_text())
        if built['source_sha256'] != firmware_hashes():
            raise RuntimeError('Firmware source changed: run build before deploy')
    demo_metadata = TREE/'firmware/corexy_pico.build.json'
    if check_binaries and demo_metadata.exists() and json.loads(demo_metadata.read_text())['source_sha256'] != firmware_hashes('corexy_pico'):
        raise RuntimeError('Demo source changed: run build --firmware corexy_pico before deploy')
    write_manifest()


def firmware_hashes(firmware='gantry'):
    return {p.name: sha(p) for p in sorted((TREE/firmware).iterdir())
            if p.suffix in ('.ino', '.h', '.cpp', '.json')}


def write_manifest():
    files = {str(p.relative_to(TREE)): dict(sha256=sha(p), bytes=p.stat().st_size)
             for p in sorted(TREE.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
    save(MIRROR/'manifest.json', dict(created_utc=stamp(), remote_directory=REMOTE, files=files))


def build(cli, firmware='gantry'):
    # Build first in a private temporary tree; publish only after success.
    with tempfile.TemporaryDirectory(prefix='puck-build-') as temp:
        sketch = Path(temp)/firmware
        shutil.copytree(TREE/firmware, sketch, ignore=shutil.ignore_patterns('__pycache__'))
        output = Path(temp)/'output'
        # Use the working host Python for core build hooks. The installed Pico
        # core's bundled Python can have a broken standard-library relocation.
        python_dir = str(Path(sys.executable).resolve().parent)
        fqbn = 'rp2040:rp2040:rpipicow'
        subprocess.run([cli, 'compile', '--fqbn', fqbn,
                        '--build-property', 'runtime.tools.pqt-python3.path='+python_dir,
                        '--output-dir', str(output), str(sketch)], check=True)
        uf2 = output/(firmware+'.ino.uf2')
        if not uf2.is_file():
            raise RuntimeError('Compiler did not produce '+firmware+'.ino.uf2')
        destination = TREE/'firmware'
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copy2(uf2, destination/uf2.name)
        if firmware != 'gantry':
            save(destination/(firmware+'.build.json'), dict(built_utc=stamp(), fqbn=fqbn,
                 uf2_sha256=sha(uf2), source_sha256=firmware_hashes(firmware)))
            write_manifest()
            return
        settings = json.loads((sketch/'homing_settings.json').read_text())
        digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
        save(destination/'build.json', dict(built_utc=stamp(), fqbn='rp2040:rp2040:rpipicow',
            uf2_sha256=sha(uf2), homing_config=digest, source_sha256=firmware_hashes()))
    write_manifest()


def ssh_args(args):
    if not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.@-]*', args.host):
        raise ValueError('Use a simple user@hostname or IP')
    batch_mode = 'no' if getattr(args, 'ssh_password', False) else 'yes'
    command = ['ssh', '-o', 'BatchMode='+batch_mode, '-o', 'ConnectTimeout=10']
    if args.key:
        command += ['-i', str(args.key)]
    if args.known_hosts:
        command += ['-o', 'UserKnownHostsFile='+str(args.known_hosts)]
    return command


def remote(args, words):
    # Remote shell receives exactly one safely quoted command string.
    return subprocess.run(ssh_args(args)+[args.host, ' '.join(shlex.quote(w) for w in words)],
                          check=True, stdout=subprocess.PIPE, universal_newlines=True).stdout


def runtime(args, *words):
    return remote(args, ['python3', REMOTE+'/puckIntercept/jetson_runtime.py']+list(words))


def inventory(args):
    result = json.loads(runtime(args, 'inventory'))
    save(MIRROR/'remote_inventory.json', dict(host=args.host, checked_utc=stamp(), **result))
    return result


def deploy(args):
    stage()
    if not (TREE/('firmware/build.json' if args.firmware == 'gantry' else 'firmware/'+args.firmware+'.build.json')).is_file():
        raise RuntimeError('Run build first; deployment requires a compiled UF2')
    manifest = json.loads((MIRROR/'manifest.json').read_text())
    with tempfile.NamedTemporaryFile(mode='w') as listing:
        listing.write('\n'.join(manifest['files'])+'\n')
        listing.flush()
        subprocess.run(['rsync', '-az', '--files-from='+listing.name,
                        '-e', ' '.join(shlex.quote(w) for w in ssh_args(args)),
                        str(TREE)+'/', args.host+':'+REMOTE+'/'], check=True)
    observed = inventory(args)
    for name, details in manifest['files'].items():
        if observed['files'].get(name, {}).get('sha256') != details['sha256']:
            raise RuntimeError('Remote checksum mismatch: '+name)
    receipt = dict(host=args.host, deployed_utc=stamp(), remote_directory=REMOTE, files=manifest['files'])
    save(MIRROR/'last_deployment.json', receipt)
    print('Transferred and checksum-verified {} files in ~/{}'.format(len(manifest['files']), REMOTE))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['stage', 'build', 'deploy', 'setup', 'inspect', 'flash', 'verify', 'fetch'])
    parser.add_argument('--host', default='jetson@192.168.55.1')
    parser.add_argument('--key', type=Path)
    parser.add_argument('--known-hosts', type=Path)
    parser.add_argument('--ssh-password', action='store_true',
                        help='Allow SSH password prompts instead of requiring key-based login')
    parser.add_argument('--arduino-cli', default=shutil.which('arduino-cli') or
                        '/Applications/Arduino IDE.app/Contents/Resources/app/lib/backend/resources/arduino-cli')
    parser.add_argument('--port', default='auto')
    parser.add_argument('--firmware', choices=['gantry', 'corexy_pico', 'scoreboard'], default='gantry')
    parser.add_argument('--motor-power-off', action='store_true', help='Confirm motor supply is OFF before flash')
    args = parser.parse_args()
    if args.action == 'stage':
        stage()
    elif args.action == 'build':
        # Remove no files: stage refuses stale binaries; build explicitly refreshes sources first.
        old = TREE/('firmware/build.json' if args.firmware == 'gantry' else 'firmware/'+args.firmware+'.build.json')
        backup = old.read_text() if old.exists() else None
        if old.exists():
            old.unlink()
        try:
            stage(check_binaries=False)
            build(args.arduino_cli, args.firmware)
        except BaseException:
            if backup is not None:
                old.write_text(backup)
            raise
    elif args.action == 'deploy':
        deploy(args)
    elif args.action == 'setup':
        print(remote(args, ['bash', REMOTE+'/puckIntercept/setup_jetson.sh']))
    elif args.action == 'inspect':
        print(json.dumps(inventory(args), indent=2))
        print(runtime(args, 'inspect', '--port', args.port, '--firmware', args.firmware))
    elif args.action == 'verify':
        print(runtime(args, 'verify', '--port', args.port, '--firmware', args.firmware))
    elif args.action == 'flash':
        if not args.motor_power_off:
            parser.error('Flash requires --motor-power-off: gantry/MOTOR_PULLDOWNS.md requires motor power OFF')
        # Refuse to flash an unverified deployment or overwrite newer remote work.
        receipt = json.loads((MIRROR/'last_deployment.json').read_text())
        if receipt['host'] != args.host:
            raise ValueError('Deploy to this host before flashing')
        observed = inventory(args)
        for name, details in receipt['files'].items():
            if observed['files'].get(name, {}).get('sha256') != details['sha256']:
                raise RuntimeError('Remote source differs from deployment: '+name)
        report = runtime(args, 'flash', '--port', args.port, '--firmware', args.firmware, '--motor-power-off')
        print(report)
        save(MIRROR/'last_flash.json', dict(host=args.host, verified_utc=stamp(), report=json.loads(report)))
    else:
        destination = MIRROR/'fetched'
        destination.mkdir(parents=True, exist_ok=True)
        # Include runtime calibration and flash receipts, exclude maintained source.
        subprocess.run(['rsync', '-az', '-e', ' '.join(shlex.quote(w) for w in ssh_args(args)),
                        '--include=*/', '--include=last_calibration.json', '--include=flash_receipt.json',
                        '--include=benchmark_downsampling.json',
                        '--exclude=*', args.host+':'+REMOTE+'/', str(destination)+'/'], check=True)
        inventory(args)
    print('Local Jetson mirror:', MIRROR)


if __name__ == '__main__':
    main()
