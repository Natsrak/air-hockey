"""Sync the portable runtime to a Jetson and optionally build and flash from there."""
import argparse
from pathlib import Path
import re
import shlex
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jetson', help='SSH host or user@host')
    parser.add_argument('--directory', default='refactor', help='Remote path relative to the SSH home')
    parser.add_argument('--flash', action='store_true')
    parser.add_argument('--motor-power-off', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.@-]*', args.jetson):
        parser.error('Jetson must be an SSH host alias, hostname, or user@host')
    if not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_./-]*', args.directory) or '..' in Path(args.directory).parts:
        parser.error('Directory must be a simple relative path inside the remote home')
    if args.flash and not args.motor_power_off:
        parser.error('--flash requires --motor-power-off')
    source = Path(__file__).resolve().parent
    if args.flash:
        subprocess.run([sys.executable, str(source / 'refactor-movement/movement.py'), 'build'],
                       check=True)
    subprocess.run([
        'rsync', '-az', '--exclude=__pycache__/', '--exclude=build/', '--exclude=*.npz',
        '--exclude=*.jsonl', str(source) + '/', args.jetson + ':' + args.directory.rstrip('/') + '/',
    ], check=True)
    if args.flash:
        binary = 'refactor-movement/build/gantry.ino.uf2'
        subprocess.run(['rsync', '-az', str(source / binary),
                        args.jetson + ':' + args.directory.rstrip('/') + '/gantry.ino.uf2'], check=True)
        command = 'cd {} && python3 refactor-movement/movement.py flash --motor-power-off --uf2 gantry.ino.uf2'.format(
            shlex.quote(args.directory)
        )
        subprocess.run(['ssh', args.jetson, command], check=True)


if __name__ == '__main__':
    main()
