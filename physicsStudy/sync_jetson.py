"""Deploy only maintained source files; fetch Jetson run data to one local folder."""
import argparse
from pathlib import Path
import shlex
import csv
import json
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
# The Jetson only records. Review/processing/analysis tools stay on the Mac.
FILES = ['physicsStudy/record_study.py', 'puckTracking/configs/dry_run.json']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['deploy', 'fetch', 'prune'])
    parser.add_argument('--run', help='Recording folder name for prune (not a full path)')
    parser.add_argument('--host', default='jetson@192.168.55.1')
    parser.add_argument('--key', type=Path)
    parser.add_argument('--known-hosts', type=Path)
    args = parser.parse_args()
    if args.host.startswith('-') or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789@.-_' for c in args.host):
        parser.error('Use a simple SSH hostname/IP, optionally prefixed with user@')
    ssh = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10']
    if args.key:
        ssh += ['-i', str(args.key)]
    if args.known_hosts:
        ssh += ['-o', 'UserKnownHostsFile='+str(args.known_hosts)]
    command = ['rsync', '-az', '-e', ' '.join(shlex.quote(s) for s in ssh)]
    if args.action == 'deploy':
        for name in FILES:
            if not (ROOT/name).is_file():
                raise ValueError('Missing deployment source: '+name)
        with tempfile.NamedTemporaryFile(mode='w') as manifest:
            manifest.write('\n'.join(FILES)+'\n')
            manifest.flush()
            subprocess.run(command+['--files-from='+manifest.name, str(ROOT)+'/', args.host+':air-hockey-study/'], check=True)
        print('Deployed recorder and puck-radius config to ~/air-hockey-study; processing stays on the Mac.')
    elif args.action == 'prune':
        if not args.run or not re.fullmatch(r'[A-Za-z0-9_-]+', args.run):
            parser.error('prune requires --run RECORDING_FOLDER_NAME')
        run = ROOT/'physicsStudy/runs/jetson'/args.run
        saved = json.loads((run/'trials.json').read_text())
        name = saved.get('name')
        if not name or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', name):
            raise ValueError('Save a named reviewed result before pruning')
        if saved.get('pending_start_frame') is not None or not any(t['result']['status'] == 'accepted' for t in saved['ranges']):
            raise ValueError('Finish trial review before pruning')
        if not (run/'positions.csv').is_file():
            raise ValueError('Extract positions before pruning')
        for suffix in ('.csv', '.png'):
            if not (ROOT/'physicsStudy/results'/(name+suffix)).is_file():
                raise ValueError('Missing saved result: '+name+suffix)
        with (ROOT/'physicsStudy/results'/(name+'.csv')).open() as f:
            if len(list(csv.DictReader(f))) != len(saved['ranges']):
                raise ValueError('Export does not match saved trial count')
        # Delete only this recording's large raw video; retain all numerical data.
        code = "from pathlib import Path\np = Path.home()/'air-hockey-study/physicsStudy/runs'/"+repr(args.run)+"/'frames.mjpg'\nif p.exists():\n print('Jetson video bytes removed:', p.stat().st_size)\n p.unlink()\n"
        subprocess.run(ssh+[args.host, 'python3', '-c', shlex.quote(code)], check=True)
        video = run/'frames.mjpg'
        if video.exists():
            size = video.stat().st_size
            video.unlink()
            print('Mac video bytes removed:', size)
        print('Kept PNG/CSV, positions, timestamps, calibration, metadata and trial markers. Video playback/retracking is no longer available.')
    else:
        destination = ROOT/'physicsStudy/runs/jetson'
        destination.mkdir(parents=True, exist_ok=True)
        subprocess.run(command+['--ignore-existing', args.host+':air-hockey-study/physicsStudy/runs/', str(destination)+'/'], check=True)
        print('Fetched run data:', destination)


if __name__ == '__main__':
    main()
