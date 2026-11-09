"""Delete one entire trial set from Mac and Jetson. Preview first; confirm by name."""
import argparse
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def valid_name(value):
    return bool(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', value))


def cleanup_plan(root, name, run_id=None):
    if not valid_name(name):
        raise ValueError('Use the full result name, e.g. trial7_right; no paths or wildcard characters')
    base = root/'physicsStudy/runs/jetson'
    if run_id is None:
        matches = []
        for run in base.iterdir() if base.exists() else []:
            if not run.is_dir() or run.is_symlink():
                continue
            marked = run/'trials.json'
            metadata = run/'metadata.json'
            if marked.exists():
                identity = json.loads(marked.read_text()).get('name')
            elif metadata.exists():
                notes = json.loads(metadata.read_text()).get('notes', '').split()
                identity = notes[0] if notes else None
            else:
                identity = None
            if identity == name:
                matches.append(run.name)
        if len(matches) != 1:
            raise ValueError('Found {} matching recordings. Specify --run EXACT_FOLDER_NAME, or fetch the recording first.'.format(len(matches)))
        run_id = matches[0]
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', run_id):
        raise ValueError('--run must be a folder name, not a path')
    run = base/run_id
    if run.is_symlink():
        raise ValueError('Refusing to remove a symlinked recording folder')
    if (run/'trials.json').exists():
        known = json.loads((run/'trials.json').read_text()).get('name')
        if known is not None and known != name:
            raise ValueError('Recording belongs to '+known+', not '+name)
    outputs = []
    for directory in (root/'physicsStudy/results', root/'physicsStudy/examples'):
        if directory.exists():
            outputs.extend(p for p in directory.iterdir() if p.stem == name and (p.is_file() or p.is_symlink()))
    return run, sorted(outputs)


def remove_local(run, outputs):
    if run.is_symlink():
        raise ValueError('Refusing to remove a symlinked recording folder')
    if run.exists():
        shutil.rmtree(str(run))
    for path in outputs:
        if path.exists() or path.is_symlink():
            path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', help='Exact result name, e.g. trial7_right')
    parser.add_argument('--run', help='Exact recording folder if automatic lookup is unavailable/ambiguous')
    parser.add_argument('--dry-run', action='store_true', help='List planned deletion without SSH or deletion')
    parser.add_argument('--yes', action='store_true', help='Explicitly authorize deletion without the name-confirmation prompt')
    parser.add_argument('--host', default='jetson@192.168.55.1')
    parser.add_argument('--key', type=Path, default=Path('/private/tmp/physicsStudy_jetson_20261108') if Path('/private/tmp/physicsStudy_jetson_20261108').exists() else None)
    parser.add_argument('--known-hosts', type=Path, default=Path('/private/tmp/physicsStudy_known_hosts') if Path('/private/tmp/physicsStudy_known_hosts').exists() else None)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9@._-]+', args.host) or args.host.startswith('-'):
        parser.error('Invalid SSH host')
    run, outputs = cleanup_plan(ROOT, args.name, args.run)
    print('ENTIRE TRIAL DELETION — cannot be undone by this command:')
    print('Mac recording folder:', run)
    print('Jetson recording folder: ~/air-hockey-study/physicsStudy/runs/'+run.name)
    for output in outputs:
        print('Mac named result/example:', output)
    print('Includes raw video, positions, calibration, timestamps, metadata, review markers and named PNG/CSV/example copies. Other trials and source code remain.')
    if args.dry_run:
        print('Preview only: nothing deleted; no SSH connection made.')
        return
    if not args.yes and input('Type {} to delete this entire set, or Enter to cancel: '.format(args.name)).strip() != args.name:
        print('Cancelled; nothing deleted.')
        return
    ssh = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10']
    if args.key:
        ssh += ['-i', str(args.key)]
    if args.known_hosts:
        ssh += ['-o', 'UserKnownHostsFile='+str(args.known_hosts)]
    code = "from pathlib import Path\nimport shutil\np = Path.home()/'air-hockey-study/physicsStudy/runs'/"+repr(run.name)+"\nif p.is_symlink():\n raise ValueError('Refusing symlinked recording folder')\nif p.exists():\n shutil.rmtree(str(p))\n print('Removed Jetson recording:', p)\nelse:\n print('Jetson recording already absent:', p)\n"
    # If SSH fails, retain all Mac data so the user can retry safely.
    subprocess.run(ssh+[args.host, 'python3', '-c', shlex.quote(code)], check=True)
    remove_local(run, outputs)
    print('Deleted entire set:', args.name)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print('Cleanup stopped:', error, file=sys.stderr)
        raise SystemExit(1)
