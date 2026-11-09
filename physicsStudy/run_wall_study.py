"""One Mac command: Jetson capture -> fetch -> track -> review -> plot -> optional prune."""
import argparse
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import sys
from review_trials import WALLS, RESULTS, choose_name, find_plot_python
from contact_analysis import CORNERS

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
TASK_KEY = Path('/private/tmp/physicsStudy_jetson_20261108')
TASK_HOSTS = Path('/private/tmp/physicsStudy_known_hosts')


def saved_folder(output):
    paths = [line[len('Saved: '):].strip() for line in output.splitlines() if line.startswith('Saved: ')]
    if not paths:
        raise ValueError('Recorder did not report a Saved folder; no data will be deleted')
    name = Path(paths[-1]).name
    if not re.fullmatch(r'[A-Za-z0-9_-]+', name):
        raise ValueError('Invalid recording folder reported by recorder')
    return name


def run_script(filename, *arguments):
    subprocess.run([sys.executable, str(HERE/filename), *map(str, arguments)], cwd=str(ROOT), check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collision', choices=['wall', 'paddle', 'corner'])
    parser.add_argument('--paddle-mode', choices=['stationary', 'moving'])
    parser.add_argument('--paddle-radius-mm', type=float)
    parser.add_argument('--corner', choices=CORNERS)
    parser.add_argument('--normal', nargs=2, type=float, metavar=('NX', 'NY'))
    parser.add_argument('--corner-margin-mm', type=float)
    parser.add_argument('--puck-size-filter', action='store_true', help='Automatic for paddle studies; optional for other studies')
    parser.add_argument('--wall', choices=list(WALLS), help='Prompted when omitted')
    parser.add_argument('--name', help='Custom output basename; otherwise propose the next trialN_wall')
    parser.add_argument('--seconds', type=int, default=10)
    parser.add_argument('--air-state', choices=['on', 'off', 'unknown'], default='on')
    parser.add_argument('--host', default='jetson@192.168.55.1')
    parser.add_argument('--key', type=Path, default=TASK_KEY if TASK_KEY.exists() else None)
    parser.add_argument('--known-hosts', type=Path, default=TASK_HOSTS if TASK_HOSTS.exists() else None)
    parser.add_argument('--plot-python', help='Verified automatically when omitted')
    parser.add_argument('--run', help='Resume an existing recording folder instead of recording again')
    parser.add_argument('--prune', action='store_true', help='Delete video after successful review/export without an additional prompt')
    parser.add_argument('--keep-video', action='store_true', help='Retain video without prompting')
    parser.add_argument('--dry-run', action='store_true', help='Describe the workflow without SSH, capture or GUI')
    args = parser.parse_args()
    if args.seconds <= 0 or (args.prune and args.keep_video):
        parser.error('seconds must be positive; choose at most one of --prune and --keep-video')
    if args.run and not re.fullmatch(r'[A-Za-z0-9_-]+', args.run):
        parser.error('--run is the folder name, not a full path')
    if not re.fullmatch(r'[A-Za-z0-9@._-]+', args.host) or args.host.startswith('-'):
        parser.error('Invalid SSH host')
    existing = ROOT/'physicsStudy/runs/jetson'/args.run if args.run else None
    saved = json.loads((existing/'trials.json').read_text()) if existing and (existing/'trials.json').exists() else {}
    old = saved.get('analysis', {'collision': 'wall'})
    collision = args.collision or (old['collision'] if saved else None)
    if collision is None:
        collision = 'wall' if args.wall or args.dry_run else input('Collision [wall/paddle/corner] (wall): ').strip() or 'wall'
    if collision not in ('wall', 'paddle', 'corner'):
        parser.error('Choose wall, paddle or corner')
    options = ['--collision', collision]
    settings = dict(collision=collision)
    if collision == 'wall':
        args.wall = args.wall or saved.get('wall') or (input('Wall [top/bottom/left/right] (top): ').strip() if not args.dry_run else 'top') or 'top'
        if args.wall not in WALLS:
            parser.error('Choose top, bottom, left or right')
        if saved.get('ranges') and args.wall != saved.get('wall', 'top'):
            parser.error('Existing marked set belongs to another wall')
        label = args.wall
        options += ['--wall', args.wall]
    elif collision == 'paddle':
        mode = args.paddle_mode or old.get('paddle_mode', 'stationary')
        default_radius = json.loads((HERE.parent/'puckTracking/configs/dry_run.json').read_text())['paddle_radius_mm']
        radius = args.paddle_radius_mm if args.paddle_radius_mm is not None else old.get('paddle_radius_mm', default_radius)
        if not math.isfinite(radius) or radius <= 0:
            parser.error('Paddle radius must be positive and finite')
        settings.update(paddle_mode=mode, paddle_radius_mm=radius)
        options += ['--paddle-mode', mode, '--paddle-radius-mm', str(radius)]
        label = 'paddle'
    else:
        corner = args.corner or old.get('corner') or (input('Corner [top-left/top-right/bottom-left/bottom-right] (top-left): ').strip() if not args.dry_run else 'top-left') or 'top-left'
        if corner not in CORNERS:
            parser.error('Choose a named corner')
        normal = args.normal if args.normal is not None else old.get('normal')
        margin = args.corner_margin_mm if args.corner_margin_mm is not None else old.get('corner_margin_mm', 120)
        if not math.isfinite(margin) or margin <= 0 or (normal is not None and (not all(math.isfinite(n) for n in normal) or not any(normal))):
            parser.error('Corner margin and optional normal must be finite and nonzero')
        settings.update(corner=corner, normal=normal, corner_margin_mm=margin)
        options += ['--corner', corner, '--corner-margin-mm', str(margin)]
        if normal is not None:
            options += ['--normal', *map(str, normal)]
        label = 'corner_'+corner.replace('-', '_')
    if saved.get('ranges') and settings != old:
        parser.error('Existing marked set uses different collision geometry')
    if args.normal is not None and collision != 'corner':
        parser.error('--normal is only for a known single corner contact')
    size_filter = collision == 'paddle' or args.puck_size_filter
    suggested = choose_name(RESULTS, label, args.name, saved.get('name'))
    if args.name is None and not args.dry_run:
        suggested = input('Output name [{}]: '.format(suggested)).strip() or suggested
    args.name = choose_name(RESULTS, label, suggested, saved.get('name'))
    print('Collision: {} ({}) | output: {}.png / {}.csv | {} seconds | air {}'.format(collision, label, args.name, args.name, args.seconds, args.air_state), flush=True)
    if args.dry_run:
        print('Deploy recorder only -> wait for Enter -> record (or resume) -> fetch -> full-resolution Mac processing -> Space-marked review -> named PNG/CSV -> prune prompt (or selected flag).')
        return
    # Validate both Mac environments before spending time or disk space on capture.
    subprocess.run([sys.executable, '-c', 'import cv2, numpy'], check=True)
    args.plot_python = find_plot_python(args.plot_python)
    print('Plotting Python:', args.plot_python, flush=True)
    sync = ['--host', args.host]
    ssh = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10']
    if args.key:
        if not args.key.is_file():
            parser.error('SSH key does not exist: '+str(args.key))
        sync += ['--key', str(args.key)]
        ssh += ['-i', str(args.key)]
    if args.known_hosts:
        sync += ['--known-hosts', str(args.known_hosts)]
        ssh += ['-o', 'UserKnownHostsFile='+str(args.known_hosts)]
    if not args.run:
        run_script('sync_jetson.py', 'deploy', *sync)
        input('Clear the blue dots for calibration. Press Enter when ready to start capture: ')
        command = ['python3', 'physicsStudy/record_study.py', '--seconds', str(args.seconds),
                   '--air-state', args.air_state, '--notes', args.name+' '+label+' trials']
        remote = 'cd ~/air-hockey-study && '+ ' '.join(shlex.quote(item) for item in command)
        print('Starting camera; allow about two seconds for startup, then perform your trials.', flush=True)
        output = []
        with subprocess.Popen(ssh+[args.host, remote], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              universal_newlines=True, bufsize=1) as process:
            for line in process.stdout:
                print(line, end='', flush=True)
                output.append(line)
            if process.wait() != 0:
                raise RuntimeError('Capture failed. Any partial data remains on the Jetson; nothing was pruned.')
        args.run = saved_folder(''.join(output))
    run_script('sync_jetson.py', 'fetch', *sync)
    run = ROOT/'physicsStudy/runs/jetson'/args.run
    if not (run/'frames.mjpg').is_file():
        raise ValueError('Video is absent/already pruned; use review_trials.py --plot-only for a saved result')
    metadata = json.loads((run/'metadata.json').read_text())
    if metadata.get('status') != 'completed':
        raise ValueError('Recording did not complete. Inspect metadata.json before processing partial capture.')
    if not (run/'positions.csv').exists() or (size_filter and not metadata.get('puck_size_filter')):
        processing = ['--puck-size-filter'] if size_filter else []
        run_script('process_study.py', run, *processing)
    print('Review: p play/pause; n/b step; SPACE start/end; u undo; q save and plot.', flush=True)
    if collision == 'paddle':
        print('Click the physical paddle center during the trial; impact detection is automatic. i overrides impact.', flush=True)
    if collision == 'corner':
        print('Corner mode: velocity/energy change; restitution only with an independently known contact normal.', flush=True)
    run_script('review_trials.py', run, *options, '--name', args.name, '--plot-python', args.plot_python)
    print('Results:', RESULTS/(args.name+'.png'), RESULTS/(args.name+'.csv'), sep='\n')
    if sys.platform == 'darwin':
        subprocess.run(['open', str(RESULTS/(args.name+'.png'))], check=False)
    reviewed = json.loads((run/'trials.json').read_text())
    complete = reviewed.get('pending_start_frame') is None and any(t['result']['status'] == 'accepted' for t in reviewed['ranges'])
    if not complete:
        print('No finished accepted set: video retained. Resume with --run '+args.run)
        return
    prune = args.prune
    if not args.prune and not args.keep_video:
        prune = input('Plot/CSV saved. Delete this raw video from Mac AND Jetson? [y/N]: ').strip().lower() in ('y', 'yes')
    if prune:
        run_script('sync_jetson.py', 'prune', '--run', args.run, *sync)
    else:
        print('Video retained. Resume with --run '+args.run)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nStopped; no automatic cleanup. Retained data can be resumed.')
        raise SystemExit(130)
    except (ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print('Stopped:', error, file=sys.stderr)
        raise SystemExit(1)
