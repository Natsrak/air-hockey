"""Review recorded wall, paddle or corner contacts; SPACE brackets each hand-free trial."""
import argparse
import csv
import json
import re
import shutil
from pathlib import Path
import subprocess
import sys
import numpy as np
from study_analysis import analyze, fit_motion, tangential_metrics
from contact_analysis import measure_contact, CORNERS

RESULTS = Path(__file__).resolve().parent/'results'
WALLS = {'top': ('x_min', 'vx', -1, '-vx', '+vx'),
         'bottom': ('x_max', 'vx', 1, '+vx', '-vx'),
         'left': ('y_min', 'vy', -1, '-vy', '+vy'),
         'right': ('y_max', 'vy', 1, '+vy', '-vy')}


def find_plot_python(requested=None):
    """Select a verified plotting interpreter independently of terminal PATH/Conda."""
    candidates = ([requested] if requested else
                  [sys.executable, '/usr/local/bin/python3', '/opt/homebrew/bin/python3', shutil.which('python3')])
    seen = set()
    for candidate in candidates:
        if not candidate:
            continue
        executable = shutil.which(str(candidate))
        if not executable or executable in seen:
            continue
        seen.add(executable)
        check = subprocess.run([executable, '-c', 'import numpy, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot'],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if check.returncode == 0:
            return executable
    raise ValueError('No working NumPy/Matplotlib Python found. Supply --plot-python /absolute/path/to/python3; capture has not started.')


def choose_name(directory, wall, explicit=None, previous=None):
    name = explicit or previous
    if name is None:
        numbers = [int(match.group(1)) for path in directory.glob('trial*_*.*')
                   for match in [re.match(r'^trial(\d+)_', path.name)] if match]
        name = 'trial{}_{}'.format(max(numbers, default=0)+1, wall)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', name):
        raise ValueError('Use a short name containing letters, digits, underscores or hyphens')
    if name != previous and any((directory/(name+suffix)).exists() for suffix in ('.png', '.csv')):
        raise ValueError('Result name already exists: '+name)
    return name


def measure_trial(rows, start_frame, end_frame, metadata, window_ms=70, wall='top'):
    selected = [row for row in rows if start_frame <= int(row['frame']) <= end_frame]
    groups, current, previous = [], [], None
    for row in selected:
        now = float(row['t_s'])
        valid = row['status'] == 'ok' and row['x_mm'] and row['y_mm']
        if current and (not valid or previous is None or row['segment'] != previous['segment'] or now-float(previous['t_s']) > .05):
            groups.append(np.asarray(current))
            current = []
        if valid:
            current.append([now, float(row['x_mm'])/1000, float(row['y_mm'])/1000])
        previous = row
    if current:
        groups.append(np.asarray(current))
    events, _, _ = analyze(groups, metadata['table_width_mm']/1000,
                          metadata['table_length_mm']/1000, metadata['puck_radius_mm']/1000,
                          window=window_ms/1000)
    if len(events) != 1:
        return dict(status='rejected', reason='Expected one clean wall bounce; found {}. Adjust the marked interval.'.format(len(events)))
    event = events[0]
    expected, component, sign, _, _ = WALLS[wall]
    vin, vout = event[component+'_in_m_s'], event[component+'_out_m_s']
    if event['wall'] != expected or sign*vin <= 0 or -sign*vout <= 0:
        return dict(status='rejected', reason='Expected a bounce from the '+wall+' wall; check wall choice and marked interval.')
    event.pop('trial', None)
    event.pop('group', None)
    result = dict(status='accepted', incoming_normal_m_s=sign*vin,
                  outgoing_normal_m_s=-sign*vout, **event)
    if wall == 'top':  # Retain compatibility with the first top-wall data set.
        result.update(incoming_minus_vx_m_s=-vin, outgoing_plus_vx_m_s=vout)
    return result


def add_saved_tangential_metrics(ranges, wall, analysis):
    """Old exports can derive k from stored vectors without needing deleted video."""
    if analysis.get('collision', 'wall') != 'wall':
        return
    tangent = 'vy' if WALLS[wall][1] == 'vx' else 'vx'
    for trial in ranges:
        result = trial['result']
        if result.get('status') == 'accepted' and 'tangential_coefficient_status' not in result:
            result.update(tangential_metrics(result[tangent+'_in_m_s'], result[tangent+'_out_m_s']))
            result['tangential_axis'] = tangent[-1]


def save_trials(run, ranges, pending, window_ms, name=None, wall='top', analysis=None, paddle_centers=None, pending_impact=None):
    previous_data = json.loads((run/'trials.json').read_text()) if (run/'trials.json').exists() else {}
    previous = previous_data.get('name')
    analysis = analysis if analysis is not None else previous_data.get('analysis', {'collision': 'wall'})
    paddle_centers = paddle_centers if paddle_centers is not None else previous_data.get('paddle_centers', {})
    add_saved_tangential_metrics(ranges, wall, analysis)
    RESULTS.mkdir(parents=True, exist_ok=True)
    name = choose_name(RESULTS, wall, name, previous)
    (run/'trials.json').write_text(json.dumps(dict(name=name, wall=wall, ranges=ranges, pending_start_frame=pending, window_ms=window_ms, analysis=analysis, paddle_centers=paddle_centers, pending_impact_frame=pending_impact), indent=2)+'\n')
    keys = ['trial', 'start_frame', 'end_frame', 'status', 'reason', 'wall',
            'incoming_normal_m_s', 'outgoing_normal_m_s', 'normal_restitution',
            'incoming_tangential_m_s', 'outgoing_tangential_m_s', 'tangential_coefficient',
            'tangential_coefficient_fit_se', 'tangential_coefficient_status', 'tangential_velocity_change_m_s',
            'translational_energy_loss_fraction', 'vx_in_m_s', 'vy_in_m_s',
            'vx_out_m_s', 'vy_out_m_s', 't_s', 'incoming_rmse_mm', 'outgoing_rmse_mm',
            'incoming_samples', 'outgoing_samples', 'restitution_fit_se', 'candidate_split_s',
            'incoming_start_s', 'incoming_end_s', 'outgoing_start_s', 'outgoing_end_s']
    keys += sorted({key for trial in ranges for key in trial['result']} - set(keys))
    with (RESULTS/(name+'.csv')).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        writer.writeheader()
        for i, trial in enumerate(ranges, 1):
            result = dict(trial['result'])
            if result.get('status') == 'accepted' and 'incoming_minus_vx_m_s' in result and 'incoming_normal_m_s' not in result:
                result.update(incoming_normal_m_s=result['incoming_minus_vx_m_s'], outgoing_normal_m_s=result['outgoing_plus_vx_m_s'])
            writer.writerow(dict(trial=i, start_frame=trial['start_frame'], end_frame=trial['end_frame'], **result))
    return name


def plot_trials(run, name=None, wall=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    saved = json.loads((run/'trials.json').read_text())
    wall = wall or saved.get('wall', 'top')
    if wall != saved.get('wall', 'top') and saved['ranges']:
        raise ValueError('Saved trials use a different wall; do not relabel existing measurements')
    name = save_trials(run, saved['ranges'], saved.get('pending_start_frame'), saved['window_ms'], name, wall, pending_impact=saved.get('pending_impact_frame'))
    settings = saved.get('analysis', {'collision': 'wall'})
    combined_corner = settings['collision'] == 'corner' and settings.get('normal') is None
    trials = [(i, trial['result']) for i, trial in enumerate(saved['ranges'], 1) if trial['result']['status'] == 'accepted']
    synthetic = (run/'metadata.json').exists() and json.loads((run/'metadata.json').read_text()).get('synthetic', False)
    if settings['collision'] == 'wall':
        fig, axes = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
        ax = axes[0]
    else:
        fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
        axes = None
    if trials:
        x = np.array([trial['speed_in_m_s'] if combined_corner else trial.get('incoming_normal_m_s', trial.get('incoming_minus_vx_m_s')) for _, trial in trials])
        y = np.array([trial['speed_out_m_s'] if combined_corner else trial.get('outgoing_normal_m_s', trial.get('outgoing_plus_vx_m_s')) for _, trial in trials])
        limit = max(float(max(x)), float(max(y)))*1.15
        ax.plot([0, limit], [0, limit], '--', color='gray', label='Equal speeds' if combined_corner else 'No normal velocity loss: e = 1')
        ax.scatter(x, y, s=45, zorder=3)
        for (number, _), a, b in zip(trials, x, y):
            ax.annotate(str(number), (a, b), xytext=(5, 5), textcoords='offset points')
        if len(trials) >= 2:
            slope = float(np.dot(x, y)/np.dot(x, x))
            ax.plot([0, limit], [0, slope*limit], label=('Speed ratio fit (not restitution) = {:.3f}' if combined_corner else 'Fit through origin: e = {:.3f}').format(slope))
        ax.set(xlim=(0, limit), ylim=(0, limit))
        ax.legend(fontsize=9)
    else:
        ax.text(.5, .5, 'No accepted trials yet', ha='center', transform=ax.transAxes)
    _, _, _, incoming_label, outgoing_label = WALLS[wall]
    if settings['collision'] != 'wall':
        incoming_label, outgoing_label = ('puck speed', 'puck speed') if combined_corner else ('relative normal speed', 'relative normal speed')
    ax.set(xlabel='Incoming '+incoming_label+' (m/s)', ylabel='Outgoing '+outgoing_label+' (m/s)',
           title=name+(' (synthetic test)' if synthetic else ''))
    ax.grid(alpha=.25)
    ax.set_aspect('equal', adjustable='box')
    if axes is not None:
        tangent_ax = axes[1]
        valid = [(i, result) for i, result in trials if result.get('tangential_coefficient') is not None]
        if valid:
            tx = np.array([r['incoming_tangential_m_s'] for _, r in valid])
            ty = np.array([r['outgoing_tangential_m_s'] for _, r in valid])
            bound = max(float(np.max(np.abs(tx))), float(np.max(np.abs(ty))), .05)*1.2
            tangent_ax.plot([-bound, bound], [-bound, bound], '--', color='gray', label='Tangential velocity unchanged: k = 1')
            tangent_ax.scatter(tx, ty, s=45, color='darkorange', zorder=3)
            for (number, _), a, b in zip(valid, tx, ty):
                tangent_ax.annotate(str(number), (a, b), xytext=(5, 5), textcoords='offset points')
            if len(valid) >= 2:
                k = float(np.dot(tx, ty)/np.dot(tx, tx))
                tangent_ax.plot([-bound, bound], [-k*bound, k*bound], color='darkorange', label='Fit through origin: k = {:.3f}'.format(k))
            tangent_ax.set(xlim=(-bound, bound), ylim=(-bound, bound))
            tangent_ax.legend(fontsize=8)
        else:
            tangent_ax.text(.5, .5, 'No reliable tangential ratios\nIncoming tangential speeds too small', ha='center', transform=tangent_ax.transAxes)
        skipped = len(trials)-len(valid)
        tangent_ax.set(xlabel='Incoming tangential velocity (m/s)', ylabel='Outgoing tangential velocity (m/s)',
                       title='Tangential response ({} unreliable ratios omitted)'.format(skipped))
        tangent_ax.axhline(0, color='gray', linewidth=.5)
        tangent_ax.axvline(0, color='gray', linewidth=.5)
        tangent_ax.grid(alpha=.25)
        tangent_ax.set_aspect('equal', adjustable='box')
    fig.savefig(RESULTS/(name+'.png'), dpi=160)
    plt.close(fig)
    print('Saved:', RESULTS/(name+'.png'))



def review(args):
    import cv2
    run = args.run
    metadata = json.loads((run/'metadata.json').read_text())
    if not (run/'frames.mjpg').exists():
        raise ValueError('Video was deleted after review. Positions and saved trial results remain available; use --plot-only.')
    with (run/'frames.csv').open() as f:
        frames = list(csv.DictReader(f))
    with (run/'positions.csv').open() as f:
        positions = {int(row['frame']): row for row in csv.DictReader(f)}
    rows = [positions[int(row['frame'])] for row in frames]
    times = np.array([float(row['t_s']) for row in rows])
    if not len(frames) or not np.all(np.diff(times) > 0):
        raise ValueError('Need a nonempty recording with strictly increasing capture times')
    ranges, pending, pending_impact = [], None, None
    paddle_centers = {}
    saved = run/'trials.json'
    if saved.exists():
        previous = json.loads(saved.read_text())
        ranges, pending = previous['ranges'], previous.get('pending_start_frame')
        pending_impact = previous.get('pending_impact_frame')
        paddle_centers = previous.get('paddle_centers', {})
    label = args.wall if args.analysis['collision'] == 'wall' else (args.analysis['collision'] if args.analysis['collision'] == 'paddle' else 'corner_'+args.analysis['corner'].replace('-', '_'))
    args.name = choose_name(RESULTS, label, args.name, previous.get('name') if saved.exists() else None)
    def measure(trial):
        if args.analysis['collision'] == 'wall':
            return measure_trial(rows, trial['start_frame'], trial['end_frame'], metadata, args.window_ms, args.wall)
        return measure_contact(rows, trial['start_frame'], trial['end_frame'], trial.get('impact_frame'), metadata, args.analysis, paddle_centers, args.window_ms)
    def save():
        save_trials(run, ranges, pending, args.window_ms, args.name, args.wall, args.analysis, paddle_centers, pending_impact)
    for trial in ranges:
        trial['result'] = measure(trial)
    title = 'Collision trials: click this window for keyboard controls'
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title, 1200, 800)
    cv2.createTrackbar('Frame', title, 0, len(frames)-1, lambda value: None)
    playing, message = False, 'SPACE starts a trial.'
    if args.analysis['collision'] != 'wall':
        message = 'SPACE start/end | impact detected automatically; i overrides'+(' | click physical paddle center' if args.analysis['collision'] == 'paddle' else '')
    state = {}
    def mark_paddle(event, x, y, flags, unused):
        if event != cv2.EVENT_LBUTTONDOWN or args.analysis['collision'] != 'paddle' or y >= 630 or not state:
            return
        raw_x, raw_y = x*state['width']/1120, y*state['height']/630
        world = np.asarray(metadata['calibration']['matrix']) @ [raw_x, raw_y, 1]
        paddle_centers[str(state['frame'])] = dict(x_mm=float(world[0]/world[2]), y_mm=float(world[1]/world[2]), x_px=raw_x, y_px=raw_y)
        for trial in ranges:
            trial['result'] = measure(trial)
        save()
    cv2.setMouseCallback(title, mark_paddle)
    try:
        with (run/'frames.mjpg').open('rb') as video:
            while True:
                i = cv2.getTrackbarPos('Frame', title)
                index, row = frames[i], rows[i]
                frame = None
                if index['ok'] == '1':
                    video.seek(int(index['offset']))
                    frame = cv2.imdecode(np.frombuffer(video.read(int(index['nbytes'])), np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    frame = np.zeros((720, 1280, 3), np.uint8)
                state.update(frame=int(row['frame']), width=frame.shape[1], height=frame.shape[0])
                shown = frame.copy()
                marked = paddle_centers.get(str(row['frame']))
                if marked:
                    cv2.drawMarker(shown, (round(marked['x_px']), round(marked['y_px'])), (255, 255, 0), cv2.MARKER_CROSS, 24, 2)
                # Short contiguous trail; never connect through ambiguous/missing frames.
                trail = []
                if row['status'] == 'ok':
                    for past in reversed(rows[max(0, i-20):i+1]):
                        if past['status'] != 'ok' or past['segment'] != row['segment']:
                            break
                        trail.append([round(float(past['x_px'])), round(float(past['y_px']))])
                    if len(trail) > 1:
                        cv2.polylines(shown, [np.int32(trail)], False, (0, 255, 255), 2)
                    center = (round(float(row['x_px'])), round(float(row['y_px'])))
                    cv2.circle(shown, center, 12, (0, 255, 0), 2)
                    cv2.putText(shown, 'PUCK', (center[0]+15, center[1]), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 0), 1)
                cv2.arrowedLine(shown, (35, 40), (35, 110), (0, 255, 255), 2)
                cv2.putText(shown, '+X', (45, 90), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 255), 2)
                local = [past for past in rows[max(0, i-5):i+6] if past['status'] == 'ok' and past['segment'] == row['segment'] and abs(float(past['t_s'])-times[i]) <= .035]
                velocity = ''
                if row['status'] == 'ok' and len(local) >= 5:
                    fitted = fit_motion(np.array([float(past['t_s']) for past in local]), np.array([[float(past['x_mm'])/1000, float(past['y_mm'])/1000] for past in local]))
                    velocity = ' | local vx={:+.3f} m/s'.format(fitted['velocity'][0])
                lines = [
                    'Frame {} / {} | t={:.4f}s | {}{}'.format(i+1, len(frames), times[i], row['status'], velocity),
                    'SPACE start/end | i override impact | p play | n/b step | u undo | q save/plot',
                    'Start: {} | impact: {} | centers marked: {} | trials: {}'.format(pending, pending_impact, len(paddle_centers), len(ranges)),
                    message]
                shown = cv2.resize(shown, (1120, 630))
                panel = np.zeros((112, 1120, 3), np.uint8)
                for j, line in enumerate(lines):
                    cv2.putText(panel, line, (10, 23+26*j), cv2.FONT_HERSHEY_SIMPLEX, .47, (255, 255, 255), 1)
                cv2.imshow(title, np.vstack([shown, panel]))
                delay = max(1, min(1000, round((times[i+1]-times[i])*1000/args.speed))) if playing and i+1 < len(times) else 30
                key = cv2.waitKey(delay) & 255
                if key in (ord('q'), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord('p'):
                    playing = not playing
                if key in (ord('n'), ord('b')):
                    playing = False
                    cv2.setTrackbarPos('Frame', title, min(len(frames)-1, max(0, i+(1 if key == ord('n') else -1))))
                if key == ord('u'):
                    if pending is not None:
                        pending = None
                        pending_impact = None
                    elif ranges:
                        ranges.pop()
                    message = 'Last marker/trial removed.'
                    save()
                if key == ord('i') and args.analysis['collision'] != 'wall':
                    if pending is not None and int(row['frame']) > pending:
                        pending_impact = int(row['frame'])
                        message = 'Impact marked at frame '+str(pending_impact)
                        save()
                    else:
                        message = 'Mark a trial start first.'
                if key == ord(' '):
                    current = int(row['frame'])
                    if pending is None:
                        if ranges and current <= ranges[-1]['end_frame']:
                            message = 'New trials must start after the previous end. Use u to undo.'
                        else:
                            pending = current
                            pending_impact = None
                            message = 'Trial started. Mark end after rebound, before hand contact.'
                    elif current <= pending:
                        message = 'End must be after start. Use u to cancel start.'
                    else:
                        trial = dict(start_frame=pending, end_frame=current, impact_frame=pending_impact)
                        result = measure(trial)
                        trial['result'] = result
                        ranges.append(trial)
                        pending, pending_impact = None, None
                        message = ('Trial {}: energy loss fraction={:.3f}, e={}'.format(len(ranges), result['translational_energy_loss_fraction'], ('n/a for combined corner' if result.get('normal_restitution') is None else '{:.3f}'.format(result['normal_restitution']))) if result['status'] == 'accepted' else result['reason'])
                    if pending is None and ranges and ranges[-1]['result']['status'] == 'accepted' and args.analysis['collision'] == 'wall':
                        k = ranges[-1]['result'].get('tangential_coefficient')
                        message += ' | k='+('{:.3f}'.format(k) if k is not None else 'unreliable (small incoming tangent)')
                    save()
                if playing and key not in (ord('n'), ord('b')):
                    if i+1 < len(frames):
                        cv2.setTrackbarPos('Frame', title, i+1)
                    else:
                        playing = False
    finally:
        save()
        cv2.destroyAllWindows()
    # Camera environment has OpenCV; plotting can use the Mac's system Python.
    subprocess.run([args.plot_python, str(Path(__file__).resolve()), str(run), '--plot-only', '--name', args.name, '--wall', args.wall], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--collision', choices=['wall', 'paddle', 'corner'], help='Default wall; restored for saved sets')
    parser.add_argument('--paddle-mode', choices=['stationary', 'moving'])
    parser.add_argument('--paddle-radius-mm', type=float)
    parser.add_argument('--corner', choices=CORNERS)
    parser.add_argument('--normal', nargs=2, type=float, metavar=('NX', 'NY'), help='Measured inward normal for a single rounded-corner contact')
    parser.add_argument('--corner-margin-mm', type=float)
    parser.add_argument('--name', help='Output basename, e.g. trial1_top or my_wall_test')
    parser.add_argument('--wall', choices=list(WALLS), help='Wall in the camera image; default top')
    parser.add_argument('--speed', type=float, default=.25, help='Playback speed; frame stepping remains available')
    parser.add_argument('--window-ms', type=float, default=70)
    parser.add_argument('--plot-only', action='store_true')
    parser.add_argument('--plot-python', help='Python containing NumPy and Matplotlib; verified automatically by default')
    args = parser.parse_args()
    if not np.isfinite([args.speed, args.window_ms]).all() or args.speed <= 0 or args.window_ms < 20:
        parser.error('speed must be positive; window-ms must be at least 20')
    previous = json.loads((args.run/'trials.json').read_text()) if (args.run/'trials.json').exists() else {}
    old_analysis = previous.get('analysis', {'collision': 'wall'})
    collision = args.collision or old_analysis['collision']
    if previous.get('ranges') and collision != old_analysis['collision']:
        parser.error('Do not relabel an existing set as another collision type')
    args.analysis = dict(collision=collision)
    if collision == 'paddle':
        default_radius = json.loads((Path(__file__).resolve().parents[1]/'puckTracking/configs/dry_run.json').read_text())['paddle_radius_mm']
        radius = args.paddle_radius_mm if args.paddle_radius_mm is not None else old_analysis.get('paddle_radius_mm', default_radius)
        if not np.isfinite(radius) or radius <= 0:
            parser.error('paddle radius must be positive and finite')
        args.analysis.update(paddle_mode=args.paddle_mode or old_analysis.get('paddle_mode', 'stationary'), paddle_radius_mm=radius)
    if collision == 'corner':
        normal = args.normal if args.normal is not None else old_analysis.get('normal')
        if normal is not None and (not np.isfinite(normal).all() or np.linalg.norm(normal) <= 0):
            parser.error('normal must be finite and nonzero')
        args.corner_margin_mm = args.corner_margin_mm if args.corner_margin_mm is not None else old_analysis.get('corner_margin_mm', 120)
        if not np.isfinite(args.corner_margin_mm) or args.corner_margin_mm <= 0:
            parser.error('corner-margin-mm must be positive')
        args.analysis.update(corner=args.corner or old_analysis.get('corner', 'top-left'), normal=normal, corner_margin_mm=args.corner_margin_mm)
    if previous.get('ranges') and args.analysis != old_analysis:
        parser.error('Saved collision geometry differs; use its original settings')
    args.wall = args.wall or previous.get('wall', 'top')
    if previous.get('ranges') and args.wall != previous.get('wall', 'top'):
        raise ValueError('This set is already marked for a different wall; use a new recording/set')
    if args.plot_only:
        plot_trials(args.run, args.name, args.wall)
    else:
        args.plot_python = find_plot_python(args.plot_python)
        review(args)


if __name__ == '__main__':
    main()
