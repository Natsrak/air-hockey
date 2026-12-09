"""Terminal, CSV and result-folder helpers shared by the Jetson benchmarks.

Every K1-K6 run gets its own persistent folder:

    ~/benchmark-results/<session date>/<spec>/run-NN_HHMM/   (HHMM = local start time)
    ~/benchmark-results/<session date>/<spec>/latest -> the newest run folder
    ~/benchmark-results/<session date>/<spec>/final  -> the run marked FINAL
        meta.json      code version, CONFIG snapshot, camera, calibration, notes, result
        summary.json   the run's headline numbers and pass/fail
        *.csv, *.jsonl raw data;  *.png 300 dpi plots when Matplotlib is available

and one line in ~/benchmark-results/<session date>/MANIFEST.md. Mark the run to
report with --final, or afterwards:

    python3 benchmark_io.py final ~/benchmark-results/2026-12-07/k2-stationary/run-03

Must run on the Jetson's Python 3.6.
"""
import argparse
import csv
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
REFACTOR = REPO / 'refactor'
RESULTS_ROOT = Path.home() / 'benchmark-results'
# The Jetson's clock resets to 2023-03-02 on boot. A date before this means it was never set.
EARLIEST_YEAR = 2026
VOLATILE_ROOTS = ('/dev/shm', '/tmp', '/run')
# Files whose exact version a result depends on. Hashes identify the code when the
# Jetson copy is not a git checkout.
CODE_FILES = (
    'benchmarking/benchmark_io.py', 'benchmarking/detection_benchmark.py',
    'benchmarking/movement_benchmark.py', 'benchmarking/move_decision_benchmark.py',
    'benchmarking/arrival_benchmark.py', 'benchmarking/trajectory_capture.py',
    'benchmarking/analyze_trajectory.py', 'benchmarking/jetson_decision_timing.py',
    'refactor/refactor-vision/vision.py', 'refactor/refactor-vision/settings.json',
    'refactor/refactor-movement/movement.py', 'refactor/refactor-movement/transport.py',
    'refactor/refactor-movement/settings.json', 'refactor/refactor-homing/homing.py',
    'refactor/refactor-homing/settings.json', 'refactor/refactor-intercept/intercept.py',
    'touchscreen/record_timing.py', 'touchscreen/home_screen.py',
)


def panel_event(event, **fields):
    """One JSON line for the touchscreen (touchscreen/home_screen.py reads benchmark_* events)."""
    print(json.dumps(dict(event=event, **fields)), flush=True)


def read_pair(prompt):
    """Read an "x y" pair in mm; None on quit."""
    values = read_numbers(prompt, (2,))
    return None if values is None else tuple(values)


def read_numbers(prompt, counts):
    """Read whitespace- or comma-separated finite numbers; None on quit."""
    # Re-prompt until the input is valid or quit.
    while True:
        response = input(prompt).strip()
        if response.lower() == 'quit':  # operator is done
            return None
        try:
            values = [float(item) for item in response.replace(',', ' ').split()]
            if len(values) in counts and all(map(math.isfinite, values)):  # right count, all finite
                return values
        except ValueError:
            pass
        print('Enter {} finite numbers in millimeters, or quit.'.format(' or '.join(map(str, counts))))


def utc_now():
    """Current time as an aware UTC datetime."""
    return datetime.now(timezone.utc)


def clock_is_set():
    """Whether the host clock has been set since the Jetson's boot-time reset."""
    return utc_now().year >= EARLIEST_YEAR


def session_date(session=None):
    """The YYYY-MM-DD session folder name. Refuses to guess from an unset clock."""
    session = session or os.environ.get('BENCH_SESSION')
    if session:  # explicit session: validate its format
        try:
            datetime.strptime(session, '%Y-%m-%d')
        except ValueError:
            raise ValueError('Session must be a date like 2026-12-07, not {!r}'.format(session))
        return session
    if not clock_is_set():  # today's date would be wrong
        raise RuntimeError(
            'The host clock reads {} (the Jetson resets to 2023 on boot). Set it with '
            "sudo date -s '2026-12-07 10:00', or pass --session 2026-12-07 / set BENCH_SESSION."
            .format(utc_now().date()))
    return datetime.now().strftime('%Y-%m-%d')


def check_persistent(path):
    """Refuse result folders on RAM-backed filesystems that a reboot erases."""
    resolved = Path(path).expanduser().resolve().as_posix()
    if any(resolved == root or resolved.startswith(root + '/') for root in VOLATILE_ROOTS):  # under tmpfs
        raise RuntimeError('{} resolves to RAM-backed {}, which a reboot erases. Use a disk folder.'
                           .format(path, resolved))


def run_number(path):
    """NN from a run-NN[_HHMM] folder name, or None if it isn't one."""
    try:
        return int(path.name.split('_')[0][len('run-'):])
    except ValueError:
        return None


def new_run_dir(spec, session=None, root=None):
    """Next run-NN folder for this spec and session. Run numbers only go up, so the
    highest number (and the latest link) is always the newest run."""
    base = Path(root or RESULTS_ROOT).expanduser() / session_date(session) / spec
    base.mkdir(parents=True, exist_ok=True)
    check_persistent(base)
    existing = [run_number(path) for path in base.glob('run-*') if path.is_dir()]
    number = max([n for n in existing if n is not None] + [0]) + 1
    # The start time helps match a folder to the operator's notes. Leave it off when
    # the clock was never set, rather than stamping a 2023 time.
    suffix = datetime.now().strftime('_%H%M') if clock_is_set() else ''
    # Claim the next free number; another run may have taken this one.
    while True:
        directory = base / 'run-{:02d}{}'.format(number, suffix)
        try:
            directory.mkdir()
        except FileExistsError:
            number += 1
            continue
        update_latest(directory)
        return directory


def update_latest(directory, name='latest'):
    """Point <spec>/<name> at directory (best effort; a missing link is harmless)."""
    link = directory.parent / name
    temporary = directory.parent / '.{}.tmp'.format(name)
    try:
        if temporary.is_symlink() or temporary.exists():  # leftover from an earlier attempt
            temporary.unlink()
        temporary.symlink_to(directory.name)
        temporary.replace(link)
    except OSError:
        pass


def add_run_arguments(parser):
    """Add the shared result-folder options to a benchmark's parser."""
    group = parser.add_argument_group('result folder')
    group.add_argument('--output-dir', type=Path,
                       help='Use this run folder (the touchscreen passes one). Default: a new '
                            '~/benchmark-results/<session>/<spec>/run-NN')
    group.add_argument('--session', help='Session date YYYY-MM-DD when the host clock is wrong')
    group.add_argument('--results-root', type=Path, default=RESULTS_ROOT)
    group.add_argument('--notes', default='', help='Operator notes saved in meta.json and MANIFEST.md')
    group.add_argument('--final', action='store_true', help='Mark this run as the one to report')


def open_run(args, spec, **fields):
    """Create (or adopt) the run folder and write the first meta.json."""
    # Adopt a given folder (touchscreen runs), or make the next run-NN.
    if args.output_dir is not None:
        directory = args.output_dir.expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        check_persistent(directory)
        if run_number(directory) is not None:  # standard run folder: move the latest link
            update_latest(directory)
        session = args.session or os.environ.get('BENCH_SESSION') or directory.parent.parent.name
    else:
        session = session_date(args.session)
        directory = new_run_dir(spec, session, args.results_root)
    write_meta(directory, spec=spec, session=session, notes=args.notes, final=args.final, **fields)
    print('Saving {} run to {}'.format(spec, directory), flush=True)
    return directory


def _git(*arguments):
    """Run a git command in the repo; its output, or None if git is unavailable."""
    try:
        return subprocess.check_output(('git', '-C', str(REPO)) + arguments, stderr=subprocess.DEVNULL,
                                       universal_newlines=True, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def code_version():
    """Git commit, dirty flag and line-ending-normalized MD5 of each CODE_FILES entry."""
    hashes = {}
    for name in CODE_FILES:  # hash each tracked source file
        path = REPO / name
        if path.is_file():  # skip files absent from this copy
            hashes[name] = hashlib.md5(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    status = _git('status', '--porcelain', '--untracked-files=no')
    return dict(git_commit=_git('rev-parse', 'HEAD'), git_dirty=bool(status) if status is not None else None,
                file_md5=hashes)


def _json_safe(value):
    """Recursively convert a value to strict JSON types (NaN/inf become null)."""
    if isinstance(value, float) and not math.isfinite(value):  # strict JSON has no NaN
        return None
    if isinstance(value, dict):  # recurse into containers
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):  # sequences become lists
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):  # paths as strings
        return str(value)
    if hasattr(value, 'tolist'):  # NumPy scalars and arrays
        return _json_safe(value.tolist())
    return value


def write_json(path, value):
    """Write JSON atomically through a temporary file."""
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(_json_safe(value), indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def read_meta(directory):
    """A run folder's meta.json, or {} if it has none."""
    path = Path(directory) / 'meta.json'
    return json.loads(path.read_text()) if path.is_file() else {}


def write_meta(directory, **fields):
    """Merge fields into meta.json. The first call also records code and host details."""
    directory = Path(directory)
    meta = read_meta(directory)
    if not meta:  # first write: stamp code and host details
        meta = dict(version=1, run=directory.name, started_utc=utc_now().isoformat(),
                    host_clock_set=clock_is_set(), host=platform.node(),
                    python=platform.python_version(), argv=sys.argv, code=code_version())
    meta.update(fields)
    write_json(directory / 'meta.json', meta)
    return meta


def finish_run(directory, summary, status, headline, final=None, notes=None):
    """Save summary.json, record the verdict in meta.json and append the session manifest.

    status is one of pass, fail, invalid or inconclusive. headline is a short
    human-readable string of the numbers that matter for the report.
    """
    if status not in ('pass', 'fail', 'invalid', 'inconclusive'):  # guard against typos
        raise ValueError('Unknown status {!r}'.format(status))
    directory = Path(directory)
    meta = read_meta(directory)
    final = meta.get('final', False) if final is None else final
    notes = meta.get('notes', '') if notes is None else notes
    summary = dict(summary, status=status, headline=headline)
    write_json(directory / 'summary.json', summary)
    write_meta(directory, status=status, headline=headline, final=final, notes=notes,
               finished_utc=utc_now().isoformat())
    append_manifest(directory, status, headline, final, notes)
    if final:  # point <spec>/final at this run
        update_latest(directory, 'final')
    print('RESULT {} {}: {}'.format(meta.get('spec', directory.parent.name), status.upper(), headline),
          flush=True)
    return summary


def append_manifest(directory, status, headline, final, notes):
    """Append one table row for this run to the session's MANIFEST.md."""
    directory = Path(directory)
    session = directory.parent.parent
    manifest = session / 'MANIFEST.md'
    new = not manifest.exists()
    with manifest.open('a') as stream:
        if new:  # new manifest: write the title and table header
            stream.write('# Benchmark runs, {}\n\nThe newest line for a run wins. Report the runs marked '
                         '**FINAL**.\n\n| Finished (host clock) | Spec | Run | Result | Final | Headline | '
                         'Notes |\n|---|---|---|---|---|---|---|\n'.format(session.name))
        stream.write('| {} | {} | {} | {} | {} | {} | {} |\n'.format(
            utc_now().strftime('%Y-%m-%d %H:%M:%SZ'), directory.parent.name, directory.name, status,
            '**FINAL**' if final else '', headline.replace('|', '/'), (notes or '').replace('|', '/')))


def mark_final(directory, notes=None):
    """Re-record a finished run as FINAL (meta, manifest and final link)."""
    directory = Path(directory).expanduser()
    meta = read_meta(directory)
    if not meta.get('status'):  # run never finished
        raise RuntimeError('{} has no finished result to mark final'.format(directory))
    finish_run(directory, json.loads((directory / 'summary.json').read_text()), meta['status'],
               meta['headline'], final=True, notes=meta.get('notes', '') if notes is None else notes)


@contextmanager
def open_csv(name, columns, directory=HERE):
    """A new CSV. Inside a run folder it is simply <name>.csv; elsewhere it gets a UTC timestamp."""
    directory = Path(directory)
    if (directory / 'meta.json').is_file():  # inside a run folder
        path = directory / '{}.csv'.format(name)
    else:
        path = directory / '{}_{}.csv'.format(name, utc_now().strftime('%Y%m%dT%H%M%S_%fZ'))
    with path.open('x', newline='', buffering=1) as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        print('Saving to {}'.format(path))
        yield writer


def nearest_rank(sorted_values, fraction):
    """Nearest-rank percentile of an ascending list; None when empty."""
    if not sorted_values:  # no samples
        return None
    return sorted_values[max(0, math.ceil(fraction * len(sorted_values)) - 1)]


def save_figure(figure, path):
    """Save a figure at 300 dpi and report where."""
    figure.savefig(str(path), dpi=300, bbox_inches='tight')
    print('Plot saved to {}'.format(path), flush=True)


def pyplot():
    """Matplotlib's pyplot with a file backend, or None if it is not installed."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('Matplotlib is not installed here; rerun the plot command on the Mac.', file=sys.stderr)
        return None
    return plt


def main():
    """Command line: `final RUN` marks a finished run as the one to report."""
    parser = argparse.ArgumentParser(description='Mark a finished run as the one to report.')
    commands = parser.add_subparsers(dest='command')
    final = commands.add_parser('final', help='Mark a run folder FINAL in its MANIFEST.md')
    final.add_argument('run', type=Path)
    final.add_argument('--notes')
    args = parser.parse_args()
    if args.command != 'final':  # only subcommand
        parser.error('Use: benchmark_io.py final RUN_FOLDER')
    mark_final(args.run, args.notes)
    return 0


if __name__ == '__main__':  # run as a script
    sys.exit(main())
