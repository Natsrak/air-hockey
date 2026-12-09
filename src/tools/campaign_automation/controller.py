#!/usr/bin/env python3
# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""External, fail-closed Slurm campaign controller (standard library only)."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import time
try:
    import fcntl
except ImportError:  # Windows; this script also runs standalone on the cluster, so keep stdlib first
    from decision_making import portable_lock as fcntl
import getpass
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import uuid

STAGES = ['pilot', 'interception-search', 'interception-confirm', 'parents',
          'return-search', 'return-confirm', 'pool', 'test']
MATCH = ['match-pilot', 'match-search', 'match-confirm', 'match-pool', 'match-test']


def read(path):
    """Load a JSON file."""
    return json.loads(Path(path).read_text())


def write(path, value):
    """Write JSON atomically: fsync a temp file, then rename over the target."""
    path = Path(path)
    temp = path.with_suffix('.tmp')
    with temp.open('w') as stream:
        json.dump(value, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def run(argv, *, cwd=None, input=None):
    """Run a command and return stdout; raise with its output on failure."""
    # Do not let a controller allocation override child sbatch resources or IDs.
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('SLURM_', 'SBATCH_'))}
    if cwd:  # point repo scripts at the repo and its venv
        env.update(REPO_ROOT=str(cwd), PYTHON=str(Path(cwd) / '.venv/bin/python'))
    result = subprocess.run(argv, cwd=cwd, env=env, input=input, text=True,
                            capture_output=True, timeout=180)
    if result.returncode:  # surface the tail of stderr/stdout
        raise RuntimeError(f'{shlex.join(map(str, argv))}: {result.stderr[-6000:]} {result.stdout[-2000:]}')
    return result.stdout


def number(value):
    """Unwrap a Slurm JSON number, which may be a {set, number} object."""
    if isinstance(value, dict):  # newer Slurm wraps numbers
        return value.get('number', 0) if value.get('set') else 0
    return value or 0


def queue():
    """Return this user's queued and running Slurm jobs."""
    data = json.loads(run(['squeue', '--json', '--user', getpass.getuser()]))
    if data.get('errors'):  # squeue reported a failure
        raise RuntimeError(f'Slurm queue query failed: {data["errors"]}')
    return data['jobs']


def job_id(job):
    """Return a job's array parent ID, or its own ID if not an array."""
    return str(number(job.get('array_job_id')) or number(job['job_id']))


def matches(job, config, stage):
    """Tell whether a queued job is this campaign's training job for `stage`."""
    tokens = shlex.split(job.get('submit_line') or '')
    def option(name):
        """Return the value of a command-line option in the submit line."""
        # Accept both "--name value" and "--name=value"
        for i, token in enumerate(tokens):
            if token == name and i + 1 < len(tokens):
                return tokens[i + 1]
            if token.startswith(name + '='):
                return token.split('=', 1)[1]
        return None
    workdir = Path(job.get('current_working_directory') or '/')
    root = option('--root')
    return (Path(job.get('command') or '').name == 'campaign.sbatch'
            and root is not None and (workdir / root).resolve() == Path(config['root']).resolve()
            and option('--stage') == stage)


def fingerprint(repo):
    """Hash the training source tree so code changes mid-campaign are caught."""
    files = {}
    folders = ('decision_making/cluster', 'decision_making/rl', 'decision_making/physics',
               'decision_making/hardware', 'refactor/air_hockey_control')
    # Hash every source file under the tracked folders
    for folder in folders:
        source = Path(repo) / folder
        for path in sorted(source.rglob('*')):
            # Match experiments.code_fingerprint: exported staging is generated
            # data, not source, and must not invalidate a running controller.
            if folder == 'decision_making/hardware' and 'testable_models' in path.relative_to(source).parts:
                continue
            if path.is_file() and path.suffix in ('.py', '.xml', '.json', '.stl'):  # code, MuJoCo XML, configs, meshes
                files[str(path.relative_to(repo))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


class Controller:
    callback_script = Path(__file__).resolve()

    def __init__(self, directory):
        """Load this campaign's registration and saved controller state."""
        self.directory = Path(directory)
        self.config = read(self.directory / 'config.json')
        self.state = read(self.directory / 'state.json') if (self.directory / 'state.json').exists() else {
            'mode': 'active', 'submissions': [], 'controllers': []}

    def save(self, event, **values):
        """Update and persist state, and append the event to events.jsonl."""
        self.state.update(values)
        self.state['updated'] = datetime.now(timezone.utc).isoformat()
        write(self.directory / 'state.json', self.state)
        with (self.directory / 'events.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(time=self.state['updated'], event=event, **values)) + '\n')

    def elapsed_text(self):
        """Format wall time since registration as days/hours/minutes/seconds."""
        start = self.config.get('registered_at', self.state.get('started_at'))
        if start is None:  # registered before timestamps were recorded
            return 'unavailable (registration predates elapsed-time tracking)'
        seconds = max(0, int(time.time() - start))
        days, seconds = divmod(seconds, 86400)
        hours, seconds = divmod(seconds, 3600)
        minutes, seconds = divmod(seconds, 60)
        return f'{days}d {hours:02d}h {minutes:02d}m {seconds:02d}s (includes queue, dependency and paused time)'

    def notify(self, subject, message):
        """Email the operator a status message with campaign context."""
        body =(f'Total elapsed: {self.elapsed_text()}\n'
                f'Campaign: {self.config["name"]}\nRoot: {self.config["root"]}\n'
                f'Stage: {self.state.get("stage")}\n{message}\n'
                f'Controller logs: {self.directory}\n'
                f'Training logs: {self.config["repo"]}/campaign_*.err or slurm-*.out\n'
                f'Submissions: {json.dumps(self.state["submissions"])}\n')
        run(['/bin/mail', '-s', f'[Air hockey] {self.config["name"]}: {subject}',
             self.config['email']], input=body)
        self.save('notification_accepted', notification_subject=subject)

    def campaign(self, command, stage):
        """Run a decision_making.cluster.campaign subcommand for one stage."""
        return run([str(Path(self.config['repo']) / '.venv/bin/python'), '-m',
                    'decision_making.cluster.campaign', command, '--root',
                    self.config['root'], '--stage', stage], cwd=self.config['repo'])

    def submit(self, argv, kind, stage):
        """Submit an sbatch job, recording intent first, and return its job ID."""
        record =dict(kind=kind, stage=stage, token=uuid.uuid4().hex, status='uncertain')
        records = self.state['controllers' if kind == 'controller' else 'submissions']
        records.append(record)
        self.save('submission_intent')
        # Intention is durable BEFORE sbatch; ambiguous outcomes never auto-resubmit.
        output = run(['sbatch', '--parsable', '--comment=campaign-auto:' + record['token'],
                      *argv], cwd=self.config['repo']).strip()
        identifier = output.split(';', 1)[0]
        if not identifier.isdigit():  # leave the record uncertain
            raise RuntimeError(f'Unrecognized sbatch response: {output}')
        record.update(status='submitted', job_id=identifier)
        self.save('submission_recorded')
        return identifier

    def callback(self, dependencies, jobs, *, delay=False):
        """Schedule the next controller tick as a Slurm job after `dependencies` end."""
        current = os.environ.get('SLURM_JOB_ID')
        live_ids = {str(number(j['job_id'])) for j in jobs}
        # Never queue a second controller job alongside a live one
        for item in self.state['controllers']:
            if item.get('job_id') in live_ids and item['job_id'] != current:
                self.save('controller_already_queued', callback_job=item['job_id'])
                return
        command = shlex.join([sys.executable, str(self.callback_script), '--home',
                              str(self.directory.parent.parent), 'tick', '--name', self.config['name']])
        args = ['--job-name=auto-' + self.config['name'], '-p', self.config['partition'],
                '--nodes=1', '--ntasks=1', f'--cpus-per-task={self.config.get("controller_cpus", 1)}', '--mem=2G',
                '--no-requeue', '--export=ALL',
                '--mail-type=FAIL', '--mail-user=' + self.config['email'],
                '--output=' + str(self.directory / 'controller-%j.out'),
                '--error=' + str(self.directory / 'controller-%j.err')]
        if not self.config.get('use_slurm_default_time'):  # cap controller runtime
            args.append('--time=00:30:00')
        if dependencies:  # wake when the training jobs end, however they end
            args += ['--dependency=afterany:' + ':'.join(sorted(set(dependencies))),
                     '--kill-on-invalid-dep=yes']
        if delay and not dependencies:  # poll again in 5 minutes
            args += ['--begin=now+5minutes']
        args += ['--wrap', 'exec ' + command]
        identifier = self.submit(args, 'controller', self.state.get('stage'))
        self.save('waiting', callback_job=identifier, waiting_for=dependencies)

    def dependency_ready(self, dependency):
        """True once an upstream campaign's stages are collected; raise if it failed."""
        root = Path(dependency['root'])
        config_path = root / 'campaign.json'
        # Upstream configuration must exist and be unchanged
        if not config_path.exists():
            raise RuntimeError(f'Upstream campaign configuration missing: {root}')
        if hashlib.sha256(config_path.read_bytes()).hexdigest() != dependency['campaign_sha256']:
            raise RuntimeError(f'Upstream campaign configuration changed: {root}')
        ready = True
        # Each required stage must be collected, qualified, with intact checkpoints
        for stage in dependency['stages']:
            collected = root / stage / 'collected.json'
            if collected.exists():
                result = read(collected)
                if result.get('target_met') is False:
                    raise RuntimeError(f'Upstream qualification failed: {root}/{stage}')
                # Checkpoints must still match their recorded hashes
                for candidate in result.get('candidates', []):
                    path = Path(candidate['checkpoint'])
                    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != candidate['checkpoint_sha256']:
                        raise RuntimeError(f'Upstream checkpoint missing or changed: {path}')
            else:
                ready = False
        if ready:  # all upstream stages done
            return True
        # Registered producers report crashes, incomplete arrays and qualification
        # failures. A later match failure cannot invalidate already-ready scoring.
        for config_path in self.directory.parent.glob('*/config.json'):
            registration = read(config_path)
            if Path(registration['root']).resolve() != root.resolve():  # some other campaign
                continue
            state_path = config_path.parent / 'state.json'
            # A producer that stopped without the artifacts will never produce them
            if state_path.exists():
                state = read(state_path)
                if state.get('mode') in ('blocked', 'complete'):
                    raise RuntimeError(f"Upstream {state['mode']} without required artifacts: {root}; {state.get('reason', '')}")
        # Also recognize failures when the producer is not registered here.
        for collected in root.glob('*/collected.json'):
            if read(collected).get('target_met') is False:  # stage failed qualification
                raise RuntimeError(f'Upstream qualification failed: {collected.parent}')
        # Any task whose latest attempt failed or was interrupted
        for manifest in root.glob('*/tasks.json'):
            for index in range(len(read(manifest)['tasks'])):
                attempts = sorted((manifest.parent / f'task_{index:04d}').glob('attempt_*'))
                if attempts:  # check only the latest attempt
                    status = attempts[-1] / 'status.json'
                    if status.exists() and read(status).get('state') in ('failed', 'interrupted'):
                        raise RuntimeError(f'Upstream task failed: {attempts[-1]}')
        return False

    def advance(self):
        """Move the campaign forward: collect finished stages and submit the next one."""
        if self.state['mode'] in ('paused', 'blocked', 'complete'):  # nothing to do
            return
        # A submission with unknown outcome must be reconciled by hand
        for item in self.state['submissions'] + self.state['controllers']:
            if item['status'] == 'uncertain':
                raise RuntimeError(f'Uncertain submission {item["token"]}; reconcile with Slurm before resuming')
        frozen = read(Path(self.config['root']) / 'campaign.json')
        # Source code and campaign config must match what was frozen at start
        if fingerprint(self.config['repo']) != frozen['code_fingerprint']:
            raise RuntimeError('Frozen source fingerprint changed')
        if hashlib.sha256((Path(self.config['root']) / 'campaign.json').read_bytes()).hexdigest() != self.config['campaign_sha256']:
            raise RuntimeError('Frozen campaign configuration changed')
        workflow = frozen.get('workflow', {})
        stages = workflow.get('stages', STAGES + (MATCH if frozen.get('match') else []))
        # Stage names must be a unique, nonempty list of slugs
        if not isinstance(stages, list) or not stages or len(set(stages)) != len(stages) or any(not re.fullmatch(r'[a-z][a-z0-9-]*', s) for s in stages):
            raise RuntimeError('Invalid workflow stages')
        # Before the first stage, wait for any upstream campaign's artifacts
        if workflow.get('dependency') and not (Path(self.config['root']) / stages[0] / 'collected.json').exists():
            if not self.dependency_ready(workflow['dependency']):
                self.save('waiting_for_artifacts', stage=stages[0], dependency=workflow['dependency'])
                self.callback([], queue(), delay=True)
                return
        # Walk stages in order; act on the first one not yet collected
        for stage in stages:
            self.save('inspect_stage', stage=stage)
            collected = Path(self.config['root']) / stage / 'collected.json'
            # Already collected: stop if it failed qualification, else move on
            if collected.exists():
                if read(collected).get('target_met') is False:
                    raise RuntimeError(f'{stage}: qualification target unmet; thresholds unchanged')
                continue
            dependency = workflow.get('stage_dependencies', {}).get(stage)
            # Per-stage upstream dependency not ready yet: check back later
            if dependency and not self.dependency_ready(dependency):
                self.save('waiting_for_artifacts', stage=stage, dependency=dependency)
                self.callback([], queue(), delay=True)
                return
            jobs = queue()
            matching = [j for j in jobs if matches(j, self.config, stage)]
            ids = sorted({job_id(j) for j in matching})
            manifest = Path(self.config['root']) / stage / 'tasks.json'
            # Stage already running in Slurm: adopt its jobs and wait on them
            if ids:
                known = {r.get('job_id') for r in self.state['submissions']}
                # Record any jobs not submitted by this controller
                for identifier in ids:
                    if identifier not in known:
                        self.state['submissions'].append(dict(kind='training', stage=stage,
                            job_id=identifier, status='submitted', adopted=True))
                self.save('adopted_active_stage', training_jobs=ids)
                self.callback(ids, jobs)
                return
            statuses = []
            # Stage prepared before: inspect each task's latest attempt
            if manifest.exists():
                count = len(read(manifest)['tasks'])
                if not count:  # nothing to run
                    raise RuntimeError(f'{stage}: empty task manifest')
                for index in range(count):  # one status per task
                    attempts = sorted((manifest.parent / f'task_{index:04d}').glob('attempt_*'))
                    # Never started, or the latest attempt's state (no status = interrupted)
                    if not attempts:
                        statuses.append('pending')
                    else:
                        path = attempts[-1] / 'status.json'
                        statuses.append(read(path)['state'] if path.exists() else 'interrupted')
                # All tasks done: collect results and check qualification
                if all(s == 'complete' for s in statuses):
                    self.campaign('collect', stage)
                    if read(collected).get('target_met') is False:
                        raise RuntimeError(f'{stage}: qualification target unmet; thresholds unchanged')
                    self.save('stage_collected')
                    continue
                previous = [r for r in self.state['submissions'] if r['stage'] == stage]
                # Partial progress with no live jobs: stop instead of retrying
                if previous or any(s != 'pending' for s in statuses):
                    raise RuntimeError(f'{stage}: no active Slurm jobs but incomplete tasks {statuses}; inspect logs, no automatic retry')
            output = self.campaign('prepare', stage)
            commands = [shlex.split(line) for line in output.splitlines() if line.startswith('sbatch ')]
            if len(commands) != 1:  # prepare must print exactly one sbatch line
                raise RuntimeError(f'Expected one preparation command: {output[-2000:]}')
            argv = commands[0][1:]
            script_index = next(i for i, value in enumerate(argv) if value.endswith('campaign.sbatch'))
            options = argv[:script_index]
            if self.config.get('use_slurm_default_time'):  # drop --time so the partition default applies
                options = [option for option in options if not option.startswith('--time=')]
            if self.config.get('unthrottled_arrays'):  # strip the %N concurrency cap from --array
                options = [option.split('%', 1)[0] if option.startswith('--array=') else option
                           for option in options]
            argv = options + ['--export=ALL', '--no-requeue'] + argv[script_index:]
            identifier = self.submit(argv, 'training', stage)
            self.callback([identifier], jobs)
            return
        self.save('campaign_complete', mode='complete')
        self.notify('complete', 'All configured stages were collected successfully.')

    def tick(self):
        """Advance once; on any error mark the campaign blocked and email the operator."""
        try:
            self.advance()
        except Exception as error:
            self.save('blocked', mode='blocked', reason=str(error), notification_error=None)
            try:
                self.notify('needs attention', str(error))
            except Exception as mail_error:
                self.save('notification_failed', notification_error=str(mail_error))
            raise


@contextmanager
def locked(directory):
    """Hold an exclusive file lock on the campaign's state directory."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'controller.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def main(*, controller_type=Controller, configure_parser=None, registration_options=None):
    """CLI: register, start, pause, resume, tick or inspect a campaign controller."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--home', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('command', choices=['start', 'status', 'pause', 'resume', 'tick', 'test-email'])
    parser.add_argument('--name', required=True)
    parser.add_argument('--repo', type=Path)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--email')
    if configure_parser is not None:  # subclass-specific options
        configure_parser(parser)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.name):  # name becomes a directory
        parser.error('Name may contain only letters, digits, underscores and hyphens')
    directory = args.home.resolve() / 'state' / args.name
    # Status is read-only, so it skips the lock
    if args.command == 'status':
        print(json.dumps(dict(config=read(directory / 'config.json'), state=read(directory / 'state.json')), indent=2))
        return
    with locked(directory):
        path = directory / 'config.json'
        # First start: register the campaign
        if args.command == 'start' and not path.exists():
            if not all((args.repo, args.root, args.email)):
                parser.error('First start requires --repo, --root and --email')
            repo, root = args.repo.resolve(), args.root.resolve()
            # Refuse to register the same campaign root twice
            for existing in directory.parent.glob('*/config.json'):
                if Path(read(existing)['root']).resolve() == root:
                    parser.error(f'This campaign is already registered at {existing.parent}')
            campaign = read(root / 'campaign.json')
            extras = registration_options(parser, args) if registration_options else {}
            if 'controller_cpus' in campaign['slurm']:  # carry over controller CPU request
                extras['controller_cpus'] = campaign['slurm']['controller_cpus']
            if 'time' in campaign['slurm'] and campaign['slurm']['time'] is None:  # null time: use partition default
                extras['use_slurm_default_time'] = True
            write(path, dict(name=args.name, repo=str(repo), root=str(root), email=args.email,
                             campaign_sha256=hashlib.sha256((root / 'campaign.json').read_bytes()).hexdigest(),
                             partition=campaign['slurm']['partition'], registered_at=time.time(), **extras))
        c = controller_type(directory)
        # Dispatch the operator command
        if args.command == 'pause':
            c.save('paused_by_operator', mode='paused')
        elif args.command == 'test-email':
            c.notify('notification test', 'This tests notification submission. Please confirm receipt.')
        else:
            if args.command == 'resume':  # clear a pause or block
                c.save('resumed_by_operator', mode='active', reason=None)
            # Work always runs in a batch allocation, including heavy collection.
            if args.command in ('start', 'resume'):
                if c.state['mode'] == 'active':  # schedule the first tick
                    c.callback([], queue())
            else:
                try:
                    c.tick()
                except Exception:
                    # A handled stop already sent one explanatory email. Leave
                    # Slurm FAIL mail for crashes and notification failures.
                    if c.state.get('notification_error') or c.state.get('mode') != 'blocked':
                        raise
        print(json.dumps(c.state, indent=2))


if __name__ == '__main__':  # run as a script
    main()
