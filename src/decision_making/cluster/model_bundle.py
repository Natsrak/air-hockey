# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Download frozen policies and prepare reproducible local review artifacts."""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time

from .cluster_account import NETID_ERROR, default_cache, resolve_target
from .experiments import checksum, read, write


def selections(snapshot):
    """Pick the fixed list of policies for the 2026-11-17 review bundle."""
    campaigns = {c['name']: c for c in snapshot['campaigns']}
    wanted = [
        ('new_d3w128_interception', 'xy_velocity_v2_d3_w128_corrected_20261117', 'parents', 'interception-confirm:1'),
        ('new_d4w128_interception', 'xy_velocity_v2_d4_w128_corrected_20261117', 'parents', 'interception-confirm:2'),
        ('new_d3w128_return', 'xy_velocity_v2_d3_w128_corrected_20261117', 'pool', 'return-confirm:3'),
        ('new_d4w128_return', 'xy_velocity_v2_d4_w128_corrected_20261117', 'pool', 'return-confirm:5'),
        ('new_d4w128_return_low_rejection', 'xy_velocity_v2_d4_w128_corrected_20261117', 'pool', 'return-confirm:3'),
        ('legacy_interception', 'hardware_campaign', 'parents', 'interception-confirm:2'),
        ('legacy_return_00', 'hardware_campaign', 'pool', 'return-confirm:2'),
        ('legacy_return_01', 'hardware_campaign', 'pool', 'return-confirm:1'),
    ]
    # Add the scoring-campaign match actors for conditions A-D and all three seeds
    for condition in 'ABCD':
        for i, seed in enumerate((101, 102, 103)):
            wanted.append((f'match_{condition}_seed{seed}', f'scoring_d4w128_corrected_v1_{condition}',
                           'experiment-match', f'experiment-match:{i}'))
    result = []
    # Look up each wanted policy in the snapshot
    for label, name, stage, policy in wanted:
        campaign = campaigns[name]
        matches = [m for m in campaign['models'] if m['stage'] == stage and m['policy'] == policy]
        # Each must resolve to exactly one export
        if len(matches) != 1:
            raise ValueError(f'Expected one frozen model: {name}/{stage}/{policy}')
        model = matches[0]
        result.append(dict(label=label, campaign=name, stage=stage, policy=policy,
            remote_checkpoint=model['checkpoint'], sha256=model['sha256'],
            recorded_validation=model.get('validation'), recorded_test=model.get('test'),
            campaign_config=campaign['config'],
            hardware_candidate=label.startswith('new_'),
            visual_priority=not label.startswith('match_') or label.endswith('101')))
    return result


def inventory(snapshot, campaigns=(), stages=(), policies=()):
    """Select any future campaign's existing exports, without reselecting policies."""
    def matches(value, patterns):
        """True if no patterns are given or any glob matches."""
        return not patterns or any(fnmatch.fnmatchcase(value, pattern) for pattern in patterns)
    result = []
    # Filter campaigns, then their exported models, by the glob patterns
    for campaign in snapshot['campaigns']:
        if not matches(campaign['name'], campaigns):
            continue
        for model in campaign.get('models', []):
            # Skip models outside the requested stages or policies
            if not matches(model['stage'], stages) or not matches(model['policy'], policies):
                continue
            # Include the stable campaign ID: separate roots may share a display name.
            identity = campaign['id'] + '/' + model['stage'] + '/' + model['policy']
            slug = ''.join(c if c.isalnum() or c in '-_' else '_' for c in campaign['name'])
            label = slug+'_'+model['stage']+'_'+hashlib.sha256(identity.encode()).hexdigest()[:12]
            result.append(dict(label=label, campaign=campaign['name'], campaign_id=campaign['id'],
                stage=model['stage'], policy=model['policy'], remote_checkpoint=model['checkpoint'],
                sha256=model['sha256'], recorded_validation=model.get('validation'),
                recorded_test=model.get('test'), campaign_config=campaign.get('config'),
                hardware_candidate=model['stage'] in ('parents', 'pool'), visual_priority=True))
    # Nothing matched the filters
    if not result:
        raise ValueError('No exported models match. Use list to inspect campaigns/stages/policies.')
    return result


def local_checkpoint(output, model):
    """Resolve a model's checkpoint path, refusing paths outside the bundle."""
    path = Path(model['checkpoint'])
    resolved = (Path(output)/path).resolve()
    # Download manifests are data, not permission to overwrite arbitrary files.
    if not resolved.is_relative_to(Path(output).resolve()):
        raise ValueError('Checkpoint destination escapes bundle directory')
    return resolved


def create(snapshot_path, output, *, preset=None, campaigns=(), stages=(), policies=()):
    """Write a bundle manifest for the selected models and copy the snapshot."""
    output = Path(output).resolve()
    # Never overwrite an existing bundle
    if output.exists():
        raise FileExistsError(output)
    snapshot = read(snapshot_path)
    models = selections(snapshot) if preset == 'review-20261117' else inventory(snapshot, campaigns, stages, policies)
    # Give each model a local checkpoint path
    for m in models:
        m['checkpoint'] = 'checkpoints/' + m['label'] + '.pt'
    write(output / 'manifest.json', dict(format_version=1, snapshot_collected_at=snapshot['collected_at'],
        snapshot_sha256=checksum(snapshot_path), models=models))
    write(output/'snapshot.json',snapshot)
    return output


def download(output, host):
    """SSH reads only; partial downloads are never presented as verified models."""
    output = Path(output).resolve()
    manifest = read(output/'manifest.json')
    # Fetch each checkpoint over SSH into a .partial file, then verify
    for m in manifest['models']:
        target = local_checkpoint(output, m)
        # Already downloaded: just verify it
        if target.exists():
            if checksum(target) != m['sha256']:
                raise ValueError(f'Existing checkpoint hash mismatch: {target}')
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix('.partial')
        try:
            with temporary.open('wb') as stream:
                subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', host,
                                'cat -- ' + shlex.quote(m['remote_checkpoint'])],
                               stdout=stream, check=True, timeout=180)
            # Keep only a download whose hash matches
            if checksum(temporary) != m['sha256']:
                raise ValueError(f'Download hash mismatch: {m["label"]}')
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        print('Verified', m['label'], flush=True)


def prepare(output, hardware_root=None):
    """Export supported policies to .npz for the Jetson and write the bundle and staging READMEs."""
    import numpy as np
    import torch
    from decision_making.hardware.export_policy import export
    from decision_making.rl.evaluate import load_agent
    torch.set_num_threads(1)
    output = Path(output).resolve()
    manifest = read(output/'manifest.json')
    hardware_root = (Path(hardware_root).resolve() if hardware_root else
        Path(__file__).resolve().parents[1]/'hardware'/'testable_models'/output.name)
    identity = hardware_root/'bundle.json'
    # Don't reuse another bundle's staging folder
    if identity.exists() and read(identity)['bundle'] != str(output):
        raise ValueError('Staging folder belongs to another bundle; choose --hardware-output')
    write(identity, dict(bundle=str(output), manifest=str(output/'manifest.json')))
    manifest['hardware_directory'] = str(hardware_root)
    lines = ['# Model review bundle', '',
        'Exact checkpoints; playback uses the current local simulator. Historical scores remain historical.',
        'Match actors are for simulation initially. Hardware execution is operator initiated.', '',
        '| Label | Task | Architecture | Interface | Hardware export |', '|---|---|---|---|---|']
    # Verify, describe and (where supported) export each model
    for m in manifest['models']:
        path = local_checkpoint(output, m)
        # Checkpoint must still match the downloaded hash
        if checksum(path) != m['sha256']:
            raise ValueError('Checkpoint changed: '+str(path))
        agent, config = load_agent(path)
        state = torch.load(path, map_location='cpu', weights_only=False)
        m.update(resolved_config=config, architecture=config['network']['hidden_sizes'],
                 training_steps=state['environment_steps'], ancestry=state.get('transfer_provenance'))
        # NumPy export supports v5/v6 policies and v3 interception
        if (config['interface_version'] in (5, 6)
                or (config['interface_version'] == 3 and config['environment'].startswith('interception'))):
            artifact = hardware_root/(m['label']+'.npz')
            # Export once; otherwise verify the existing export
            if not artifact.exists():
                try:
                    report = export(path, artifact)
                except ValueError as error:
                    # One unexportable actor must not hide the usable bundle.
                    # Preserve the exporter's numeric/interface checks exactly.
                    m['hardware_status']='export_failed'
                    m['export_error']=str(error)
                    lines.append(f'| {m["label"]} | {config["environment"]} | {m["architecture"]} | '
                                 f'{config["interface_version"]} | export failed: {error} |')
                    print('Export failed',m['label'],str(error),flush=True)
                    continue
                write(artifact.with_suffix('.export.json'), report)
            else:
                report = read(artifact.with_suffix('.export.json'))
                # The existing export must come from this checkpoint and be unchanged
                if report['source_sha256'] != m['sha256']:
                    raise ValueError('Existing export source mismatch')
                if m.get('hardware_sha256') and checksum(artifact)!=m['hardware_sha256']:
                    raise ValueError('Existing hardware artifact hash mismatch')
            m['hardware_artifact'] = str(artifact)
            m['export_report'] = report
            m['hardware_sha256'] = checksum(artifact)
            m['hardware_status'] = ('requires_live_opponent_and_goal_inputs' if config.get('observation_schema') == 'opponent_position_v1'
                else 'requires_live_goal_inputs_for_match' if config['environment'] == 'match_2d' else 'operator_drill_candidate')
        else:
            m['hardware_status'] = 'unsupported_export_interface_' + str(config['interface_version'])
        print('Prepared',m['label'],m['hardware_status'],flush=True)
        lines.append(f'| {m["label"]} | {config["environment"]} | {m["architecture"]} | '
                     f'{config["interface_version"]} | {m.get("hardware_artifact", "simulation")} |')
        del agent
    legacy = []
    # Record the existing top-level models/*.npz and whether they are still supported
    for path in sorted((Path(__file__).resolve().parents[3] / 'models').glob('*.npz')):
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data['metadata'].item()))
        legacy.append(dict(path=str(path.resolve()), sha256=checksum(path), metadata=metadata,
                           supported=metadata.get('interface') != 'interception_1d_v1'))
    manifest['legacy_artifacts'] = legacy
    write(output/'manifest.json', manifest)
    lines += ['', '## Playback', '', 'Run from the repository root. Use an exact checkpoint:', '', '```sh']
    # Playback commands for the models worth watching
    for m in manifest['models']:
        if m['visual_priority']:
            lines.append('.venv/bin/mjpython -m decision_making.visualization.view_policy '
                         + shlex.quote(str(local_checkpoint(output, m))) + ' --episodes 20 --seed-start 1020000 --speed 0.25')
    lines += ['```', '', 'These native-environment views are exploratory, not matched scenario evaluations.',
              'Use the diagnostic suites for comparisons with identical reset options.', '',
              '## Hardware', '',
              'Copy the exported .npz files to ~/models on the Jetson and choose one on the touchscreen',
              '(see src/refactor/README.md). Keep existing models.',
              'Check firmware, HOME/limit operation and workspace compatibility before powered execution.',
              'Benchmark each actor on the Nano; Mac export latency does not establish Nano latency:', '', '```sh',
              'python3 -m decision_making.hardware.benchmark_policy --help', '```', '',
              'For possession drills add --control-when-visible. This changes the episode/control protocol.',
              'Use --clamp-to-workspace only when the measured workspace requires it; record that change.',
              'Do not silently change trained motion limits. Match actors require live goal/opponent integration.',
              'return_2d_slow.npz and interception_2d_fast.npz share an interception actor hash; they are not independent policies.',
              'interception_1d_banks.npz is interface v1 and unsupported by the current hardware runner.', '',
              '## Staged policies', '', str(hardware_root), '',
              'Use explicit paths to test staged actors. Bare filenames resolve in the top-level models/ folder.',
              'Promote a policy by manually copying its .npz into the top-level models/ folder after testing.',
              'Match exports exist for inspection, but need live goal/opponent inputs for valid match execution.', '',
              '## Manual comparison', '',
              'Alternate interception models in five-shot blocks: ten direct and ten bank shots per model.',
              'Compare return models on ten stationary and ten drifting pucks each.',
              'Record model/hash, shot type, contact, center clearance, goals, rejections, workspace/clamping,',
              'smoothness, hesitation, video timestamp and decision-log path. Do not label unmeasured runner outcomes as blocks.']
    (output/'README.md').write_text('\n'.join(lines)+'\n')
    write(hardware_root/'index.json',dict(bundle=str(output),models=[
        {k:m[k] for k in ('label','policy','campaign','sha256','hardware_artifact','hardware_sha256','hardware_status','export_error') if k in m}
        for m in manifest['models']]))
    (hardware_root/'README.md').write_text(
        '# Staged policies\n\nCopy a staged .npz to ~/models on the Jetson and choose it on the touchscreen\n'
        '(src/refactor/README.md). Begin with camera-only checks; see the bundle README.\n'
        'Match actors require live goal/opponent inputs. Export does not establish hardware readiness.\n'
        'Copy a preferred .npz manually into the top-level models/ folder after testing. Existing models are never replaced.\n')
    return manifest


def main():
    """Parse the CLI and list, create, fetch, download, prepare or verify a bundle."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['list', 'create', 'fetch', 'download', 'prepare', 'verify'])
    p.add_argument('--output', type=Path)
    p.add_argument('--snapshot', type=Path)
    p.add_argument('--host')
    p.add_argument('--config', type=Path, help='Use a dashboard JSON configuration for the cluster target')
    p.add_argument('--preset', choices=['review-20261117'])
    p.add_argument('--campaign', action='append', default=[], help='Campaign name/glob; repeat to combine')
    p.add_argument('--stage', action='append', default=[], help='Export stage name/glob')
    p.add_argument('--policy', action='append', default=[], help='Policy ID/glob')
    p.add_argument('--refresh', action='store_true', help='Refresh the SSH snapshot before list/create/fetch')
    p.add_argument('--hardware-output',type=Path,help='Override hardware/testable_models/BUNDLE staging folder')
    a = p.parse_args()
    uses_snapshot = a.action in ('list', 'create', 'fetch')
    downloads = a.action in ('fetch', 'download')
    # --refresh only makes sense for snapshot actions
    if a.refresh and not uses_snapshot:
        p.error('--refresh applies to list/create/fetch')
    target = None
    # Resolve the cluster target when SSH or the default cache is needed
    if a.refresh or downloads or (uses_snapshot and a.snapshot is None):
        try:
            target = resolve_target(a.config, host=a.host, refresh=a.refresh)
        except (OSError, ValueError) as error:
            p.error(str(error))
    # SSH actions need a target
    if (a.refresh or downloads) and target is None:
        p.error(NETID_ERROR)
    snapshot_path = a.snapshot or default_cache(target) / 'snapshot.json'
    # Refresh the snapshot through the campaign dashboard and wait for it
    if a.refresh:
        if snapshot_path.name != 'snapshot.json':
            p.error('--refresh requires a cache snapshot named snapshot.json')
        from tools.campaign_dashboard.app import Dashboard
        dashboard = Dashboard(target, snapshot_path.resolve().parent)
        dashboard.refresh()
        # Poll until the refresh finishes
        while dashboard.progress['running']:
            time.sleep(.2)
        if dashboard.progress.get('error'):  # Refresh failed
            raise RuntimeError(dashboard.progress['error'])
    # list: print matching exports and stop
    if a.action == 'list':
        snapshot = read(snapshot_path)
        print('Snapshot:', snapshot.get('collected_at'))
        for m in inventory(snapshot, a.campaign, a.stage, a.policy):
            print(m['campaign'], m['stage'], m['policy'], m['sha256'])
        return
    # Every other action writes to --output
    if a.output is None:
        p.error('--output is required for this action')
    # create/fetch, download, prepare, or verify
    if a.action in ('create', 'fetch'):
        # Need a preset or campaign filter
        if not a.preset and not a.campaign:
            p.error('Specify --campaign (use "*" for all exports) or --preset')
        create(snapshot_path, a.output, preset=a.preset, campaigns=a.campaign, stages=a.stage, policies=a.policy)
        # fetch also downloads and prepares
        if a.action == 'fetch':
            download(a.output, target['ssh_host'])
            prepare(a.output,a.hardware_output)
    elif a.action == 'download': download(a.output, target['ssh_host'])
    elif a.action == 'prepare': prepare(a.output,a.hardware_output)
    else:
        # verify: recheck every checkpoint and hardware export hash
        for m in read(a.output/'manifest.json')['models']:
            path = local_checkpoint(a.output, m)
            if checksum(path) != m['sha256']:
                raise ValueError('Checkpoint hash mismatch: '+m['label'])
            if m.get('hardware_artifact') and checksum(a.output/m['hardware_artifact']) != m['hardware_sha256']:
                raise ValueError('Hardware artifact hash mismatch: '+m['label'])
            print('Verified', m['label'])


# Run as a script
if __name__ == '__main__':
    main()
