# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from unittest.mock import patch

import pytest

from decision_making.cluster import model_bundle
from decision_making.cluster.cluster_account import default_cache, resolve_target
from tools.campaign_dashboard.app import Dashboard


REPO = Path(__file__).resolve().parents[2]
CLUSTER = REPO / 'decision_making/cluster'
CONTROLLER = REPO / 'tools/campaign_automation'


def executable(path, script):
    path.write_text('#!/bin/bash\n' + script + '\n')
    path.chmod(0o755)


def test_account_defaults_and_offline_cache(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('NETID', 'kdb98')
    first = resolve_target(refresh=True)
    first_cache = default_cache(first)
    first_dashboard = Dashboard(first, first_cache)
    cached_campaign = {'id': 'first-account', 'name': 'Cached first account'}
    (first_cache / 'snapshot.json').write_text(json.dumps({'campaigns': [cached_campaign]}))
    monkeypatch.setenv('NETID', 'teammate42')
    second = resolve_target(refresh=True)
    assert second['search_directories'] == ['/usr/project/xtmp/teammate42/ECE459']
    assert second['controller_homes'] == ['/usr/project/xtmp/teammate42/campaign_automation']
    assert default_cache(second) != first_cache
    assert Dashboard(second, default_cache(second)).snapshot['campaigns'] == []
    assert Dashboard(second, first_cache).control != first_dashboard.control
    monkeypatch.delenv('NETID')
    offline = Dashboard(resolve_target(), first_cache)
    assert offline.snapshot['campaigns'] == [cached_campaign]
    assert not offline.refresh()
    monkeypatch.setenv('NETID', '../bad')
    with pytest.raises(ValueError, match='Set NETID'):
        resolve_target()
    assert resolve_target(host='teammate42@login.cs.duke.edu', refresh=True) == second


def test_model_fetch_uses_config_for_refresh_and_download(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('NETID', 'kdb98')
    config = tmp_path / 'config.json'
    config.write_text(json.dumps(dict(ssh_host='lab-alias', controller_homes=[],
                                      search_directories=['/remote/projects'])))
    output = tmp_path / 'bundle'
    monkeypatch.setattr(sys, 'argv', ['model_bundle', 'fetch', '--refresh', '--campaign', '*',
                                    '--config', str(config), '--output', str(output)])

    with (patch.object(Dashboard, 'refresh', autospec=True) as refresh,
          patch.object(model_bundle, 'create') as create,
          patch.object(model_bundle, 'download') as download,
          patch.object(model_bundle, 'prepare') as prepare):
        model_bundle.main()

    refresh.assert_called_once()
    assert refresh.call_args.args[0].config == resolve_target(config, refresh=True)
    create.assert_called_once()
    download.assert_called_once_with(output, 'lab-alias')
    prepare.assert_called_once_with(output, None)
    assert create.call_args.args[0].parent == default_cache(resolve_target(config))
    with pytest.raises(ValueError, match='must match'):
        resolve_target(config, host='other-alias', refresh=True)
    with pytest.raises(ValueError, match='controller_homes'):
        resolve_target(host='lab-alias', refresh=True)


def test_dashboard_refresh_uses_netid(tmp_path):
    capture = tmp_path / 'ssh-args'
    executable(tmp_path / 'ssh',
               f'printf "%s\\n" "$@" > {shlex.quote(str(capture))}\n'
               'cat >/dev/null\n'
               """echo '{"collected_at": "2026-11-24T00:00:00Z", "roots": [], "files": {}}'""")
    env = dict(os.environ, NETID='teammate42', PATH=f'{tmp_path}:{os.environ["PATH"]}',
               PYTHONPATH=str(REPO))
    process = subprocess.run([sys.executable, '-m', 'tools.campaign_dashboard.app', '--refresh-once',
                              '--local-runs', str(tmp_path / 'empty-runs')],
                             cwd=tmp_path, env=env, capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    assert 'Collected 0 campaigns' in process.stdout
    args = capture.read_text().splitlines()
    assert args[-2] == 'teammate42@login.cs.duke.edu'
    command = shlex.split(args[-1])
    assert json.loads(command[-1])['search_directories'] == ['/usr/project/xtmp/teammate42/ECE459']


@pytest.mark.parametrize(('args', 'netid', 'target'), [
    (['--'], 'teammate42', 'teammate42'),
    (['--netid', 'kdb98', '--'], 'teammate42', 'kdb98'),
    (['kdb98'], 'teammate42', 'kdb98'),
    (['--'], '', None),
    (['--'], 'bad/netid', None),
])
def test_scoring_setup_account(args, netid, target, tmp_path):
    executable(tmp_path / 'ssh', 'printf "%s\\n" "$@"')
    executable(tmp_path / 'rsync', 'printf "%s\\n" "$@"')
    source = '/shared/campaign'
    result = subprocess.run(['bash', str(CLUSTER / 'setup_scoring.sh'), *args, 'new_checkout', source],
                            env=dict(os.environ, NETID=netid, PATH=f'{tmp_path}:{os.environ["PATH"]}'),
                            capture_output=True, text=True)
    if target is None:
        assert result.returncode == 2
        assert 'Set NETID' in result.stderr
        assert not result.stdout
        return
    assert result.returncode == 0, result.stderr
    assert f'{target}@login.cs.duke.edu' in result.stdout
    assert f'/usr/project/xtmp/{target}/ECE459/new_checkout' in result.stdout
    assert f'{source}/campaign.json' in result.stdout


def test_timed_automation_defaults_to_netid_email(tmp_path):
    repo = tmp_path / 'timed'
    scripts = repo / 'decision_making/cluster'
    scripts.mkdir(parents=True)
    for name in ('cluster_account.sh', 'start_timed_automation.sh'):
        shutil.copy(CLUSTER / name, scripts)
    root = repo / 'decision_making/runs/timed_campaign'
    root.mkdir(parents=True)
    (root / 'campaign.json').write_text('{}')
    automation = tmp_path / 'automation'
    automation.mkdir()
    (automation / 'controller.py').write_text('import sys\nprint(sys.argv[-1])\n')
    env = dict(os.environ, NETID='teammate42', CAMPAIGN_AUTOMATION_DIR=str(automation))
    env.pop('CAMPAIGN_EMAIL', None)
    result = subprocess.run(['bash', str(scripts / 'start_timed_automation.sh')], env=env,
                            capture_output=True, text=True, check=True)
    assert result.stdout.strip() == 'teammate42@duke.edu'


def test_refire_callback_uses_saved_original_root(tmp_path):
    home = tmp_path / 'controller home'
    home.mkdir()
    mail = tmp_path / 'mail'
    executable(mail, 'cat >/dev/null')
    source = (CONTROLLER / 'controller.py').read_text()
    (home / 'controller.py').write_text(source.replace("'/bin/mail'", repr(str(mail))))
    wrapper = tmp_path / 'refire_physics_controller.py'
    shutil.copy(CONTROLLER / wrapper.name, wrapper)
    (tmp_path / 'refire_physics_comparison.py').write_text(
        'from comparison_fixture import record\nimport sys\nrecord(sys.argv[1:])\n')
    repo = tmp_path / 'checkout'
    (repo / '.venv/bin').mkdir(parents=True)
    (repo / 'comparison_fixture.py').write_text(
        'from pathlib import Path\nimport json\ndef record(args):\n'
        '    Path("comparison.json").write_text(json.dumps(args))\n')
    executable(repo / '.venv/bin/python',
               'if [[ "$1" == -m ]]; then\n'
               '    echo "sbatch decision_making/cluster/campaign.sbatch"\n'
               'else\n'
               f'    exec {shlex.quote(sys.executable)} "$@"\n'
               'fi')
    original = tmp_path / 'prior campaign'
    original.mkdir()
    (original / 'campaign.json').write_text('{}')
    root = repo / 'corrected'
    root.mkdir()
    (root / 'campaign.json').write_text(json.dumps(dict(
        code_fingerprint=hashlib.sha256(b'{}').hexdigest(),
        workflow={'stages': ['validation']}, slurm={'partition': 'fixture'})))
    executable(tmp_path / 'squeue', """printf '%s\\n' '{"jobs": []}'""")
    log = tmp_path / 'sbatch.log'
    executable(tmp_path / 'sbatch', f'printf "%s\\n" "$@" >> {shlex.quote(str(log))}\necho 123')
    env = dict(os.environ, PATH=f'{tmp_path}:{os.environ["PATH"]}')
    env.pop('NETID', None)
    command = [sys.executable, str(wrapper), '--home', str(home), 'start', '--name', 'refire',
               '--repo', str(repo), '--root', str(root), '--email', 'test@example.com']
    missing = subprocess.run(command, env=env, capture_output=True, text=True)
    assert missing.returncode == 2
    assert '--original-root' in missing.stderr
    subprocess.run([*command, '--original-root', str(original)], env=env, check=True, capture_output=True)
    saved = json.loads((home / 'state/refire/config.json').read_text())
    assert saved['original_root'] == str(original)
    lines = log.read_text().splitlines()
    callback = shlex.split(lines[lines.index('--wrap') + 1])
    subprocess.run(callback[1:], env=env, check=True, capture_output=True)
    assert json.loads((repo / 'comparison.json').read_text()) == ['validation', str(original), str(root)]
    state = json.loads((home / 'state/refire/state.json').read_text())
    assert state['mode'] == 'active'
