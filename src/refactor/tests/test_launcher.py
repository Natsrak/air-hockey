"""Check the launcher body against an older Jetson settings block."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


SOURCE = Path(__file__).resolve().parents[1] / 'run_continuous.sh'
MODEL = SOURCE.parents[1] / 'decision_making/hardware/models/good/good_npz/CAMPAIGN_1/xy_i05_seed202.npz'


@pytest.mark.parametrize(('script', 'controller', 'options', 'mode'), [
    (SOURCE.name, 'rl', [], 'continuous'),
    ('run_continuous_legacy.sh', 'rl', [], 'visible'),
    (SOURCE.name, 'rl', ['--trigger-mode', 'crossing'], 'crossing'),
    (SOURCE.name, 'rl', ['--start-on-approach'], 'approach'),
    (SOURCE.name, 'rl', ['--no-continuous', '--start-on-approach', '--seconds', '1'], 'approach'),
    (SOURCE.name, 'rl', ['--benchmark'], 'visible'),
    (SOURCE.name, 'rl', ['--score-source=scoreboard:source'], 'visible'),
    (SOURCE.name, 'rl', ['--config', str(SOURCE.parent / 'refactor-intercept/settings.json')], 'visible'),
    (SOURCE.name, 'deterministic', [], 'continuous'),
    (SOURCE.name, 'deterministic', ['--benchmark'], 'visible'),
    (SOURCE.name, 'deterministic', ['--trigger-mode', 'visible'], 'visible'),
])
def test_launcher_validation_selects_expected_mode(script, controller, options, mode):
    env = dict(os.environ, MODEL=str(MODEL), CONTROLLER=controller,
               PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ['PATH'])
    result = json.loads(subprocess.check_output(
        ['bash', str(SOURCE.with_name(script)), 'validate', '--no-execute', *options], env=env,
    ))
    assert result['trigger_mode'] == mode
    assert result['controller'] == controller
    assert result['execute'] is False


@pytest.mark.parametrize(('controller', 'options'), [
    ('deterministic', ['--benchmark']),
    ('rl', ['--benchmark']),
    ('rl', ['--no-continuous']),
])
def test_explicit_continuous_play_rejects_incompatible_runs(controller, options):
    env = dict(os.environ, MODEL=str(MODEL), CONTROLLER=controller,
               PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ['PATH'])
    result = subprocess.run(
        ['bash', str(SOURCE), 'validate', '--no-execute', '--trigger-mode', 'continuous', *options],
        env=env, capture_output=True, text=True,
    )
    assert result.returncode == 1
    assert 'Continuous play requires continuous mode without scored trials' in result.stderr


def test_older_settings_launch_rl_and_deterministic(tmp_path):
    # Jetson deployments may combine an old settings header with the new body.
    body = SOURCE.read_text().split('\nroot=', 1)[1]
    launcher = tmp_path / 'run_continuous.sh'
    launcher.write_text(
        'set -euo pipefail\nPORT=/dev/gantry\nCAMERA=/dev/old-camera\n'
        'TRIGGER_MODE=crossing\n\nroot=' + body
    )
    runner = tmp_path / 'refactor-intercept/intercept.py'
    runner.parent.mkdir()
    runner.write_text('import json, sys\nprint(json.dumps(sys.argv[1:]))\n')
    model = tmp_path / 'models' / 'older return policy.npz'
    common_env = {'HOME': str(tmp_path)}
    rl = json.loads(subprocess.check_output(
        ['bash', str(launcher), 'validate', '--no-execute'],
        env=dict(common_env, MODEL=str(model)),
    ))
    assert rl[:3] == ['--controller', 'rl', str(model)]
    assert rl[rl.index('--port') + 1] == '/dev/gantry'
    assert rl[rl.index('--source') + 1] == '/dev/old-camera'
    assert rl[rl.index('--trigger-mode') + 1] == 'crossing'
    assert '--goal-directed-speed-m-s' not in rl
    assert '--camera-intercept-timing' not in rl
    assert '--no-camera-intercept-timing' not in rl
    assert '--validate' in rl and '--no-execute' in rl

    deterministic = json.loads(subprocess.check_output(
        ['bash', str(launcher), '--trigger-mode', 'visible'],
        env=dict(common_env, CONTROLLER='deterministic', MODEL=str(model)),
    ))
    assert deterministic[:2] == ['--controller', 'deterministic']
    assert str(model) not in deterministic
    assert deterministic[-2:] == ['--trigger-mode', 'visible']
