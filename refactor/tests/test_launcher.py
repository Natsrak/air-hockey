"""Check the launcher body against an older Jetson settings block."""
import json
from pathlib import Path
import subprocess


SOURCE = Path(__file__).resolve().parents[1] / 'run_continuous.sh'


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
