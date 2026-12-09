# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Matched defender-speed evaluation and paired PPO continuations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from .serve_retention import verify_final
from .serve_timing_study import SEEDS, SERVE_TEST, evaluate_suite, totals
from .timed_reward_study import load, write
from decision_making.rl.evaluate import load_agent
from decision_making.rl.train_ppo import load_checkpoint, train

PARENT = 256000
PHASE = 81920
STEPS = tuple(PARENT + i * PHASE for i in (1, 2, 3))
SPEEDS = (0., .25, .5, 1.)
ARMS = ('stationary', 'moving')
# The original block serves both the parent baseline and final comparison.
SUITES = dict(historical=(SERVE_TEST, 100), original=(896201000, 300),
              development=(896202000, 100), stronger=(896203000, 100))


def shard(job):
    """Evaluate one slice of a suite's episodes in a worker process."""
    path, suite, speed, indices = job
    torch.set_num_threads(1)
    agent, cfg = load_agent(path)
    # The stronger suite speeds up the opponent by 25%
    if suite == 'stronger':
        for key in ('opponent_speed', 'opponent_acceleration'):
            cfg['environment_kwargs'][key] *= 1.25
    return evaluate_suite(agent, cfg, SUITES[suite][0], speed is not None, indices,
                          drill_speed=speed or 0., record_positions=True)


def evaluate(pool, path, folder, suite, speed=None):
    """Evaluate a checkpoint on a suite in 8 shards, reusing saved rows."""
    suffix = '' if speed is None else f'_{int(100*speed)}'
    filename = folder / f'{suite}{suffix}.json'
    start, n = SUITES[suite]
    width = (n+7)//8
    # Reuse a finished evaluation; otherwise run the shards
    if filename.exists():
        rows = load(filename)
    else:
        jobs = [(path, suite, speed, range(i, min(i+width, n))) for i in range(0, n, width)]
        rows = [r for chunk in pool.map(shard, jobs) for r in chunk]
    sides = ('robot','opponent') if speed is None else ('left','right')
    assert [(r['seed'],r['side']) for r in rows] == [(start+i//2,sides[i%2]) for i in range(n)]
    write(filename, rows)
    return rows


def equal_state(actual, expected):
    """Assert two nested state structures (dicts, lists, tensors, arrays) are identical."""
    # Recurse into containers; compare tensors and arrays exactly
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:  # Compare each entry
            equal_state(actual[key], expected[key])
    elif isinstance(expected, (tuple,list)):
        for a,b in zip(actual, expected, strict=True):  # Compare element-wise
            equal_state(a,b)
    elif torch.is_tensor(expected):
        assert torch.equal(actual,expected)
    else:
        np.testing.assert_array_equal(actual,expected)


def parent_run(root, source, retention, seed):
    """Verify a 256k-step parent, branch it into both arms, and evaluate it."""
    folder = root/'parents'/str(seed)
    parent, = (source/'curriculum'/str(seed)).glob('*/checkpoints/step_000256000.pt')
    reference = load(retention/'curriculum'/str(seed)/'replay.json')
    digest = hashlib.sha256(parent.read_bytes()).hexdigest()
    assert reference['verified'] and reference['hashes'][str(PARENT)] == digest
    state = torch.load(parent,map_location='cpu',weights_only=False)
    cfg = state['config']
    assert state['environment_steps'] == PARENT and cfg['seed'] == seed
    assert cfg['execution'] == dict(rollout_workers=4,evaluation_workers=8)
    assert cfg['environment_kwargs']['command_interval_ms'] == 20
    write(folder/'manifest.json',dict(seed=seed, parent=str(parent.resolve()), sha256=digest,
          suites=SUITES, periodic_selection=cfg['training']['evaluation_seed_start'],
          phase_steps=STEPS, speeds=SPEEDS, start_probability=.75))
    # Write each arm's branch checkpoint and check it restores the parent exactly
    for arm in ARMS:
        derived = root/arm/str(seed)/'branch.pt'
        derived.parent.mkdir(parents=True,exist_ok=True)
        branch_cfg = deepcopy(cfg)
        branch_cfg['environment_kwargs']['drill_schedule'] = dict(branch_step=PARENT,
            phase_steps=PHASE,speeds=list(SPEEDS[1:]) if arm=='moving' else [0.]*3,start_probability=.75)
        branch_cfg['training']['total_steps'] = STEPS[-1]
        torch.save(dict(state,config=branch_cfg),derived)
        agent,resolved = load_agent(derived)
        load_checkpoint(derived,agent,resolved)
        equal_state(agent.state_dict(),state['agent'])
        equal_state(torch.load(derived,weights_only=False)['rng'],state['rng'])
    with ProcessPoolExecutor(8,mp_context=mp.get_context('spawn')) as pool:
        historical = evaluate(pool,parent,folder,'historical',0.)
        verify_final(historical, reference['records'][str(PARENT)])
        # Same starts at each moving speed, and the defender must actually move
        for speed in SPEEDS[1:]:
            rows = evaluate(pool,parent,folder,'historical',speed)
            assert [r['initial_positions'] for r in rows] == [r['initial_positions'] for r in historical]
            assert any(r['max_defender_displacement'] > .005 for r in rows)
        evaluate(pool,parent,folder,'original')
    write(folder/'verified.json',dict(historical_goals=totals(historical)['goals'],restored=True))


def continuation(root, seed, arm):
    """Continue one arm's branch for three phases and evaluate each checkpoint."""
    # All parents must be verified first
    for s in SEEDS:
        assert load(root/'parents'/str(s)/'verified.json')['restored']
    folder = root/arm/str(seed)
    derived = folder/'branch.pt'
    cfg = torch.load(derived,weights_only=False)['config']
    summaries = list(folder.glob('*/summary.json'))
    # Reuse a finished run; otherwise train from the branch
    if summaries:
        summary, = summaries
        run_dir = summary.parent
    else:
        run_dir = train(cfg,resume=derived,output_root=folder,checkpoint_steps=STEPS)
    summary = load(run_dir/'summary.json')
    assert summary['session_environment_steps'] == sum(m['transitions'] for m in summary['episode_modes'].values()) == PHASE*3
    with ProcessPoolExecutor(8,mp_context=mp.get_context('spawn')) as pool:
        # Development suite at each phase checkpoint, still and full speed
        for step in STEPS:
            path = run_dir/'checkpoints'/f'step_{step:09d}.pt'
            assert torch.load(path,weights_only=False)['environment_steps'] == step
            for speed in (0.,1.):
                evaluate(pool,path,folder/str(step),'development',speed)
        # Final checkpoint only: original and stronger-opponent suites
        for suite in ('original','stronger'):
            evaluate(pool,path,folder/str(step),suite)


# Run as a script: index picks the seed (mod 3) and arm (div 3)
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['parents','train'])
    parser.add_argument('root',type=Path)
    parser.add_argument('source',type=Path)
    parser.add_argument('retention',type=Path)
    parser.add_argument('index',type=int)
    args = parser.parse_args()
    seed = SEEDS[args.index%3]
    # Parent verification or arm continuation
    if args.stage=='parents':
        parent_run(args.root,args.source,args.retention,seed)
    else:
        continuation(args.root,seed,ARMS[args.index//3])
