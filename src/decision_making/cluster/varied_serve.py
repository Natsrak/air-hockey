# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Matched PPO continuations with aligned and varied serve starts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from .moving_defender import PARENT, PHASE, SEEDS, STEPS, equal_state, evaluate as legacy_evaluate
from .offset_serve import Approach, attempt, cases, digest, fixed_timing, shard
from .offset_serve_report import display, interval, metrics, mean_dx
from .moving_defender_report import table
from .timed_reward_study import load, write
from decision_making.rl.evaluate import load_agent
from decision_making.rl.train_ppo import load_checkpoint, make_env, train

ARMS = ('aligned', 'varied')
EVALUATION_STARTS = {'final': 904101000, 'development': 904102000}


def checkpoint(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def branch_config(state, arm):
    from copy import deepcopy
    cfg = deepcopy(state['config'])
    cfg['environment_kwargs'].update(
        drill_schedule=dict(branch_step=PARENT, phase_steps=PHASE, speeds=[0.]*3, start_probability=.75),
        practice_placement=dict(varied=arm=='varied', bearing_deg=35., max_gaps_m=[.05,.08,.12]))
    cfg['training']['total_steps'] = STEPS[-1]
    assert cfg['execution'] == dict(rollout_workers=4, evaluation_workers=8)
    assert cfg['environment_kwargs']['command_interval_ms'] == 20
    assert not cfg.get('early_stopping', {}).get('enabled')
    return cfg


def check_resets(configs):
    aligned, varied = map(make_env, configs)
    try:
        for phase, gap in enumerate((.05, .08, .12)):
            count = 0
            for seed in range(50):
                for env in (aligned, varied):
                    env.training_step = PARENT + phase*PHASE
                    env.reset(seed=seed)
                assert aligned.practice == varied.practice
                if not aligned.practice:
                    assert aligned.physics.get_state() == varied.physics.get_state()
                    continue
                count += 1
                a, b = aligned.practice_geometry, varied.practice_geometry
                assert a['phase'] == b['phase'] == phase
                assert (a['bearing_deg'], a['gap_m']) == (0., .01)
                assert a['paddle_x'] == b['paddle_x'] and a['defender_x'] == b['defender_x']
                assert -35 <= b['bearing_deg'] <= 35 and .01 <= b['gap_m'] <= gap
                state = varied.physics.get_state()
                puck = [state['puck_x'], state['puck_y']]
                assert np.all(varied.bounds[:, 0] <= puck) and np.all(puck <= varied.bounds[:, 1])
                assert np.isclose(np.linalg.norm(np.subtract(puck, varied.park)), varied.practice_radii+b['gap_m'])
                varied.reset(seed=seed)
                assert varied.practice_geometry == b
            assert 25 < count < 50
        for boundary in STEPS[:-1]:
            for step in (boundary-1, boundary):
                varied.training_step = step
                for seed in range(50):
                    varied.reset(seed=seed)
                    if varied.practice:
                        assert varied.practice_geometry['phase'] == (step-PARENT)//PHASE
                        break
    finally:
        aligned.close()
        varied.close()


def prepare(root, source, pool):
    parents = {}
    for seed in SEEDS:
        folder = source/'parents'/str(seed)
        manifest = load(folder/'manifest.json')
        assert load(folder/'verified.json')['restored']
        path = Path(manifest['parent'])
        assert digest(path) == manifest['sha256']
        state = checkpoint(path)
        assert state['environment_steps'] == PARENT and state['config']['seed'] == seed
        parents[str(seed)] = dict(path=str(path), sha256=manifest['sha256'])
        configs = [branch_config(state, arm) for arm in ARMS]
        check_resets(configs)
        for arm, cfg in zip(ARMS, configs, strict=True):
            branch = root/arm/str(seed)/'branch.pt'
            branch.parent.mkdir(parents=True, exist_ok=True)
            torch.save(dict(state, config=cfg), branch)
            actor, resolved = load_agent(branch)
            restored = load_checkpoint(branch, actor, resolved)
            assert restored['environment_steps'] == PARENT
            equal_state(actor.state_dict(), state['agent'])
            equal_state(checkpoint(branch)['rng'], state['rng'])
    path = parents['602']['path']
    _, cfg = load_agent(path)
    env = make_env(cfg)
    frozen = make_env(branch_config(checkpoint(path), 'varied'))
    try:
        for seed in range(10):
            for options in ({'serve_practice': True, 'defender_side': 'left'}, {'server': 'opponent'}):
                expected, _ = env.reset(seed=seed, options=options)
                actual, _ = frozen.reset(seed=seed, options=options)
                np.testing.assert_array_equal(actual, expected)
                assert frozen.physics.get_state() == env.physics.get_state()
        panels = {label: cases(env, start) for label, start in EVALUATION_STARTS.items()}
        # Development uses ten complete paddle starts.
        panels['development'] = panels['development'][:180]
        timing = fixed_timing(env, [r['paddle'] for panel in panels.values() for r in panel[::18]])
        env.events = Approach(env)
        far = next(r for r in panels['final'] if r['gap_cm']==10 and r['bearing']==0)
        assert attempt(None, env, far, timing)['contact']
    finally:
        env.close()
        frozen.close()
    branch = root/'varied'/'602'/'branch.pt'
    for fixed, actor in ((True, path), (False, branch)):
        subset = panels['final'][::301]
        assert shard((actor, fixed, timing, subset)) == [
            row for chunk in pool.map(shard, [(actor, fixed, timing, [r]) for r in subset]) for row in chunk]
    write(root/'manifest.json', dict(parents=parents, panels=panels, timing=timing))


def panel(pool, path, manifest, suite, output, fixed=False):
    rows = manifest['panels'][suite]
    jobs = [(path, fixed, manifest['timing'], rows[i:i+18]) for i in range(0, len(rows), 18)]
    results = [row for chunk in pool.map(shard, jobs) for row in chunk]
    for actual, expected in zip(results, rows, strict=True):
        assert all(actual[key] == value for key, value in expected.items())
    write(output, results)


def baselines(root, source, pool, index):
    seed = SEEDS[index]
    manifest = load(root/'manifest.json')
    parent = manifest['parents'][str(seed)]
    assert digest(Path(parent['path'])) == parent['sha256']
    path = Path(parent['path'])
    folder = root/'parents'/str(seed)
    panel(pool, path, manifest, 'final', folder/'final.json')
    if seed == 602:
        panel(pool, path, manifest, 'final', root/'fixed.json', fixed=True)
    for suite, speed in (('historical', 0.), ('original', None)):
        actual = legacy_evaluate(pool, path, folder, suite, speed)
        if suite != 'historical':
            continue
        expected = load(source/'parents'/str(seed)/'historical_0.json')
        for a, b in zip(actual, expected, strict=True):
            assert (a['seed'], a['side']) == (b['seed'], b['side'])
            assert a['initial_positions'] == b['initial_positions']
            for key in ('opening_contact', 'opening_crossing', 'goals'):
                assert a['counts'].get(key, 0) == b['counts'].get(key, 0), (seed, suite, a['seed'], key)


def continuation(root, index, pool):
    arm = ARMS[index//len(SEEDS)]
    seed = SEEDS[index%len(SEEDS)]
    folder = root/arm/str(seed)
    branch = folder/'branch.pt'
    summaries = list(folder.glob('*/summary.json'))
    if summaries:
        summary, = summaries
        run = summary.parent
    else:
        run = train(checkpoint(branch)['config'], resume=branch, output_root=folder, checkpoint_steps=STEPS)
    summary = load(run/'summary.json')
    assert summary['session_environment_steps'] == sum(m['transitions'] for m in summary['episode_modes'].values()) == PHASE*3
    assert sum(p['attempts'] for p in summary['practice_placement'].values()) == summary['episode_modes']['practice']['attempts']
    write(folder/'training.json', summary)
    manifest = load(root/'manifest.json')
    for step in STEPS:
        path = run/'checkpoints'/f'step_{step:09d}.pt'
        assert checkpoint(path)['environment_steps'] == step
        panel(pool, path, manifest, 'development', folder/f'development-{step}.json')
    panel(pool, path, manifest, 'final', folder/'final.json')
    legacy_evaluate(pool, path, folder, 'historical', 0.)
    legacy_evaluate(pool, path, folder, 'original')


def contact_delta(control, treatment):
    """One row per matched start, one column per bearing."""
    def hard_contacts(rows):
        return np.array([r['contact'] for r in rows]).reshape(50, 3, 3, 2)[:, -1, [0, 2], :].mean(axis=-1)
    return hard_contacts(treatment) - hard_contacts(control)


def rate(folder, suite):
    if suite == 'historical':
        rows = load(folder/'historical_0.json')
    else:
        rows = [r for r in load(folder/'original.json') if r['side']=='opponent']
    contacts = sum(r['counts'].get('opening_contact', 0) for r in rows)
    attempts = sum(r['counts']['opening_opportunity'] for r in rows)
    return contacts / attempts


def report(root):
    draws = np.random.default_rng(904103000).integers(50, size=(10000,50))
    baseline = load(root/'fixed.json')
    effects, guards, outcome, progress, summary, exposure = [], [], [], [], [], []
    for seed in SEEDS:
        control, treatment = [root/arm/str(seed) for arm in ARMS]
        effects.append(contact_delta(load(control/'final.json'), load(treatment/'final.json')))
        guards.append([100*(rate(treatment, suite)-rate(control, suite)) for suite in ('historical', 'original')])
    effects = 100*np.array(effects)
    primary = interval(effects.mean(axis=(0,2)), draws)
    sides = effects.mean(axis=(0,1))
    seeds = effects.mean(axis=(1,2))
    aligned, incoming = np.mean(guards, axis=0)
    advance = bool(primary[0]>=10 and primary[1]>0 and min(sides)>0 and
                   sum(seeds>0)>=2 and min(aligned, incoming)>=-5)
    goal_winners = []
    for name, folder in [('fixed', root)] + [
            (f'{arm}-{seed}', root/arm/str(seed)) for arm in ('parents', *ARMS) for seed in SEEDS]:
        rows = baseline if name=='fixed' else load(folder/'final.json')
        result = metrics(rows, baseline, draws)
        if name.startswith('varied-') and result['goals_pp'][1]>0:
            goal_winners.append(name)
        angle = result['angle_deg']
        summary.append([name, display(result['left_cm']), display(result['right_cm']), display(result['goals_pp']),
                        display(angle) if angle is not None else '—', result['paired_shots']])
        for gap in (1,5,10):
            for bearing in (-30,0,30):
                cell = [r for r in rows if (r['gap_cm'],r['bearing'])==(gap,bearing)]
                assert len(cell)==100
                outcome.append([name, gap, bearing, *[sum(r[k] for r in cell) for k in ('contact','crossing','goal')],
                                mean_dx(cell,1), mean_dx(cell,0), sum(r['rejected'] for r in cell)])
        if name.startswith(ARMS):
            training = load(folder/'training.json')
            for phase, step in enumerate(STEPS):
                dev = load(folder/f'development-{step}.json')
                hard = [r for r in dev if r['gap_cm']==10 and r['bearing']]
                assert len(hard)==40
                progress.append([name, step, sum(r['contact'] for r in hard), sum(r['rejected'] for r in hard)])
                geometry = training['practice_placement'].get(str(phase), {'attempts': 0, 'ranges': {}})
                exposure.append([name, phase+1, geometry['attempts'], *[
                    str(geometry['ranges'].get(k, '—')) for k in ('bearing_deg','gap_m','paddle_x','defender_x')]])
    decision = ('Advance varied placement.' if advance else 'Varied placement missed the advancement criteria.')
    if advance and not goal_winners:
        decision += ' Carry the placement curriculum into a finishing experiment.'
    if not advance:
        decision += ' Review phase contact and command rejections before testing a first-contact reward.'
    lines = ['# Does varied serve placement teach puck approach?', '', decision, '',
             f'On 10 cm offsets, the mean contact effect was {display(primary)} percentage points (paired 95% interval).',
             f'Aligned contact changed by {aligned:+.2f} points and incoming contact in common matches by {incoming:+.2f} points.',
             f'Goal advantage over the fixed stroke was established for {", ".join(goal_winners) or "no varied actor"}.', '',
             *table(['Seed','Left contact effect pp','Right contact effect pp','Mean effect pp'],
                    [[seed, *[f'{x:+.2f}' for x in row], f'{mean:+.2f}'] for seed,row,mean in zip(SEEDS,effects.mean(axis=1),seeds)]),
             '## Approach and finishing', '',
             'Intervals resample whole paddle starts shared across actors. Positive shot-angle change indicates a rightward shift when the defender moves to the left.', '',
             *table(['Controller','Left approach cm','Right approach cm','Offset goal advantage pp','Shot angle change °','Eligible pairs / 450'],summary),
             '## Final outcomes per 100 attempts', '',
             *table(['Controller','Gap cm','Bearing °','Contact','Crossing','Goal','Touch travel X cm','Miss travel X cm','Rejected commands'],outcome),
             '## Development panel', '',
             *table(['Controller','Transitions','10 cm offset contacts / 40','10 cm offset rejected commands'],progress),
             '## Practice placements sampled during training', '',
             *table(['Controller','Phase','Practice starts','Bearing °','Gap m','Paddle X m','Defender X m'],exposure)]
    write(root/'decision.json', dict(advance=advance, primary_pp=primary, sides_pp=sides.tolist(),
                                    seeds_pp=seeds.tolist(), aligned_pp=float(aligned), incoming_pp=float(incoming),
                                    goal_winners=goal_winners))
    (root/'report.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare','baseline','train','report'))
    parser.add_argument('root', type=Path)
    parser.add_argument('source', type=Path)
    parser.add_argument('index', nargs='?', type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == 'report':
        report(args.root)
    else:
        with ProcessPoolExecutor(8, mp_context=mp.get_context('spawn')) as pool:
            if args.stage == 'prepare':
                prepare(args.root, args.source, pool)
            elif args.stage == 'baseline':
                baselines(args.root, args.source, pool, args.index)
            else:
                continuation(args.root, args.index, pool)
