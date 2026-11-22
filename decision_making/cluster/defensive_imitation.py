"""Behavior clone the timed scripted defender and measure matched incoming clears."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from decision_making.hardware.actions import decode_timed_action
from decision_making.hardware.scripted_defender import defender_target
from decision_making.rl.evaluate import load_agent
from decision_making.rl.match_events import MatchEvents
from decision_making.rl.ppo_agent import PPOAgent
from decision_making.rl.supervised import fit_actor
from decision_making.rl.train_ppo import make_env, save_checkpoint
from .moving_defender import SEEDS, STEPS
from .moving_defender_report import table
from .offset_serve import digest
from .offset_serve_report import interval, display
from .timed_reward_study import load, write

SCENARIOS = ('straight', 'bank', 'slow')
DATA_SEED, EVAL_SEED, FOLLOWUP_SEED = 905101000, 905103000, 905105000


def panel(start, count):
    return [dict(seed=start+kind*count+i, scenario=scenario,
                 split=(0 if i < .7*count else 1 if i < .85*count else 2))
            for kind, scenario in enumerate(SCENARIOS) for i in range(count)]


class Teacher:
    def __init__(self, env):
        self.env = env
        model = env.physics.model
        self.radius, self.mallet_radius = (float(model.geom(g).size[0])
                                           for g in ('puck_geom', 'mallet_geom'))
        self.bounds = env.bounds.copy()
        self.bounds[1] = env.length - env.bounds[1, ::-1]
        self.mode = 'defend'

    def action(self, obs):
        env = self.env
        x, y, vx, vy, mx, my = map(float, obs[:6])
        park = (env.center_x, env.length-env.park[1])
        target, self.mode = defender_target((x, env.length-y), (vx, -vy),
                                           (mx, env.length-my), park, self.bounds,
                                           env.width, env.length, env.center_x,
                                           self.radius, self.mallet_radius, self.mode)
        target[1] = env.length-target[1]
        target = np.clip(target, env.bounds[:, 0], env.bounds[:, 1])
        planner = copy(env.motion)
        planner.request = None  # Plan from the current reference even on repeated requests.
        lo, hi = env.arrival_time_range_s
        xy = 2*(target-env.bounds[:, 0])/np.ptp(env.bounds, axis=1)-1
        candidates = list(np.linspace(lo, hi, 32))
        if planner.command(target) and lo <= planner.duration <= hi:
            candidates.insert(0, planner.duration)
        for duration in candidates:
            action = np.asarray([*xy, 0., 0., 2*(duration-lo)/(hi-lo)-1], dtype=np.float32)
            physical = decode_timed_action(action, env.bounds, env.limits.max_speed, env.arrival_time_range_s)
            if copy(env.motion).command(physical):
                return action, physical
        return None, None


def initialize_feed(env, case):
    rng = np.random.default_rng(case['seed'])
    radius = float(env.physics.model.geom('puck_geom').size[0])
    mid = env.length/2
    park_x = rng.uniform(env.bounds[0, 0]+.01, env.bounds[0, 1]-.01)
    scenario = case['scenario']
    if scenario == 'slow':
        x, y = rng.uniform(radius+.03, env.width-radius-.03), rng.uniform(.24, mid-.05)
        vx, vy = 0., rng.uniform(-.06, .06)
    elif scenario == 'straight':
        y = mid+rng.uniform(.07,.15)
        x = rng.uniform(.17, env.width-.17)
        vy = -rng.uniform(.7, 1.5)
        vx = rng.uniform(-.10, .10)
    else:
        y = mid+rng.uniform(.07,.15)
        distance = rng.uniform(.09,.15)
        right = bool(rng.integers(2))
        x = env.width-radius-distance if right else radius+distance
        vy = -rng.uniform(.7,1.5)
        # The unimpeded feed reaches its chosen wall on the robot half.
        vx = distance * abs(vy) / (y-rng.uniform(.40,.56)) * (1 if right else -1)
    env.reset(seed=case['seed'], options=dict(server='robot' if scenario=='slow' else 'opponent',
                                             puck_position=(x,y), puck_velocity=(vx,vy)))
    # Use the ordinary match observation and opening events with an isolated feed.
    park_y = case.get('defense_y', env.park[1])
    if not env.bounds[1, 0] <= park_y <= env.bounds[1, 1]:
        raise ValueError('Defensive line is outside the gantry workspace')
    env.park = (park_x, park_y)
    env.motion.reset(env.park)
    env.physics.reset(puck_position=(x,y), puck_velocity=(vx,vy), mallet_position=env.park,
                      opponent_position=env.opponent_park)
    env.practice = True
    env.episode_seconds = 5.
    return env._observation()


def episode(env, case, agent, collect):
    default_park_y = env.park[1]
    obs = initialize_feed(env, case)
    teacher = Teacher(env) if agent is None or collect else None
    demonstrations = []
    skipped = eligible = 0
    while True:
        action = physical = None
        if teacher is not None:
            eligible += 1
            action, physical = teacher.action(obs)
            skipped += int(action is None)
        if agent is None:
            next_obs, _, terminal, truncated, info = env._step_target(physical)
        else:
            next_obs, _, terminal, truncated, info = env.step(agent.predict(obs))
        if collect and action is not None:
            if agent is None:
                assert info['command_accepted']
            demonstrations.append((obs, action, teacher.mode, info['command_reason']))
        obs = next_obs
        if terminal or truncated or env.events.count['opening_crossing']:
            break
    counts = env.events.count
    result = dict(**case, contact=int(bool(counts['opening_contact'])),
                  clear=int(bool(counts['opening_crossing'])),
                  conceded=int(info['goal']=='robot'), commands=info['command_count'],
                  rejected=info['rejected_commands'], labels=eligible-skipped, skipped=skipped)
    env.park = (env.park[0], default_park_y)
    return result, demonstrations


def shard(job):
    path, cases, teach, collect = job
    torch.set_num_threads(1)
    agent, cfg = load_agent(path)
    env = make_env(cfg)
    try:
        assert env.observation_space.shape == (16,) and env.action_space.shape == (5,)
        assert np.isclose(env.frame_skip*env.dt, .02) and env.command_interval_ms == 20
        env.events = MatchEvents(env)
        return [episode(env, case, None if teach else agent, collect) for case in cases]
    finally:
        env.close()


def run(pool, path, cases, teach=False, collect=False):
    jobs = [(path, cases[i:i+15], teach, collect) for i in range(0, len(cases), 15)]
    outcomes = [row for chunk in pool.map(shard, jobs) for row in chunk]
    assert [row['seed'] for row, _ in outcomes] == [case['seed'] for case in cases]
    return outcomes


def summaries(outcomes):
    return [row for row, _ in outcomes]


def clear(rows):
    return np.array([row['clear'] for row in rows if row['scenario'] != 'slow'])


def prepare(root, moving, varied, pool):
    parents, treatments = {}, {}
    for seed in SEEDS:
        parent = load(moving/'parents'/str(seed)/'manifest.json')
        assert digest(Path(parent['parent'])) == parent['sha256']
        parents[str(seed)] = dict(path=parent['parent'], sha256=parent['sha256'])
        path, = (varied/'varied'/str(seed)).glob(f'*/checkpoints/step_{STEPS[-1]:09d}.pt')
        state = torch.load(path, map_location='cpu', weights_only=False)
        assert state['environment_steps']==STEPS[-1] and state['config']['seed']==seed
        treatments[str(seed)] = dict(path=str(path.resolve()), sha256=digest(path))
    training, evaluation = panel(DATA_SEED, 600), panel(EVAL_SEED, 300)
    assert not {r['seed'] for r in training} & {r['seed'] for r in evaluation}
    path = parents['602']['path']
    subset = [cases for cases in evaluation[::300]]
    for teach in (True, False):
        serial = shard((path, subset, teach, False))
        parallel = list(pool.map(shard, [(path, [case], teach, False) for case in subset]))
        assert serial == [row for group in parallel for row in group]
    write(root/'manifest.json', dict(parents=parents, varied=treatments, training=training, evaluation=evaluation))


def baseline(root, pool, index):
    manifest = load(root/'manifest.json')
    names = ['teacher', *[f'{arm}-{seed}' for arm in ('parents','varied') for seed in SEEDS]]
    name = names[index]
    if name=='teacher':
        record = manifest['parents']['602']
    else:
        arm, seed = name.split('-')
        record = manifest[arm][seed]
    assert digest(Path(record['path'])) == record['sha256']
    write(root/f'{name}.json', summaries(run(pool, record['path'], manifest['evaluation'], teach=name=='teacher')))


def save_dataset(path, episodes):
    rows, frames = zip(*episodes, strict=True)
    observations, actions, ids, splits, scenarios, modes, outcomes = [], [], [], [], [], [], []
    for row, episode_frames in zip(rows, frames, strict=True):
        for observation, action, mode, outcome in episode_frames:
            observations.append(observation)
            actions.append(action)
            ids.append(row['seed'])
            splits.append(row['split'])
            scenarios.append(row['scenario'])
            modes.append(mode)
            outcomes.append(outcome)
    data = dict(observations=np.asarray(observations, dtype=np.float32),
                actions=np.asarray(actions, dtype=np.float32), episode_ids=np.array(ids),
                splits=np.array(splits), scenarios=np.array(scenarios), modes=np.array(modes),
                command_outcomes=np.array(outcomes))
    assert data['observations'].shape == (len(ids), 16) and data['actions'].shape == (len(ids), 5)
    assert all(np.isfinite(data[k]).all() for k in ('observations', 'actions')) and np.max(np.abs(data['actions']))<=1
    split_ids = [set(data['episode_ids'][data['splits']==i]) for i in range(3)]
    assert all(split_ids) and not any(split_ids[i]&split_ids[j] for i in range(3) for j in range(i))
    np.savez_compressed(path, **data)
    write(path.with_suffix('.json'), list(rows))


def collect(root, pool):
    manifest = load(root/'manifest.json')
    teacher = load(root/'teacher.json')
    parent_rate = np.mean([clear(load(root/f'parents-{s}.json')).mean() for s in SEEDS])
    qualification = dict(teacher=float(clear(teacher).mean()), parents=float(parent_rate), label_rates={})
    qualification['passed'] = qualification['teacher'] > qualification['parents']
    if qualification['passed']:
        episodes = run(pool, manifest['parents']['602']['path'], manifest['training'], teach=True, collect=True)
        for scenario in SCENARIOS:
            results = [r for r,_ in episodes if r['scenario']==scenario]
            labels = sum(r['labels'] for r in results)
            qualification['label_rates'][scenario] = labels / (labels+sum(r['skipped'] for r in results))
        print('Demonstration usable-label rates:', qualification['label_rates'], flush=True)
        save_dataset(root/'demonstrations.npz', episodes)
        qualification['dataset_sha256'] = digest(root/'demonstrations.npz')
    write(root/'qualification.json', qualification)


def fit(root, pool, index):
    if not load(root/'qualification.json')['passed']:
        return
    manifest = load(root/'manifest.json')
    seed = SEEDS[index]
    _, cfg = load_agent(manifest['parents'][str(seed)]['path'])
    cfg['environment_kwargs'].pop('practice_placement', None)
    cfg['environment_kwargs'].pop('drill_schedule', None)
    path = root/'clones'/f'{seed}.pt'
    torch.manual_seed(seed)
    agent = PPOAgent(16, 5, cfg)
    with np.load(root/'demonstrations.npz', allow_pickle=False) as data:
        assert digest(root/'demonstrations.npz') == load(root/'qualification.json')['dataset_sha256']
        x, y, splits = (data[k] for k in ('observations', 'actions', 'splits'))
    history = fit_actor(agent, x, y, splits, seed=seed)
    test = splits==2
    with torch.no_grad():
        predictions = torch.tanh(agent.network.actor(torch.from_numpy(x[test]))).numpy()
    history['offline_mse'] = float(np.mean((predictions-y[test])**2))
    history['constant_action_mse'] = float(np.mean((y[splits==0].mean(axis=0)-y[test])**2))
    save_checkpoint(path, agent, cfg, environment_steps=0, update_count=0, best_success_rate=0.,
                    transfer_provenance=dict(kind='supervised_actor_initialization', passed=False))
    history['sha256'] = digest(path)
    write(path.with_suffix('.json'), history)
    write(root/f'clone-{seed}.json', summaries(run(pool, path, manifest['evaluation'])))


def compare(root, clone_names, parent_names, teacher_name):
    arrays = {name: clear(load(root/f'{name}.json')) for name in (*clone_names, *parent_names, teacher_name)}
    clone, parent = [np.mean([arrays[name] for name in group], axis=0) for group in (clone_names, parent_names)]
    teacher = arrays[teacher_name]
    rng = np.random.default_rng(905106000)
    groups = np.arange(len(clone)).reshape(2, -1)
    draws = np.concatenate([rng.choice(g, size=(10000,len(g))) for g in groups], axis=1)
    effect = interval(100*(clone-parent), draws)
    gap = float(100*(teacher.mean()-clone.mean()))
    return dict(advance=bool(effect[0]>=10-1e-9 and effect[1]>0 and gap<=10+1e-9),
                effect_pp=effect, teacher_gap_pp=gap,
                teacher=float(teacher.mean()), parents=float(parent.mean()), clones=float(clone.mean()))


def controller_table(root, names):
    rows = []
    for name in names:
        outcomes = load(root/f'{name}.json')
        for scenario in SCENARIOS:
            group = [r for r in outcomes if r['scenario']==scenario]
            rejected, requested = [sum(r[k] for r in group) for k in ('rejected','commands')]
            rows.append([name, scenario, len(group),
                         *[sum(r[k] for r in group) for k in ('contact','clear','conceded')],
                         f'{rejected}/{requested}', sum(r['skipped'] for r in group)])
    return table(['Controller','Scenario','Feeds','Contacts','Clears','Conceded','Rejected / requested','Skipped teacher commands'], rows)


def report(root):
    q = load(root/'qualification.json')
    parents = [f'parents-{s}' for s in SEEDS]
    clones = [f'clone-{s}' for s in SEEDS]
    names = ['teacher', *parents, *[f'varied-{s}' for s in SEEDS]]
    lines = ['# Can behavior cloning teach air-hockey defense?', '',
             f"The teacher cleared {q['teacher']:.1%} of incoming feeds. The frozen parents averaged {q['parents']:.1%}.", '']
    decision = dict(advance=False, teacher_qualified=q['passed'])
    if q['passed']:
        result = compare(root, clones, parents, 'teacher')
        decision.update(result)
        lines += [f"The clones changed incoming clear rate by {display(result['effect_pp'])} percentage points "
                  f"and finished {result['teacher_gap_pp']:+.2f} points behind the teacher.", '',
                  *table(['Scenario','Usable demonstration labels'],
                         [[k, f'{v:.1%}'] for k,v in q['label_rates'].items()]),
                  *table(['Seed','Offline action MSE','Constant-action MSE'], [
                      [seed, model['offline_mse'], model['constant_action_mse']]
                      for seed in SEEDS for model in [load(root/'clones'/f'{seed}.json')]])]
        names.extend(clones)
    else:
        lines += ['The teacher missed the qualification gate. Diagnose its matched feed outcomes before collecting demonstrations.', '']
    lines += controller_table(root, names)
    write(root/'decision.json', decision)
    (root/'report.md').write_text('\n'.join(lines)+'\n')


def followup(root, pool):
    decision = load(root/'decision.json')
    if not decision['teacher_qualified'] or decision['advance']:
        return
    diagnostics = [load(root/'clones'/f'{seed}.json') for seed in SEEDS]
    if sum(m['offline_mse'] < m['constant_action_mse'] for m in diagnostics) < 2:
        return
    manifest = load(root/'manifest.json')
    cases = panel(FOLLOWUP_SEED, 300)
    fresh = panel(FOLLOWUP_SEED+1000, 300)
    followup_manifest = dict(training=cases, evaluation=fresh,
                             selection='at least two clones beat the constant-action offline benchmark')
    write(root/'followup_manifest.json', followup_manifest)
    with np.load(root/'demonstrations.npz', allow_pickle=False) as data:
        x, y, splits = (data[k] for k in ('observations', 'actions', 'splits'))
    parents, clones = [], []
    for seed in SEEDS:
        parent = f'followup-parent-{seed}'
        path = manifest['parents'][str(seed)]['path']
        write(root/f'{parent}.json', summaries(run(pool, path, fresh)))
        parents.append(parent)
        original = root/'clones'/f'{seed}.pt'
        agent, cfg = load_agent(original)
        episodes = run(pool, original, [r for r in cases if r['split']==0], collect=True)
        frames = [frame for _, frames in episodes for frame in frames]
        assert frames
        extra_x, extra_y, _, _ = zip(*frames, strict=True)
        stem = f'followup-clone-{seed}'
        np.savez_compressed(root/f'{stem}-labels.npz', observations=np.array(extra_x), actions=np.array(extra_y))
        history = fit_actor(agent, np.concatenate((x, extra_x)), np.concatenate((y, extra_y)),
                            np.concatenate((splits, np.zeros(len(frames), dtype=int))), seed=seed+1)
        path = root/'clones'/f'{stem}.pt'
        save_checkpoint(path, agent, cfg, environment_steps=0, update_count=0, best_success_rate=0.,
                        transfer_provenance=dict(kind='supervised_actor_initialization', passed=False))
        write(path.with_suffix('.json'), history)
        write(root/f'{stem}.json', summaries(run(pool, path, fresh)))
        clones.append(stem)
    teacher = 'followup-teacher'
    write(root/f'{teacher}.json', summaries(run(pool, manifest['parents']['602']['path'], fresh, teach=True)))
    decision['followup'] = compare(root, clones, parents, teacher)
    write(root/'decision.json', decision)
    with (root/'report.md').open('a') as report_file:
        result = decision['followup']
        report_file.write(f"\n## Learner-state imitation follow-up\n\n"
                          f"The incoming clear effect on fresh trials was {display(result['effect_pp'])} percentage points.\n\n"
                          + '\n'.join(controller_table(root, [teacher, *parents, *clones])))


def approve(root):
    decision = load(root/'decision.json')
    if not (decision['advance'] or decision.get('followup', {}).get('advance')):
        return
    selected = 'clone' if decision['advance'] else 'followup-clone'
    for seed in SEEDS:
        name = str(seed) if selected=='clone' else f'{selected}-{seed}'
        source = root/'clones'/f'{name}.pt'
        agent, cfg = load_agent(source)
        save_checkpoint(root/'qualified'/f'{seed}.pt', agent, cfg, environment_steps=0, update_count=0,
                        best_success_rate=0., transfer_provenance=dict(
                            kind='supervised_actor_initialization', passed=True,
                            source_sha256=digest(source), qualification_sha256=digest(root/'decision.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare','baseline','collect','fit','report','finish'))
    parser.add_argument('root', type=Path)
    parser.add_argument('moving', type=Path)
    parser.add_argument('varied', type=Path)
    parser.add_argument('index', type=int, nargs='?', default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with ProcessPoolExecutor(8, mp_context=mp.get_context('spawn')) as pool:
        if args.stage=='prepare':
            prepare(args.root, args.moving, args.varied, pool)
        elif args.stage=='baseline':
            baseline(args.root, pool, args.index)
        elif args.stage=='collect':
            collect(args.root, pool)
        elif args.stage=='fit':
            fit(args.root, pool, args.index)
        elif args.stage=='report':
            report(args.root)
        else:
            followup(args.root, pool)
            approve(args.root)
