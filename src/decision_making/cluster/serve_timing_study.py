# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Frozen timing replays, paired serve curriculum training, and held-out comparison."""
import argparse
from collections import Counter
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import math
from pathlib import Path

import torch

from .timed_reward_study import SERVERS, SUITES, load, write
from decision_making.rl.evaluate import load_agent
from decision_making.rl.match_events import MatchEvents
from decision_making.rl.train_ppo import make_env, train

INTERVALS = (20, 40, 80)
SEEDS = (601, 602, 603)
TRAIN_EVAL = 735400000
LIVE_TEST = 735401000
SERVE_TEST = 735402000


def evaluate_suite(agent, cfg, start, practice=False, indices=range(100), traces=False, drill_speed=0., record_positions=False):
    """Play the selected suite episodes (two per seed) and return per-episode event counts."""
    env = make_env(cfg)
    env.events = MatchEvents(env, traces=traces)
    rows = []
    try:
        # Episode i uses seed start + i//2, alternating server or defender side
        for i in indices:
            seed = start+i//2
            side = SERVERS[i%2]
            opts = dict(server=side)
            # Serve practice: the robot serves against a defender on the left or right
            if practice:
                side = ('left','right')[i%2]
                opts = dict(serve_practice=True, defender_side=side, drill_speed=drill_speed)
            obs, _ = env.reset(seed=seed, options=opts)
            # Remember the starting puck and opponent positions
            if record_positions:
                initial = env.physics.get_state()
                positions = [initial[k] for k in ('puck_x', 'puck_y', 'opponent_x', 'opponent_y')]
                max_motion = 0.
            opening_robot_goal = False
            first_rally = True
            # Step the policy until the episode ends
            while True:
                obs, _, terminal, truncated, info = env.step(agent.predict(obs))
                # Track how far the practice defender strays from its start
                if record_positions and practice:
                    state = info['state']
                    max_motion = max(max_motion, math.hypot(state['opponent_x'] - positions[2],
                                                            state['opponent_y'] - positions[3]))
                # First goal: note whether the robot scored off its own serve
                if first_rally and info['goal'] is not None:
                    opening_robot_goal = side == 'robot' and info['goal'] == 'opponent'
                    first_rally = False
                if terminal or truncated:  # episode over
                    break
            counts = env.events.count.copy()
            counts.update(games=1, wins=int(info['outcome']=='win'), draws=int(info['outcome']=='draw'),
                          goals=info['goals_scored'], conceded=info['goals_conceded'],
                          commands=info['command_count'], held=info['held_commands'], rejected=info['rejected_commands'])
            row = dict(seed=seed, side=side, counts=dict(counts))
            # Optional extras: positions, defender motion, opening goal, traces
            if record_positions:
                row['initial_positions'] = positions
                if practice:  # defender motion only exists in practice
                    row['max_defender_displacement'] = max_motion
            if not practice:  # live games record the opening goal
                row['opening_robot_goal'] = opening_robot_goal
            if traces:  # attach event traces when requested
                row['traces'] = env.events.samples
            rows.append(row)
    finally:
        env.close()
    return rows


def totals(rows, side=None):
    """Sum event counts over episodes, optionally for one side only."""
    result = Counter()
    for row in rows:  # each episode
        if side is None or row['side']==side:  # matching side, or all
            result.update(row['counts'])
    return result


def timing(root, source, index):
    """Replay one frozen baseline actor at one command interval (one Slurm array task)."""
    ms, actor = INTERVALS[index//3], index%3
    agent, cfg = load_agent(source/'baseline'/f'actor_{actor}.pt')
    cfg['environment_kwargs']['command_interval_ms'] = ms
    rows = evaluate_suite(agent,cfg,SUITES['baseline'])
    # At the original 20 ms the replay must match the archived diagnosis
    if ms == 20:
        ref = load(source/'diagnosis'/f'actor_{actor}.json')
        for side in SERVERS:  # each server side
            actual = totals(rows,side)
            for key, expected in ref['by_server'][side].items():  # each archived count
                if not math.isclose(actual[key],expected,abs_tol=1e-8):
                    raise ValueError(f'Baseline mismatch {actor} {side} {key}: {actual[key]} vs {expected}')
    write(root/'timing'/f'{ms}_{actor}.json',rows)


def rate(c, name, denom):
    """Ratio of two counts, or 0 when the denominator is zero."""
    return c[name]/c[denom] if c[denom] else 0.


def select(root):
    """Pick the command interval that improves incoming touches without hurting serves, and write the table."""
    stats = {}
    lines =['# Frozen timing replay', '', '| ms | Actor | Incoming touches / deliveries | Serve crossings / serves | First-contact paddle m/s | Post-contact puck m/s | Direct shots | Goals for / against | Attempted / accepted / held / rejected |',
             '|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    # Pool the three actors at each interval
    for ms in INTERVALS:
        own, incoming = Counter(), Counter()
        rates = []
        for actor in range(3):  # each baseline actor
            rows = load(root/'timing'/f'{ms}_{actor}.json')
            r,o,c = totals(rows,'robot'),totals(rows,'opponent'),totals(rows)
            own.update(r)
            incoming.update(o)
            rates.append(rate(o,'opening_contact','opening_opportunity'))
            lines.append(f"| {ms} | {actor} | {o['opening_contact']}/{o['opening_opportunity']} | {r['opening_crossing']}/{r['games']} | {rate(c,'first_paddle_speed_sum','opening_contact'):.3f} | {rate(c,'contact_speed_sum','contacts'):.3f} | {c['direct']} | {c['goals']}/{c['conceded']} | {c['commands']}/{c['accepted']}/{c['held']}/{c['rejected']} |")
        stats[ms] = (rate(incoming,'opening_contact','opening_opportunity'),rate(own,'opening_crossing','games'),rates)
    base, serve, actors = stats[20]
    qualified = [ms for ms in (40,80) if stats[ms][0]-base >= .05-1e-10 and stats[ms][1]-serve >= -.05-1e-10
                 and sum(a>b for a,b in zip(stats[ms][2],actors)) >= 2]
    selected = max(qualified,key=lambda m:stats[m][0]) if qualified else 20
    write(root/'timing_selection.json',dict(interval_ms=selected,summary=stats))
    lines.extend(['',f'Selected command interval: {selected} ms.'])
    (root/'timing.md').write_text('\n'.join(lines)+'\n')


def heldout_shard(job):
    """Evaluate one slice of a held-out suite (practice, original or stronger opponent) in a worker."""
    checkpoint, suite, indices = job
    torch.set_num_threads(1)
    agent, cfg = load_agent(checkpoint)
    # Stronger opponent: 25% more speed and acceleration
    if suite == 'stronger':
        for key in ('opponent_speed', 'opponent_acceleration'):  # scale both limits
            cfg['environment_kwargs'][key] *= 1.25
    practice = suite == 'practice'
    return evaluate_suite(agent, cfg, SERVE_TEST if practice else LIVE_TEST, practice, indices)


def run_arm(root, source, index):
    """Train one control or serve-curriculum seed (resuming a finished run), then evaluate its held-out suites."""
    practice = index >= 3
    seed = SEEDS[index%3]
    folder = root/('curriculum' if practice else 'control')/str(seed)
    cfg = deepcopy(load(source/'study.json')['config'])
    cfg['execution'] = dict(rollout_workers=4, evaluation_workers=8)
    cfg['seed'] = seed
    cfg['training'].update(total_steps=1000000,evaluation_seed_start=TRAIN_EVAL,evaluation_episodes=100)
    cfg['curriculum']['reference_steps'] = 1000000
    cfg['environment_kwargs'].update(command_interval_ms=load(root/'timing_selection.json')['interval_ms'],
                                    rejection_penalty_per_second=.5, serve_curriculum=practice)
    completed = sorted(folder.glob('*/summary.json'))
    # Reuse a finished run only if it used this exact config and step budget
    if completed:
        run = completed[-1].parent
        if load(run/'config.json') != cfg or load(completed[-1])['environment_steps'] != 1000000:
            raise ValueError('Existing run differs from study')
    else:
        run = train(cfg,output_root=folder)
    checkpoint = run/'checkpoints/latest.pt'
    with ProcessPoolExecutor(max_workers=8, mp_context=mp.get_context('spawn')) as pool:
        # Evaluate each held-out suite once, in 13-episode shards
        for suite in ('practice','original','stronger'):
            output = folder/(suite+'.json')
            if output.exists():  # already evaluated
                continue
            jobs = [(checkpoint,suite,range(start,min(100,start+13))) for start in range(0,100,13)]
            rows = [row for shard in pool.map(heldout_shard,jobs) for row in shard]
            write(output,rows)


def report(root):
    """Compare control and curriculum arms on held-out suites and decide whether the curriculum advances."""
    data = {}
    practice_goals = Counter()
    usage = []
    practice_counts = {}
    lines = ['# Curriculum evaluation', '', '| Arm | Seed | Suite | Goals / games | Wins | Conceded | Incoming touches / deliveries | Direct shots / game | Aimed open / projected |',
             '|---|---:|---|---:|---:|---:|---:|---:|---:|']
    # Every arm and seed
    for arm in ('control','curriculum'):
        data[arm] = []
        for seed in SEEDS:  # each paired seed
            folder = root/arm/str(seed)
            summary, = folder.glob('*/summary.json')
            modes = load(summary)['episode_modes']
            # Training must have used the full step budget
            if sum(mode['transitions'] for mode in modes.values()) != 1000000:
                raise ValueError(f'Incomplete training at {folder}')
            usage.append((arm,seed,modes))
            for suite in ('practice','original','stronger'):  # each held-out suite
                rows = load(root/arm/str(seed)/(suite+'.json'))
                c,o = totals(rows),totals(rows,'opponent')
                if suite=='practice':  # keep practice goals for the follow-up advice
                    practice_goals[arm] += c['goals']
                    practice_counts[(arm,seed)] = c
                if suite=='original':  # the original suite decides advancement
                    data[arm].append((c,o))
                incoming = f"{o['opening_contact']}/{o['opening_opportunity']}" if suite != 'practice' else '—'
                aimed_open = f"{c['aimed_open']}/{c['projected_shots']}" if suite == 'practice' else '—'
                lines.append(f"| {arm} | {seed} | {suite} | {c['goals']}/{c['games']} | {c['wins']} | {c['conceded']} | {incoming} | {rate(c,'direct','games'):.3f} | {aimed_open} |")
    base, curr = data['control'], data['curriculum']
    def pooled(arm, column):
        """Sum one column (all episodes or opponent-served) across an arm's seeds."""
        return sum((x[column] for x in arm),Counter())
    improved = sum(a[0]['goals']>b[0]['goals'] for a,b in zip(curr,base))
    incoming_delta = rate(pooled(curr,1),'opening_contact','opening_opportunity')-rate(pooled(base,1),'opening_contact','opening_opportunity')
    advance = improved>=2 and pooled(curr,0)['wins']>=pooled(base,0)['wins'] and incoming_delta>=-.05-1e-10
    lines.extend(['',f'Advance curriculum: {advance}. Improved scoring for {improved}/3 paired seeds. Incoming-contact rate difference: {incoming_delta:+.1%}.'])
    # If it did not advance, suggest a next step from practice scoring
    if not advance and practice_goals['curriculum'] == 0:
        lines.append('Inspect strike direction, paddle speed, and requested arrival time in the practice episodes.')
    elif not advance and practice_goals['curriculum'] > practice_goals['control']:
        lines.append('Test a progression from stationary defense to moving defense.')
    lines.extend(['', '| Arm | Seed | Practice starts | Practice transitions | Live starts | Live transitions |',
                  '|---|---:|---:|---:|---:|---:|'])
    # Practice versus live training usage per run
    for arm,seed,modes in usage:
        practice,live = modes['practice'],modes['live']
        lines.append(f"| {arm} | {seed} | {practice['attempts']} | {practice['transitions']} | {live['attempts']} | {live['transitions']} |")
    lines.extend(['', '| Practice arm | Seed | Touched / serves | First-contact paddle m/s | Mean accepted arrival at first contact (s) | Direct / crossings | Bank goals |',
                  '|---|---:|---:|---:|---:|---:|---:|'])
    # Serve-practice details per run
    for (arm,seed), c in practice_counts.items():
        arrival = f"{rate(c,'first_arrival_sum','timed_first_contacts'):.3f}" if c['timed_first_contacts'] else '—'
        speed = f"{rate(c,'first_paddle_speed_sum','opening_contact'):.3f}" if c['opening_contact'] else '—'
        lines.append(f"| {arm} | {seed} | {c['opening_contact']}/{c['games']} | {speed} | {arrival} | {c['direct']}/{c['crossing']} | {c['bank_goals']} |")
    (root/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    """Dispatch a study stage, including the retention and late-practice follow-ups."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('timing','select','train','report','retention','retention-report','continue-practice','continuation-report'))
    parser.add_argument('root',type=Path)
    parser.add_argument('source',type=Path)
    parser.add_argument('index',type=int,nargs='?',default=0)
    a = parser.parse_args()
    torch.set_num_threads(1)
    # Route each stage to its function; follow-up studies live in other modules
    if a.stage in ('continue-practice','continuation-report'):
        from .late_practice import run, report as continuation_report
        if a.stage == 'continue-practice':  # run one task, or report
            run(a.root,a.source,a.index)
        else:
            continuation_report(a.root)
    elif a.stage in ('retention','retention-report'):
        from .serve_retention import replay, report_retention
        if a.stage == 'retention':  # replay one task, or report
            replay(a.root, a.source, a.index)
        else:
            report_retention(a.root)
    elif a.stage=='timing':
        timing(a.root,a.source,a.index)
    elif a.stage=='select':
        select(a.root)
    elif a.stage=='train':
        run_arm(a.root,a.source,a.index)
    else:
        report(a.root)


# Run as a script
if __name__=='__main__':
    main()
