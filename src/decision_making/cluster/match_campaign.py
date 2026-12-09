# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Optional scripted-match campaign stages and branch comparison reports."""
import copy
from pathlib import Path

from .experiments import REPO, read, initialization, ranked_candidates, write

STAGES = ('match-pilot', 'match-search', 'match-confirm', 'match-pool', 'match-test')


def resolve_match(c):
    """Expand opt-in match settings from the selected return preset."""
    from decision_making.rl.train_ppo import _resolve_config
    from .pool import validate_interface
    override = c['match']
    # match is either true (defaults) or a dict of overrides
    if override is not True and not isinstance(override, dict):
        raise ValueError('match must be true or a configuration object')
    override = {} if override is True else override
    stage = copy.deepcopy(c['return'])
    config = read(REPO / 'decision_making/rl/configs/match_2d.json')
    source = c['return']['config']
    # Inherit the return stage's gantry limits, workspace and action interface
    for key in ('limits', 'workspace', 'frame_skip', 'action_mode', 'arrival_time_range_s'):
        if key in source['environment_kwargs']:
            config['environment_kwargs'][key] = copy.deepcopy(source['environment_kwargs'][key])
    # Velocity interfaces also carry over their version and workers
    if source['interface_version'] in (5, 6):
        config['interface_version'] = source['interface_version']
        config['execution'] = copy.deepcopy(source.get('execution', {}))
        config['training']['evaluate_every_updates'] = 10
    config['environment_kwargs']['vary_serves'] = True
    from decision_making.rl.curriculum import preset
    config['curriculum'] = preset('match_2d', config['training']['total_steps'])
    stage['config'] = config
    stage['selection'] = dict(min_win_rate=.5, tolerance=.05,
                              min_size=stage['selection']['min_size'], max_size=stage['selection']['max_size'])
    stage.update(copy.deepcopy(override))
    # Overrides may name config or space files by path
    if isinstance(stage['config'], str):
        stage['config'] = read(REPO / stage['config'])
    if isinstance(stage['space'], str):
        stage['space'] = read(REPO / stage['space'])
    stage['config'] = _resolve_config(stage['config'])
    # Must be the match environment
    if stage['config']['environment'] != 'match_2d':
        raise ValueError('match requires match_2d')
    validate_interface(stage['config'], stage['config'])
    from decision_making.rl.train_ppo import make_env
    from decision_making.rl.transfer import planned_xy_adapter
    a, b = make_env(source), make_env(stage['config'])
    try:
        planned_xy_adapter(source, stage['config'], a, b)
    finally:
        a.close()
        b.close()
    # Search and confirm budgets must be positive integers
    for key in ('search_trials', 'scratch_trials', 'search_steps', 'confirm_steps', 'top_k', 'scratch_top_k'):
        if type(stage[key]) is not int or stage[key] < 1:
            raise ValueError(f'match.{key} must be positive')
    rules = stage['selection']
    # Win-rate and tolerance in [0, 1]; pool size bounds ordered
    if (not 0 <= rules['min_win_rate'] <= 1 or not 0 <= rules['tolerance'] <= 1
            or not 0 < rules['min_size'] <= rules['max_size']):
        raise ValueError('Invalid match selection rules')
    c['match'] = stage


def parents(c, root):
    """Return parents for the match stages: an imported pool or this campaign's return pool."""
    from .campaign import stage_result
    # Imported-pool campaigns read their snapshot
    if c.get('workflow', {}).get('target') == 'match':
        pool = read(root / 'imported_parents/pool.json')
        return pool['selected']
    return stage_result(root, 'pool')['candidates']


def tasks(c, root, stage):
    """Build a match stage's tasks, transferring from return parents and from scratch."""
    from .campaign import stage_result, task_config
    # Match settings must have been enabled when the campaign was created
    if 'match' not in c:
        raise ValueError('Enable match configuration in a new campaign first')
    # Scratch-only match campaigns have their own tasks
    if c.get('workflow', {}).get('type') == 'match-scratch':
        return scratch_tasks(c, root, stage)
    imported = c.get('workflow', {}).get('target') == 'match'
    # Pilot waits for the return test; later stages need the previous match stage
    if stage == 'match-pilot' and not imported:
        stage_result(root, 'test')
    elif stage != 'match-pilot':
        previous = stage_result(root, STAGES[STAGES.index(stage)-1])
    settings = c['match']
    def train(init, steps, seed, template=None):
        """Make one match training task."""
        return dict(kind='train', config=task_config(c, 'match', steps, seed, template), initialization=init)
    # Pilot and search start from the sorted return parents
    if stage in ('match-pilot', 'match-search'):
        sources = sorted(parents(c, root), key=lambda p: p['id'])
        # Need at least one return parent
        if not sources:
            raise ValueError('No qualifying return parents')
        # Pilot: one scratch run and one transfer from the first parent
        if stage == 'match-pilot':
            return [train(initialization(), c['pilot_steps'], c['search_seed']),
                    train(initialization(sources[0]['checkpoint'], c['reset_exploration']),
                          c['pilot_steps'], c['search_seed'])]
        result = []
        # One sweep per parent plus one from scratch
        for init in [initialization(p['checkpoint'], c['reset_exploration']) for p in sources] + [initialization()]:
            transfer = init['mode'] == 'transfer'
            space = {k: v for k, v in settings['space'].items() if not transfer or not k.startswith('network.')}
            result.append(dict(kind='sweep', config=task_config(c, 'match', settings['search_steps'], c['search_seed']),
                               initialization=init, space=space,
                               trials=settings['search_trials' if transfer else 'scratch_trials']))
        return result
    # Confirm the top transfer and top scratch configs on every seed
    if stage == 'match-confirm':
        selected = []
        # Rank each branch separately
        for mode, key in (('transfer', 'top_k'), ('scratch', 'scratch_top_k')):
            branch = [p for p in previous['candidates'] if p['initialization']['mode'] == mode]
            # Both branches must have results
            if not branch:
                raise ValueError('Both transfer and scratch results are required')
            selected.extend(ranked_candidates(branch, settings[key]))
        return [dict(train(p['initialization'], settings['confirm_steps'], seed, p['config']), selected_from=p['id'])
                for p in selected for seed in c['confirmation_seeds']]
    candidates = previous['candidates']
    # Testing needs a selected pool
    if stage == 'match-test' and not candidates:
        raise ValueError('No selected match policies to test')
    return [dict(kind='evaluate', candidates=candidates, config=settings['config'],
                 suite=c['evaluation']['test' if stage == 'match-test' else 'validation'], probes=stage != 'match-test')]


def comparison(candidates):
    """Keep both branches visible, including candidates excluded from the pool."""
    result = {}
    # One list per branch
    for mode in ('transfer', 'scratch'):
        rows = []
        # Each candidate's metrics, starting evaluation and learning curve
        for c in candidates:
            # Skip the other branch
            if c['initialization']['mode'] != mode:
                continue
            run = Path(c['run_directory'])
            provenance = read(run / 'transfer.json') if (run / 'transfer.json').exists() else None
            rows.append(dict(id=c['id'], metrics=c.get('validation', c['metrics']),
                initialization_evaluation=(provenance['evaluation'] if provenance else
                    read(run / 'initial_evaluation.json') if (run / 'initial_evaluation.json').exists() else None),
                learning_curve=str(run / 'metrics.csv'), inherited_steps=c['inherited_steps'],
                newly_trained_steps=c.get('newly_trained_steps', c['target_steps'])))
        result[mode] = rows
    return result


def collect(c, root, stage, outputs):
    """Collect a match stage: export the pool, record the test, or total training."""
    from .campaign import stage_result, training_collection
    from .pool import export_pool
    # Scratch-only match campaigns collect separately
    if c.get('workflow', {}).get('type') == 'match-scratch':
        return collect_scratch(c, root, stage, outputs)
    directory = root / stage
    # Pool, test, or a training stage
    if stage == 'match-pool':
        evaluation = outputs[0]['evaluation']
        destination = directory / 'export'
        pool = read(destination / 'pool.json') if destination.exists() else export_pool(evaluation, c['match']['selection'], destination)
        result = dict(format_version=1, stage=stage, candidates=pool['selected'],
                      target_met=pool['target_met'], pool=str(destination / 'pool.json'))
        write(directory / 'comparison.json', comparison(evaluation['candidates']))
    elif stage == 'match-test':
        from .experiments import checksum
        frozen = stage_result(root, 'match-pool')
        result = dict(format_version=1, stage=stage, candidates=frozen['candidates'],
                      test_evaluation=outputs[0]['evaluation'], selected_pool_sha256=checksum(Path(frozen['pool'])))
        write(directory / 'test_report.json', result)
    else:
        result = training_collection(stage, [p for output in outputs for p in output['candidates']])
        write(directory / 'comparison.json', comparison(result['candidates']))
    return result



def resolve_scratch(c):
    """Validate the opt-in research workflow without requiring upstream stages."""
    from decision_making.rl.train_ppo import _resolve_config
    from .pool import validate_interface
    m = c['match']
    m['config'] = _resolve_config(m['config'])
    # Must be the match environment with the standard stage order
    if m['config']['environment'] != 'match_2d':
        raise ValueError('Scratch matches require match_2d')
    if c['workflow'].get('stages') != list(STAGES):
        raise ValueError('Scratch match stages must use the canonical order')
    validate_interface(m['config'], m['config'])
    seeds = m['search_seeds']
    # Search seeds: unique, 32-bit, and unused by confirmation
    if (not seeds or len(set(seeds)) != len(seeds)
            or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds)
            or set(seeds) & set(c['confirmation_seeds'])):
        raise ValueError('Search seeds must be unique and disjoint from confirmation')
    # Budgets must be positive integers
    for key in ('search_steps', 'confirm_steps', 'top_k'):
        if type(m[key]) is not int or m[key] < 1:
            raise ValueError(f'Invalid match.{key}')
    # Optional settings: evaluation interval, ranking metric, per-actor evaluation
    if 'evaluation_interval_steps' in m and (type(m['evaluation_interval_steps']) is not int or m['evaluation_interval_steps'] < 1):
        raise ValueError('Invalid evaluation interval')
    if m.get('ranking_metric', 'success_rate') not in ('success_rate', 'mean_score_difference'):
        raise ValueError('Unknown scratch-match ranking metric')
    if 'evaluate_per_actor' in m and type(m['evaluate_per_actor']) is not bool:
        raise ValueError('evaluate_per_actor must be a boolean')
    recipes = m['recipes']
    # Unique recipe IDs and no more finalists than recipes
    if not recipes or len({r['id'] for r in recipes}) != len(recipes) or m['top_k'] > len(recipes):
        raise ValueError('Invalid recipe IDs or finalist count')
    # Each recipe has exactly id/ppo/network and must resolve
    for recipe in recipes:
        if set(recipe) != {'id', 'ppo', 'network'} or not isinstance(recipe['id'], str):
            raise ValueError('Recipes require id, ppo and network')
        _resolve_config(dict(m['config'], ppo=recipe['ppo'], network=recipe['network']))


def rank_recipes(candidates, seeds, metric_key='metrics', primary='success_rate'):
    """Rank complete seed groups; never select the luckiest individual seed."""
    import math
    groups = {}
    # Group runs by recipe
    for candidate in candidates:
        groups.setdefault(candidate['recipe_id'], []).append(candidate)
    # Nothing to rank
    if not groups:
        raise ValueError('No recipe results')
    ranking = []
    # Average each recipe's finite metrics over its seeds
    for recipe_id, rows in groups.items():
        # Every seed exactly once
        if len(rows) != len(seeds) or {r['seed'] for r in rows} != set(seeds):
            raise ValueError(f'Incomplete or duplicate seed group: {recipe_id}')
        metrics = [r[metric_key] for r in rows]
        common = set.intersection(*(set(m) for m in metrics))
        means = {k: sum(m[k] for m in metrics)/len(metrics) for k in common
                 if all(type(m[k]) in (int, float) and math.isfinite(m[k]) for m in metrics)}
        # Both ranking metrics must be available
        if not {'success_rate', 'mean_score_difference'} <= means.keys():
            raise ValueError('Missing finite match ranking metrics')
        ranking.append(dict(recipe_id=recipe_id, seeds=sorted(seeds), mean_metrics=means,
                            candidate_ids=sorted(r['id'] for r in rows)))
    secondary = 'success_rate' if primary == 'mean_score_difference' else 'mean_score_difference'
    return sorted(ranking, key=lambda r: (-r['mean_metrics'][primary],
                  -r['mean_metrics'][secondary], r['recipe_id']))


def scratch_tasks(c, root, stage):
    """Build scratch-match tasks: pilot, recipe x seed search, top-k confirm, then evaluation."""
    from .campaign import stage_result, task_config
    m = c['match']
    previous = stage_result(root, STAGES[STAGES.index(stage)-1]) if stage != STAGES[0] else None
    def train(recipe, seed, steps, role):
        """Make one from-scratch training task for a recipe and seed."""
        template = copy.deepcopy(dict(m['config'], ppo=recipe['ppo'], network=recipe['network']))
        # Convert the step-based evaluation interval to PPO updates
        if 'evaluation_interval_steps' in m:
            import math
            template['training']['evaluate_every_updates'] = math.ceil(m['evaluation_interval_steps'] / recipe['ppo']['rollout_steps'])
        return dict(kind='train', config=task_config(c, 'match', steps, seed, template),
                    initialization=initialization(), recipe_id=recipe['id'], seed=seed,
                    seed_role=role, condition=m['config']['environment_kwargs']['action_mode'])
    # Pilot: first recipe, one short run
    if stage == 'match-pilot':
        return [train(m['recipes'][0], c['search_seed'], c['pilot_steps'], 'pilot')]
    # Search: every recipe on every search seed
    if stage == 'match-search':
        return [dict(train(r, seed, m['search_steps'], 'tuning'), trial_index=i, search_branch=0)
                for i, (r, seed) in enumerate((r, seed) for r in m['recipes'] for seed in m['search_seeds'])]
    # Confirm: top-k recipes on the confirmation seeds
    if stage == 'match-confirm':
        chosen = {r['recipe_id'] for r in previous['ranking'][:m['top_k']]}
        return [train(r, seed, m['confirm_steps'], 'confirmation')
                for r in m['recipes'] if r['id'] in chosen for seed in c['confirmation_seeds']]
    candidates = previous['candidates']
    groups = [[candidate] for candidate in candidates] if m.get('evaluate_per_actor') else [candidates]
    return [dict(kind='evaluate', candidates=group, config=m['config'],
                 suite=c['evaluation']['test' if stage == 'match-test' else 'validation'], probes=False)
            for group in groups]


def collect_scratch(c, root, stage, outputs):
    """Collect a scratch-match stage: rank recipes, export the winning recipe's actors, or record the test."""
    from .campaign import training_collection, stage_result
    from .experiments import checksum
    import shutil
    directory = root / stage
    primary = c['match'].get('ranking_metric', 'success_rate')
    from .incoming_ablation import write_comparison
    # Training stages: total cost and rank recipe groups
    if stage in ('match-pilot', 'match-search', 'match-confirm'):
        candidates = [p for out in outputs for p in out['candidates']]
        result = training_collection(stage, candidates)
        # Pilot is not ranked
        if stage != 'match-pilot':
            expected = ({r['id'] for r in c['match']['recipes']} if stage == 'match-search' else
                        {r['recipe_id'] for r in stage_result(root, 'match-search')['ranking'][:c['match']['top_k']]})
            # Exactly the expected recipes must be present
            if {p['recipe_id'] for p in candidates} != expected:
                raise ValueError('Missing or unexpected recipe groups')
            result['ranking'] = rank_recipes(candidates, c['match']['search_seeds']
                                            if stage == 'match-search' else c['confirmation_seeds'],
                                            primary=primary)
        write(directory / 'comparison.json', dict(comparison(candidates), ranking=result.get('ranking')))
        # Reward-ablation campaigns also report against the original search
        if stage == 'match-search' and 'reward_ablation' in c:
            write_comparison(c, directory, stage, result)
        return result
    evaluation = outputs[0]['evaluation']
    # Merge one-actor evaluation tasks into a single report
    if c['match'].get('evaluate_per_actor'):
        reports = [item['evaluation'] for item in outputs]
        # All tasks must share suite and config, one actor each
        if any(r['suite'] != evaluation['suite'] or r['config'] != evaluation['config'] or
               len(r['candidates']) != 1 for r in reports):
            raise ValueError('Inconsistent per-actor evaluation suite or candidate count')
        candidates = sorted((r['candidates'][0] for r in reports), key=lambda p: p['id'])
        evaluation = dict(evaluation, candidates=candidates,
                          distances=[[0.] * len(candidates) for _ in candidates])
    previous = stage_result(root, 'match-confirm' if stage == 'match-pool' else 'match-pool')
    # Evaluated actors must be exactly the previous stage's, unchanged
    if sorted(p['id'] for p in evaluation['candidates']) != sorted(p['id'] for p in previous['candidates']):
        raise ValueError('Evaluation candidate coverage changed')
    expected_hashes = {p['id']: p['checkpoint_sha256'] for p in previous['candidates']}
    if any(p['checkpoint_sha256'] != expected_hashes[p['id']] for p in evaluation['candidates']):
        raise ValueError('Evaluation checkpoint identity changed')
    ranking = rank_recipes(evaluation['candidates'], c['confirmation_seeds'], 'validation', primary)
    result = dict(format_version=1, stage=stage, execution_complete=True, ranking=ranking,
                  qualification_status='not assessed', research_only=True)
    # Pool: export the top recipe's actors; test: record the held-out result
    if stage == 'match-pool':
        selected = [copy.deepcopy(p) for p in evaluation['candidates'] if p['recipe_id'] == ranking[0]['recipe_id']]
        destination = directory / 'export'
        destination.mkdir(exist_ok=True)
        # Copy each selected actor and verify the copy
        for index, p in enumerate(selected):
            checkpoint = destination / f'actor_{index}.pt'
            shutil.copy2(p['checkpoint'], checkpoint)
            if checksum(checkpoint) != p['checkpoint_sha256']:  # Copy must match the original
                raise ValueError('Selected actor checksum mismatch')
            p['original_checkpoint'] = p['checkpoint']
            p['checkpoint'] = str(checkpoint.resolve())
        pool_path = destination / 'pool.json'
        write(pool_path, dict(selected=selected, research_only=True, qualification_status='not assessed'))
        result.update(candidates=selected, pool=str(pool_path.resolve()), evaluation=evaluation)
    else:
        frozen = stage_result(root, 'match-pool')
        result.update(candidates=frozen['candidates'], test_evaluation=evaluation,
                      selected_pool_sha256=checksum(Path(frozen['pool'])))
        # Reward-ablation campaigns also compare held-out results
        if 'reward_ablation' in c:
            write_comparison(c, directory, stage, result)
        write(directory / 'test_report.json', result)
    write(directory / 'comparison.json', dict(comparison(evaluation['candidates']), ranking=ranking))
    return result


def generate_scratch(output, *, seed_start=100000000, full_comparison=False):
    """Create three matched manifests, without preparing or submitting jobs."""
    import math
    import random
    from decision_making.rl.train_ppo import _resolve_config
    rng = random.Random(20261118)
    base = read(REPO / 'decision_making/rl/configs/match_2d.json')
    base['network'] = dict(hidden_sizes=[128, 128], initial_std=math.exp(-.5))
    # Full games are much longer than interception drills; avoid evaluating
    # 100 games after every five PPO updates. Final actors are always evaluated.
    base['training']['evaluate_every_updates'] = 50
    recipes = []
    # 12 recipes: three gamma anchors, then random ones
    for index in range(12):
        ppo = copy.deepcopy(base['ppo'])
        network = copy.deepcopy(base['network'])
        # Anchors vary only gamma
        if index < 3:
            ppo['gamma'] = [.99, .995, .999][index]
        else:
            ppo.update(learning_rate=10**rng.uniform(-5, -3), gamma=rng.choice([.99, .995, .999]),
                       rollout_steps=rng.choice([2048, 4096]))
            network['initial_std'] = rng.choice([.1, .3, math.exp(-.5), .8])
        recipes.append(dict(id=f'r{index:02d}', ppo=ppo, network=network))
    # Full comparison: 12 unique recipes for each of four architectures
    if full_comparison:
        from .feasible_comparison import RESWEEP_SPACE
        from .sweep import sample_config
        import optuna
        space = copy.deepcopy(RESWEEP_SPACE)
        space['ppo.gamma']['choices'] = [.97, .99, .995, .999]
        study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=20261118))
        recipes = []
        seen = set()
        from .experiments import digest
        for architecture in ([32,32], [64,64], [128,128], [128]*4):
            for index in range(12):
                # Resample until the recipe is new
                while True:
                    cfg = copy.deepcopy(base) if index < 3 else sample_config(study.ask(), base, space)
                    cfg['network']['hidden_sizes'] = architecture
                    # Anchors vary only gamma
                    if index < 3:
                        cfg['ppo']['gamma'] = [.99, .995, .999][index]
                    recipe = dict(ppo=cfg['ppo'], network=cfg['network'])
                    identity = digest(recipe)
                    # Keep the first unseen recipe
                    if identity not in seen:
                        seen.add(identity)
                        break
                recipes.append(dict(id=f'r{len(recipes):02d}', **recipe))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    # One matched campaign per action interface
    for mode, version in [('xy', 4), ('xy_velocity', 5), ('xy_velocity_time', 6)]:
        config = copy.deepcopy(base)
        config['interface_version'] = version
        config['environment_kwargs'].update(action_mode=mode, vary_serves=True)
        config['execution'] = dict(rollout_workers=1, evaluation_workers=1)
        # The timed interface also picks an arrival time
        if version == 6:
            config['environment_kwargs']['arrival_time_range_s'] = [.02, 1.]
        config = _resolve_config(config)
        c = dict(device='cpu', search_seed=201, pilot_steps=20480, confirmation_seeds=[401,402,403],
                 workflow=dict(type='match-scratch', stages=list(STAGES)),
                 match=dict(config=config, recipes=copy.deepcopy(recipes), search_seeds=[201,202,203] if full_comparison else [201,202],
                            search_steps=1000000, confirm_steps=2000000, top_k=2),
                 evaluation=dict(development=dict(seed_start=seed_start, episodes=100),
                                 validation=dict(seed_start=seed_start+10000, episodes=300),
                                 test=dict(seed_start=seed_start+20000, episodes=600),
                                 probe_limit=1024, bootstrap_samples=1000),
                 slurm=dict(partition='compsci', cpus=2, mem_gb=8, time='1-00:00:00',
                            concurrency=64 if full_comparison else 32, account=None, gres=None))
        # Full comparison evaluates every 100k steps
        if full_comparison:
            c['match']['evaluation_interval_steps'] = 100000
        resolve_scratch(c)
        write(output / mode / 'campaign.json', c)
    write(output / 'recipes.json', recipes)
    return output


def generate_incoming_reward(output, *, seed_start=120000000, smoke=False):
    """Freeze the XY incoming-shot experiment as a scratch-match campaign."""
    import math
    import optuna
    from .experiments import digest
    from .feasible_comparison import RESWEEP_SPACE
    from .sweep import sample_config

    output = Path(output)
    # Never overwrite an existing campaign file
    if output.exists():
        raise FileExistsError(output)
    base = read(REPO / 'decision_making/rl/configs/match_2d.json')
    base.pop('curriculum', None)
    base['environment_kwargs'].update(
        action_mode='xy', defense_y=.066, opponent_mode='none', reward_profile='incoming_v1',
        rejection_penalty_per_second=.5,
        incoming_shots=dict(mixture=dict(direct=.5, left_bank=.25, right_bank=.25),
                            speed_range=[.1, 6.], launch_y_range=[.70, .85], trace_seconds=25.))
    base['network']['initial_std'] = math.exp(-.5)
    base['training']['diagnostics'] = True
    base['execution'] = dict(rollout_workers=2 if smoke else 7, evaluation_workers=2 if smoke else 8)
    space = copy.deepcopy(RESWEEP_SPACE)
    space.update({
        'ppo.gamma': dict(type='categorical', choices=[.97, .99, .995, .999]),
        'ppo.value_loss_coefficient': dict(type='categorical', choices=[.25, .5, 1.]),
        'ppo.max_grad_norm': dict(type='categorical', choices=[.25, .5, 1.]),
    })
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=20261121))
    recipes, seen = [], set()
    # 12 unique recipes for each of four architectures
    for architecture in ([32]*2, [64]*2, [128]*2, [32]*6):
        for index in range(12):
            # Resample until the recipe is new
            while True:
                config = copy.deepcopy(base) if index < 3 else sample_config(study.ask(), base, space)
                config['network']['hidden_sizes'] = architecture
                # Anchors vary only gamma
                if index < 3:
                    config['ppo']['gamma'] = [.99, .995, .999][index]
                recipe = dict(ppo=config['ppo'], network=config['network'])
                key = digest(recipe)
                # Keep the first unseen recipe
                if key not in seen:
                    seen.add(key)
                    break
            recipes.append(dict(id=f'r{len(recipes):02d}', **recipe))
    # Smoke: short episodes, two recipes, tiny PPO batches
    if smoke:
        base['environment_kwargs']['episode_seconds'] = .16
        recipes = [recipes[0], recipes[-1]]
        for recipe in recipes:  # Tiny PPO batches for a quick run
            recipe['ppo'].update(rollout_steps=16, batch_size=8, update_epochs=1)
    campaign = dict(
        device='cpu', search_seed=201, pilot_steps=16 if smoke else 20480,
        confirmation_seeds=[401, 411] if smoke else [401, 411, 421],
        workflow=dict(type='match-scratch', stages=list(STAGES), search=True,
                      experiment='xy-incoming-reward', smoke=smoke),
        match=dict(config=base, recipes=recipes, ranking_metric='mean_score_difference',
                   evaluate_per_actor=True, search_seeds=[201, 211] if smoke else [201, 211, 221],
                   search_steps=16 if smoke else 1000000, confirm_steps=32 if smoke else 2000000,
                   top_k=2, evaluation_interval_steps=16 if smoke else 100000),
        evaluation=dict(development=dict(seed_start=seed_start, episodes=4 if smoke else 100),
                        validation=dict(seed_start=seed_start+10000, episodes=4 if smoke else 300),
                        test=dict(seed_start=seed_start+20000, episodes=4 if smoke else 600),
                        probe_limit=1024, bootstrap_samples=1000),
        slurm=dict(partition='compsci', cpus=8, mem_gb=12, time='1-00:00:00',
                   concurrency=0, account=None, gres=None))
    resolve_scratch(campaign)
    write(output, campaign)
    return output


def main():
    """Parse the CLI and generate the requested match campaign config."""
    import argparse
    from .campaign import resolve_campaign
    parser = argparse.ArgumentParser(description='Create a new match-enabled campaign config from a return campaign preset.')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--scratch', action='store_true', help='Generate all three standalone scratch match campaigns')
    parser.add_argument('--incoming-reward', action='store_true', help='Generate the XY incoming-shot reward campaign')
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument('--ablate-approach-from', type=Path, metavar='CAMPAIGN',
                            help='Repeat a completed XY incoming-shot campaign with the approach bonus disabled')
    comparison.add_argument('--add-parking-penalty-from', type=Path, metavar='CAMPAIGN',
                            help='Repeat a completed no-distance-bonus campaign with a parking penalty')
    parser.add_argument('--smoke', action='store_true', help='Generate a reduced local incoming-reward fixture')
    parser.add_argument('--full-comparison', action='store_true', help='48 recipes, four architectures, three search seeds; requires --scratch')
    parser.add_argument('--seed-start', type=int)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fixed-opponent', action='store_true', help='Omit the default opponent curriculum')
    args = parser.parse_args()
    # Never overwrite an existing output
    if args.output.exists():
        raise FileExistsError(args.output)
    # Reward ablations copy a finished campaign and take no other options
    if args.ablate_approach_from or args.add_parking_penalty_from:
        if (args.config or args.scratch or args.full_comparison or args.incoming_reward
                or args.smoke or args.seed_start is not None or args.fixed_opponent):
            parser.error('Matched comparisons use the completed campaign settings verbatim')
        from .incoming_ablation import generate
        generate(args.ablate_approach_from or args.add_parking_penalty_from, args.output,
                 parking=args.add_parking_penalty_from is not None)
        return
    # Flag dependencies
    if args.full_comparison and not args.scratch:
        parser.error('--full-comparison requires --scratch')
    if args.smoke and not args.incoming_reward:
        parser.error('--smoke requires --incoming-reward')
    # Standalone incoming-shot reward preset
    if args.incoming_reward:
        if args.scratch or args.config or args.fixed_opponent:
            parser.error('--incoming-reward generates a standalone preset')
        generate_incoming_reward(args.output, seed_start=120000000 if args.seed_start is None
                                 else args.seed_start, smoke=args.smoke)
        return
    # Three matched scratch-match campaigns
    if args.scratch:
        generate_scratch(args.output, seed_start=100000000 if args.seed_start is None
                         else args.seed_start, full_comparison=args.full_comparison)
        return
    # Otherwise add match stages to a return campaign preset
    if args.config is None:
        parser.error('--config is required unless --scratch is used')
    c = resolve_campaign(args.config)
    c.pop('code_fingerprint', None)
    c.pop('workflow', None)
    # Enable default match settings if the preset has none
    if 'match' not in c:
        c['match'] = True
        resolve_match(c)
    # Train against the fixed opponent, without its curriculum
    if args.fixed_opponent:
        c['match']['config'].pop('curriculum', None)
    write(args.output, c)
    print(args.output)


# Run as a script
if __name__ == '__main__':
    main()
