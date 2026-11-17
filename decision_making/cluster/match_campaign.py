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
    if override is not True and not isinstance(override, dict):
        raise ValueError('match must be true or a configuration object')
    override = {} if override is True else override
    stage = copy.deepcopy(c['return'])
    config = read(REPO / 'decision_making/rl/configs/match_2d.json')
    source = c['return']['config']
    for key in ('limits', 'workspace', 'frame_skip', 'action_mode', 'arrival_time_range_s'):
        if key in source['environment_kwargs']:
            config['environment_kwargs'][key] = copy.deepcopy(source['environment_kwargs'][key])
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
    if isinstance(stage['config'], str):
        stage['config'] = read(REPO / stage['config'])
    if isinstance(stage['space'], str):
        stage['space'] = read(REPO / stage['space'])
    stage['config'] = _resolve_config(stage['config'])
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
    for key in ('search_trials', 'scratch_trials', 'search_steps', 'confirm_steps', 'top_k', 'scratch_top_k'):
        if type(stage[key]) is not int or stage[key] < 1:
            raise ValueError(f'match.{key} must be positive')
    rules = stage['selection']
    if (not 0 <= rules['min_win_rate'] <= 1 or not 0 <= rules['tolerance'] <= 1
            or not 0 < rules['min_size'] <= rules['max_size']):
        raise ValueError('Invalid match selection rules')
    c['match'] = stage


def parents(c, root):
    from .campaign import stage_result
    if c.get('workflow', {}).get('target') == 'match':
        pool = read(root / 'imported_parents/pool.json')
        return pool['selected']
    return stage_result(root, 'pool')['candidates']


def tasks(c, root, stage):
    from .campaign import stage_result, task_config
    if 'match' not in c:
        raise ValueError('Enable match configuration in a new campaign first')
    imported = c.get('workflow', {}).get('target') == 'match'
    if stage == 'match-pilot' and not imported:
        stage_result(root, 'test')
    elif stage != 'match-pilot':
        previous = stage_result(root, STAGES[STAGES.index(stage)-1])
    settings = c['match']
    def train(init, steps, seed, template=None):
        return dict(kind='train', config=task_config(c, 'match', steps, seed, template), initialization=init)
    if stage in ('match-pilot', 'match-search'):
        sources = sorted(parents(c, root), key=lambda p: p['id'])
        if not sources:
            raise ValueError('No qualifying return parents')
        if stage == 'match-pilot':
            return [train(initialization(), c['pilot_steps'], c['search_seed']),
                    train(initialization(sources[0]['checkpoint'], c['reset_exploration']),
                          c['pilot_steps'], c['search_seed'])]
        result = []
        for init in [initialization(p['checkpoint'], c['reset_exploration']) for p in sources] + [initialization()]:
            transfer = init['mode'] == 'transfer'
            space = {k: v for k, v in settings['space'].items() if not transfer or not k.startswith('network.')}
            result.append(dict(kind='sweep', config=task_config(c, 'match', settings['search_steps'], c['search_seed']),
                               initialization=init, space=space,
                               trials=settings['search_trials' if transfer else 'scratch_trials']))
        return result
    if stage == 'match-confirm':
        selected = []
        for mode, key in (('transfer', 'top_k'), ('scratch', 'scratch_top_k')):
            branch = [p for p in previous['candidates'] if p['initialization']['mode'] == mode]
            if not branch:
                raise ValueError('Both transfer and scratch results are required')
            selected.extend(ranked_candidates(branch, settings[key]))
        return [dict(train(p['initialization'], settings['confirm_steps'], seed, p['config']), selected_from=p['id'])
                for p in selected for seed in c['confirmation_seeds']]
    candidates = previous['candidates']
    if stage == 'match-test' and not candidates:
        raise ValueError('No selected match policies to test')
    return [dict(kind='evaluate', candidates=candidates, config=settings['config'],
                 suite=c['evaluation']['test' if stage == 'match-test' else 'validation'], probes=stage != 'match-test')]


def comparison(candidates):
    """Keep both branches visible, including candidates excluded from the pool."""
    result = {}
    for mode in ('transfer', 'scratch'):
        rows = []
        for c in candidates:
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
    from .campaign import stage_result, training_collection
    from .pool import export_pool
    directory = root / stage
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


def main():
    import argparse
    from .campaign import resolve_campaign
    parser = argparse.ArgumentParser(description='Create a new match-enabled campaign config from a return campaign preset.')
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fixed-opponent', action='store_true', help='Omit the default opponent curriculum')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    c = resolve_campaign(args.config)
    c.pop('code_fingerprint', None)
    c.pop('workflow', None)
    if 'match' not in c:
        c['match'] = True
        resolve_match(c)
    if args.fixed_opponent:
        c['match']['config'].pop('curriculum', None)
    write(args.output, c)
    print(args.output)


if __name__ == '__main__':
    main()
