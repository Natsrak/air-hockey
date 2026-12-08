# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Held-out serve diagnostics for frozen version-5 return/match policies."""
import argparse
import copy
from pathlib import Path
import time
from .experiments import read, write, checksum, checkpoint_state
from .pool import summarize
from decision_making.rl.evaluate import load_agent, evaluate
from decision_making.rl.train_ppo import load_config, make_env, _resolve_config


def diagnostic_config(source):
    if source['interface_version'] != 5 or source['environment'] not in ('return_2d','match_2d'):
        raise ValueError('Use a frozen four-action return or match policy')
    # Evaluate serving in the same single-paddle drill for both policy types.
    base = load_config(Path(__file__).resolve().parents[1]/'rl/configs/return_2d_legacy.json')
    base['interface_version'] = 5
    for key in ('limits','workspace','frame_skip','action_mode'):
        if key in source['environment_kwargs']:
            base['environment_kwargs'][key] = copy.deepcopy(source['environment_kwargs'][key])
    base['environment_kwargs'].update(scenario_mixture={'possession':1.},episode_seconds=10.)
    base['network'] = copy.deepcopy(source['network'])
    base['execution'] = copy.deepcopy(source.get('execution',{}))
    return _resolve_config(base)


def run(checkpoints, output, seed_start=40000):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if seed_start < 40000:
        raise ValueError('Reserve seeds >= 40000 for the held-out possession diagnostic')
    schedule = [dict(scenario='possession',possession_mode='stationary' if i % 2 == 0 else 'drifting') for i in range(100)]
    results = []
    for path in checkpoints:
        agent,source = load_agent(Path(path))
        settings = source['training']
        lo,hi = settings['evaluation_seed_start'],settings['evaluation_seed_start']+settings['evaluation_episodes']
        if max(seed_start,lo) < min(seed_start+100,hi):
            raise ValueError('Diagnostic seeds overlap development seeds')
        cfg = diagnostic_config(source)
        env = make_env(cfg)
        records = []
        started = time.perf_counter()
        try:
            evaluate(agent,env,range(seed_start,seed_start+100),options_schedule=schedule,episode_records=records)
        finally:
            env.close()
        state = checkpoint_state(path)
        provenance = state.get('transfer_provenance') or {}
        summary = Path(path).parent.parent/'summary.json'
        results.append(dict(checkpoint=str(Path(path).resolve()),sha256=checksum(path),
                            metrics=summarize(records),episodes=records,
                            newly_trained_transitions=state['environment_steps'],
                            immediate_parent_transitions=provenance.get('source_environment_steps',0),
                            transfer_provenance=provenance,
                            training_summary=read(summary) if summary.exists() else None,
                            diagnostic_wall_seconds=time.perf_counter()-started))
    report = dict(purpose='held-out diagnostic only; never policy selection',seed_start=seed_start,
                  episodes=100,schedule=schedule,results=results)
    write(output,report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints',type=Path,nargs='+')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed-start',type=int,default=40000)
    args = parser.parse_args()
    run(args.checkpoints,args.output,args.seed_start)
    print(args.output)

if __name__ == '__main__':
    main()
