# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Qualified-teacher actor initialization; critic/optimizer/PPO state stay fresh.

The production entry point verifies qualification and dataset hashes before any
optimization. Two bounded DAgger rounds use learner states, never holdout frames.
"""
from __future__ import annotations
import argparse
import copy
import random
from pathlib import Path
import numpy as np
import torch
from decision_making.cluster.experiments import read, write, checksum, digest, code_fingerprint
from decision_making.cluster.feasible_learning import (require_qualification, contract,
    rollout, save_dataset, teacher_config)
from .train_ppo import load_config, make_env, save_checkpoint, _capture_rng_state, _restore_rng_state
from .ppo_agent import PPOAgent


def load_dataset(directory, config):
    """Load a demonstration dataset after checking provenance, coverage and splits."""
    directory = Path(directory)
    meta = read(directory/'dataset.json')
    require_qualification(meta['qualification'], config)
    # Hashes must match the qualification, data file, contract and code.
    if (checksum(meta['qualification']) != meta['qualification_sha256']
            or checksum(directory/'demonstrations.npz') != meta['dataset_sha256']
            or meta['contract_hash'] != digest(contract(config))
            or meta['code_fingerprint'] != code_fingerprint()):
        raise ValueError('Dataset provenance/hash mismatch')
    with np.load(directory/'demonstrations.npz', allow_pickle=False) as archive:
        data = {k:archive[k].copy() for k in archive.files}
    # Only the base (non-DAgger) dataset must cover every scenario.
    if meta['aggregation'] is None:
        coverage=meta['coverage']
        required={'direct','left_bank','right_bank','stationary','drifting','boundary'}
        if config['environment']=='return_2d':required.add('recovery')  # return task also needs recovery
        if any(not coverage.get(k,0) for k in required):  # a required scenario is missing
            raise ValueError('Dataset lacks required scenario or boundary coverage')
    n = len(data['observations'])
    # Check shapes, finite values, bounded actions and the three splits.
    if (data['observations'].shape != (n, 8 if config['environment']=='interception_2d' else 12)
            or data['actions'].shape != (n,4) or not n
            or not np.isfinite(data['observations']).all() or not np.isfinite(data['actions']).all()
            or np.max(abs(data['actions'])) > 1
            or any(len(v) != n for v in data.values())
            or set(data['splits']) != {0,1,2}):
        raise ValueError('Invalid dataset observation/action/split contract')
    ids = [set(data['episode_ids'][data['splits']==i]) for i in range(3)]
    # No episode may appear in more than one split.
    if any(ids[i] & ids[j] for i in range(3) for j in range(i)):
        raise ValueError('Episode leakage between dataset splits')
    return data,meta


def fit_actor(agent, observations, actions, splits, *, seed, epochs=50, patience=5, batch_size=256):
    """Bounded-action MSE; separate Adam never owns critic or log_std."""
    # Only the fixed comparison hyperparameters are allowed.
    if not 1 <= epochs <= 50 or patience != 5 or batch_size != 256:
        raise ValueError('Expected <=50 epochs, patience 5, batch size 256')
    x = torch.as_tensor(observations,dtype=torch.float32,device=agent.device)
    y = torch.as_tensor(actions,dtype=torch.float32,device=agent.device)
    train=np.flatnonzero(splits==0);val=np.flatnonzero(splits==1)
    if not len(train) or not len(val):  # both splits must be non-empty
        raise ValueError('Training and validation frames required')
    optimizer=torch.optim.Adam(agent.network.actor.parameters(),lr=3e-4)
    rng=np.random.default_rng(seed)
    best=float('inf');stale=0;history=[];weights=None
    # Train with early stopping on validation loss.
    for epoch in range(epochs):
        order=rng.permutation(train)
        # Shuffled minibatches over the training split.
        for start in range(0,len(order),batch_size):
            indices=order[start:start+batch_size]
            loss=torch.mean((torch.tanh(agent.network.actor(x[indices]))-y[indices])**2)
            optimizer.zero_grad();loss.backward();optimizer.step()
        with torch.no_grad():
            loss=float(torch.mean((torch.tanh(agent.network.actor(x[val]))-y[val])**2))
        history.append(loss)
        # Keep the best actor weights; count epochs without improvement.
        if loss < best:
            best=loss;weights=copy.deepcopy(agent.network.actor.state_dict());stale=0
        else:
            stale+=1
        if stale >= patience:  # early stop
            break
    agent.network.actor.load_state_dict(weights)
    return dict(validation_losses=history,best_validation_loss=best,epochs=len(history),
                learning_rate=3e-4,batch_size=batch_size,patience=patience)


def initialize(config, dataset, output, *, parent=None, epochs=50, seed_base=2200000):
    """Clone the teacher into a fresh actor with two DAgger rounds, then gate it closed-loop."""
    output=Path(output)
    if output.exists():  # never overwrite a previous run
        raise FileExistsError(output)
    data,meta=load_dataset(dataset,config) # gate BEFORE optimizer construction
    qualification=require_qualification(meta['qualification'],config)
    # The comparison is fixed to one network shape and starting noise.
    if config['network']['hidden_sizes'] != [128]*4 or config['network'].get('initial_std') != .1:
        raise ValueError('Comparison requires 4x128 and initial_std .1')
    caller_rng=_capture_rng_state()
    env=make_env(config)
    try:
        random.seed(config['seed']);np.random.seed(config['seed']);torch.manual_seed(config['seed'])
        agent=PPOAgent(env.observation_space.shape[0],4,config)
        parent_state=None
        # Optionally start the actor from a parent checkpoint before cloning.
        if parent is not None:
            from .transfer import select_adapter,copy_actor
            from .evaluate import load_agent
            source,source_config=load_agent(parent)
            source_env=make_env(source_config)
            try:
                _,adapter=select_adapter(source_config,config)
                si,ti=adapter(source_config,config,source_env,env)
                copy_actor(source,agent,si[0],ti[0],si[1],ti[1],reset_exploration=True)
            finally:
                source_env.close()
            parent_state=torch.load(parent,map_location='cpu',weights_only=False)
        critic=copy.deepcopy(agent.network.critic.state_dict())
        output.mkdir(parents=True,exist_ok=False)
        histories=[fit_actor(agent,data['observations'],data['actions'],data['splits'],seed=config['seed'],epochs=epochs)]
        datasets=[dict(path=str(Path(dataset).resolve()),sha256=meta['dataset_sha256'])]
        used=set(map(int,data['episode_ids']))
        used.update(range(qualification['seed_start'],qualification['seed_start']+300))
        x,y,splits=data['observations'],data['actions'],data['splits']
        # Two DAgger rounds: label learner states with the teacher and refit.
        for round_index in range(2):
            start=seed_base+round_index*100000
            seeds=range(start,start+1000)
            if used.intersection(seeds):  # DAgger seeds must be unseen
                raise ValueError('DAgger schedule overlaps previous data/development')
            _,rows=rollout(config,seeds,agent=agent,collect=True,cap=50000)
            directory=output/f'dagger_{round_index+1}'
            save_dataset(directory,rows,config,meta['qualification'],aggregation=dict(
                round=round_index+1,learner_seed=config['seed'],maximum_states=50000,
                parent_dataset_sha256=datasets[-1]['sha256']))
            extra,emeta=load_dataset(directory,config)
            # Validation and diagnostic data remain held out in every round.
            use=extra['splits']==0
            x=np.concatenate((x,extra['observations'][use]));y=np.concatenate((y,extra['actions'][use]))
            splits=np.concatenate((splits,np.zeros(int(use.sum()),dtype=np.int8)))
            histories.append(fit_actor(agent,x,y,splits,seed=config['seed']+round_index+1,epochs=epochs))
            datasets.append(dict(path=str(directory.resolve()),sha256=emeta['dataset_sha256']))
            used.update(seeds)
        eval_start=seed_base+200000
        # Closed-loop evaluation seeds must not overlap any data.
        if used.intersection(range(eval_start,eval_start+300)):
            raise ValueError('Closed-loop evaluation overlaps data')
        teacher,_=rollout(config,range(eval_start,eval_start+300))
        clone,_=rollout(config,range(eval_start,eval_start+300),agent=agent)
        gates=qualification['gates']
        passed=(clone['metrics']['rejection_rate'] <= gates['clone_max_rejection']
                and clone['metrics']['success_rate'] >= teacher['metrics']['success_rate']-gates['clone_success_tolerance'])
        with torch.no_grad():
            hold=data['splits']==2
            diagnostic_loss=float(torch.mean((torch.tanh(agent.network.actor(torch.tensor(data['observations'][hold])))-torch.tensor(data['actions'][hold]))**2))
        assert all(torch.equal(critic[k],v) for k,v in agent.network.critic.state_dict().items())
        assert not agent.optimizer.state and not len(agent.buffer)
        report=dict(format_version=1,kind='supervised_actor_initialization',passed=passed,
            source_environment_steps=0 if parent_state is None else parent_state['environment_steps'],
            source_sha256=None if parent is None else checksum(parent),
            parent_transfer=None if parent_state is None else parent_state.get('transfer_provenance'),
            qualification_sha256=meta['qualification_sha256'],datasets=datasets,
            histories=histories,diagnostic_holdout_loss=diagnostic_loss,
            teacher=teacher,clone=clone,code_fingerprint=code_fingerprint(),
            evaluation=dict(transferred_policy=clone['metrics']),
            reset_state=['critic','optimizer','environment_steps','update_count','rollout_buffer'])
        write(output/'supervised.json',report)
        save_checkpoint(output/'initialized.pt',agent,config,environment_steps=0,update_count=0,
                        best_success_rate=clone['metrics']['success_rate'],transfer_provenance=report)
        write(output/'config.json',config)
        return report
    finally:
        env.close();_restore_rng_state(caller_rng)


def main(argv=None):
    """Parse the command line and run supervised actor initialization."""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--parent',type=Path)
    args=p.parse_args(argv)
    report=initialize(load_config(args.config),args.dataset,args.output,parent=args.parent)
    print('Closed-loop qualification:',report['passed'])


# Run as a script.
if __name__=='__main__':
    main()
