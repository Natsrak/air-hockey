# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
import json
import numpy as np
import pytest

from decision_making.hardware.benchmark_policy import benchmark


def artifacts(tmp_path):
    meta=dict(format_version=1,interface='return_2d_velocity_v5',observation_size=12,
              observation_schema='goal_v1',hidden_sizes=[128]*4,x_min=.06,x_max=.60,
              y_min=.06,y_max=.63,contact_radius=.066,max_speed=1.5,max_acceleration=7.,
              defense_y=.2,episode_seconds=10.,control_period=.02)
    arrays={'metadata':np.array(json.dumps(meta))}
    sizes=[12]+[128]*4+[4]
    for i,(ni,no) in enumerate(zip(sizes,sizes[1:])):
        arrays['w'+str(i)]=np.zeros((no,ni),dtype=np.float32)
        arrays['b'+str(i)]=np.zeros(no,dtype=np.float32)
    policy=tmp_path/'policy.npz';obs=tmp_path/'observations.npz'
    np.savez(policy,**arrays);np.savez(obs,observations=np.zeros((3,12),dtype=np.float32))
    return policy,obs


def test_benchmark_reports_latency_budget_and_memory(tmp_path):
    p,o=artifacts(tmp_path)
    r=benchmark(p,o,warmup=1)
    assert r['iterations']==10000 and r['p99_budget_ms']==5.
    assert r['p99_pass']==(r['latency_ms']['p99']<5.)
    assert r['process_peak_rss_bytes']>0 and r['hardware_commands_sent']==0
    assert r['latency_ms']['maximum']>=r['latency_ms']['p99']>=r['latency_ms']['median']


def test_benchmark_rejects_short_runs_and_wrong_observations(tmp_path):
    p,o=artifacts(tmp_path)
    with pytest.raises(ValueError,match='10000'):benchmark(p,o,iterations=10)
    np.savez(o,observations=np.zeros((3,8)))
    with pytest.raises(ValueError,match='match policy'):benchmark(p,o)
