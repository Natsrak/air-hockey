# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
import pytest
from decision_making.cluster.timed_curriculum import generate
from decision_making.cluster.experiments import read
from decision_making.rl.train_ppo import make_env


@pytest.mark.parametrize('timed', [True,False])
def test_deep_timing_contract_and_architecture(tmp_path,timed):
    root=generate(tmp_path/'config',timed,depth=4,width=128)
    c=read(root/'campaign.json')
    for kind in ('interception','return','match'):
        stage=c[kind];cfg=stage['config']
        assert cfg['network']['hidden_sizes']==[128]*4
        assert stage['space']['network.hidden_sizes']['choices']==[[128]*4]
        assert cfg['training']['total_steps']==1000000
        assert cfg['curriculum']['reference_steps']==1000000
        env=make_env(cfg)
        try:
            assert env.action_space.shape==((5,) if timed else (4,))
            env.reset(seed=101);env.step(env.action_space.sample())
        finally:env.close()
        assert read(root/(kind+'_smoke.json'))['network']['hidden_sizes']==[128]*4
    assert c['confirmation_seeds']==[101,102,103]
