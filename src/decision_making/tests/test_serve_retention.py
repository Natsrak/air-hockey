# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
from copy import deepcopy
import pytest
from decision_making.cluster.serve_retention import changes, verify_final
from decision_making.cluster.serve_timing_study import SERVE_TEST


def test_final_parity_and_per_serve_changes():
    rows = [dict(seed=SERVE_TEST+i//2, side=('left','right')[i%2], counts={'direct': int(i==0)})
            for i in range(100)]
    after = deepcopy(rows)
    verify_final(rows,after)
    after[1]['counts']['direct'] = 1
    after[0]['counts']['direct'] = 0
    assert changes(rows,after,'direct') == ([0],[1])
    with pytest.raises(ValueError,match='differs'):
        verify_final(rows,after)
    with pytest.raises(ValueError,match='serve keys'):
        verify_final(rows,rows[:-1])
