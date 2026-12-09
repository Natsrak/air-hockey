# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
from collections import Counter
from types import SimpleNamespace

from decision_making.cluster.timed_reward_study import choose_event
from decision_making.rl.match_events import MatchEvents


def test_decision_uses_both_sides_of_same_actor():
    def report(r, o):
        return dict(by_server={side: dict(opening_opportunity=10, opening_contact=8, opening_crossing=n)
                               for side,n in [('robot',r),('opponent',o)]})
    reports = [report(8,0),report(8,8),report(0,8)]
    assert choose_event(reports) == 'crossing'
    reports[0] = report(8,8)
    assert choose_event(reports) == 'direct'
    for r in reports[:2]:
        r['by_server']['robot']['opening_contact'] = 4
    assert choose_event(reports) == 'contact'


def test_crossing_requires_contact_and_new_opportunity():
    events = MatchEvents.__new__(MatchEvents)
    events.env = SimpleNamespace(length=2., elapsed=.1, episode_seconds=30.,
                                 physics=SimpleNamespace(data=SimpleNamespace(contact=[])))
    events.traces = False
    events.puck, events.opponent = 1,2
    events.side, events.end, events.mouth = set(),set(),(.4,.6)
    events.reset('robot')

    def tick(y0,y1,touch=False):
        return events.tick(dict(puck_y=y0),dict(puck_y=y1,puck_x=.5,puck_vx=0.,puck_vy=1.),touch,None)

    assert tick(.4,.5,True) == {'contact'}
    assert not tick(.5,.6,True)
    assert tick(.9,1.1) == {'crossing','direct'}
    tick(1.1,.9)
    assert not tick(.9,1.1,True)
    assert events.count['opening_crossing'] == 1
    events.env.physics.data.contact = [SimpleNamespace(dist=0,geom1=1,geom2=2)]
    tick(1.1,1.1)
    events.env.physics.data.contact.clear()
    tick(1.1,.9)
    assert tick(.8,.8,True) == {'contact'}
    events.serve('opponent')
    assert not tick(.9,1.1,True)
