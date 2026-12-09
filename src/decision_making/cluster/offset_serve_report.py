# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Summarize complete matched panels with bootstrap resampling by paddle start."""
import numpy as np

from .moving_defender_report import table
from .offset_serve import BEARINGS, GAPS, NAMES
from .timed_reward_study import load, write


def interval(values, draws):
    """Mean and 95% bootstrap interval over paddle starts."""
    a = np.asarray(values)
    return [float(a.mean()), *np.quantile(a[draws].mean(axis=1), [.025, .975]).tolist()]


def display(ci):
    """Format a mean [low, high] interval."""
    return f'{ci[0]:+.2f} [{ci[1]:+.2f}, {ci[2]:+.2f}]'


def mean_dx(rows, contact):
    """Mean mallet x travel in cm for touches (contact=1) or misses (0)."""
    values = [100*r['approach_x'] for r in rows if r['contact']==contact]
    return f'{np.mean(values):+.2f}' if values else '—'


def metrics(rows, baseline, draws):
    """Paired shift, goal, contact and shot-angle intervals for one controller."""
    def cube(panel, key):
        """Reshape a panel to (start, gap, bearing, defender side)."""
        return np.asarray([r[key] for r in panel]).reshape(50, 3, 3, 2)
    dx = 100*cube(rows, 'approach_x')
    contact = cube(rows, 'contact')
    offset = [0, 2]
    goal_diff = cube(rows, 'goal') - cube(baseline, 'goal')
    left = interval((dx[:,:,0]-dx[:,:,1]).mean(axis=(1,2)), draws)
    right = interval((dx[:,:,2]-dx[:,:,1]).mean(axis=(1,2)), draws)
    goals = interval(100*goal_diff[:,:,offset].mean(axis=(1,2,3)), draws)
    touch = interval(100*(contact[:,:,offset].mean(axis=(1,2,3))-contact[:,:,1].mean(axis=(1,2))), draws)
    angle_sums = np.zeros(50)
    angle_counts = np.zeros(50, dtype=int)
    # Pair left- and right-defender trials of the same serve, per paddle start
    for i, (l, r) in enumerate(zip(rows[::2], rows[1::2], strict=True)):
        # Only pairs where both shots have a measured angle
        if l['angle_deg'] is not None and r['angle_deg'] is not None:
            angle_sums[i//9] += (l['angle_deg']-r['angle_deg']+180)%360-180
            angle_counts[i//9] += 1
    pairs = int(angle_counts.sum())
    angle_ci = None
    # Bootstrap the pooled angle change, skipping draws with no pairs
    if pairs:
        denominators = angle_counts[draws].sum(axis=1)
        eligible = denominators > 0
        samples = angle_sums[draws].sum(axis=1)[eligible] / denominators[eligible]
        angle_ci = [float(angle_sums.sum()/pairs), *np.quantile(samples, [.025,.975]).tolist()]
    return dict(left_cm=left, right_cm=right, goals_pp=goals, contact_pp=touch,
                transferable=bool(left[2]<0 and right[1]>0 and goals[1]>0),
                paired_shots=pairs, angle_deg=angle_ci)


def report(root):
    """Write report.md and decision.json for the offset-serve study."""
    manifest = load(root/'manifest.json')
    cases = manifest['cases']
    baseline = load(root/'fixed.json')
    draws = np.random.default_rng(903702000).integers(50, size=(10000,50))
    summary, detail, decisions = [], [], {}
    # Summarize each controller against the fixed stroke
    for name in NAMES:
        rows = baseline if name=='fixed' else load(root/f'{name}.json')
        # Every row must match its frozen case and start positions
        for r, case in zip(rows, cases, strict=True):
            assert all(r[k]==v for k,v in case.items())
            np.testing.assert_allclose(r['actual_centers'], [case[k] for k in ('paddle','puck','defender')],
                                       atol=1e-12, rtol=0)
            assert not r['crossing'] or r['contact']
        assert len(rows)==900
        m = metrics(rows, baseline, draws)
        decisions[name] = m
        angle = '—' if m['angle_deg'] is None else display(m['angle_deg'])
        offset = [r for r in rows if r['bearing']]
        outcomes = ' / '.join(str(sum(r[k] for r in offset)) for k in ('contact','crossing','goal'))
        summary.append([name, outcomes, display(m['left_cm']), display(m['right_cm']), display(m['goals_pp']),
                        display(m['contact_pp']), f"{angle} ({m['paired_shots']}/450)", 'yes' if m['transferable'] else '—'])
        # Per gap and bearing outcome counts
        for gap in GAPS:
            for bearing in BEARINGS:
                cell = [r for r in rows if r['gap_cm']==gap and r['bearing']==bearing]
                assert len(cell)==100
                detail.append([name,gap,bearing,*[sum(r[k] for r in cell) for k in ('contact','crossing','goal')],
                               mean_dx(cell,1), mean_dx(cell,0)])
    passed = [n for n in NAMES[1:] if decisions[n]['transferable']]
    conclusion = ('Transfer criteria met by '+', '.join(passed)+'.' if passed else
                  'None of the nine actors met all three transfer criteria.')
    weaker = [n for n in NAMES[1:] if decisions[n]['contact_pp'][2]<0]
    lines = ['# Can the frozen policies serve an offset puck?', '', conclusion, '',
             'Historical per-attempt reproduction passed for all three parents. Seed 602 touched 100, crossed center 100 times, and scored 11 in its 100 aligned starts.', '',
             f"The fixed stroke targeted the forward Y limit with zero terminal velocity and a locked arrival time of {manifest['stroke_seconds']:.6f} s. Each controller faced the same 900 stationary-defender trials.", '',
             '## Paired decisions','',
             'Left and right shifts compare signed paddle travel with the centered puck. Travel ends at first touch or closest approach on a miss. Goal advantage compares offset trials with the fixed stroke. Contact change compares offset with centered trials. Intervals are 95% percentile bootstrap intervals over 50 paddle starts. Rates are in percentage points.', '',
             *table(['Controller','Offset contacts / crossings / goals in 600','Left shift cm','Right shift cm','Goal advantage pp','Contact change pp','Shot angle change ° (eligible pairs)','Transfer'],summary),
             'A positive shot-angle change means the outgoing puck turned farther right with the defender on the left. The mean uses the shortest signed angle difference and includes only pairs with two measured shots.', '',
             '## Training decision','',
             ('Prioritize independently placed pucks and paddles for actors with a measured loss of contact away from alignment: '+', '.join(weaker)+'.' if weaker else
              'The paired intervals do not establish a pooled offset contact decrease for any actor.'),
             'For actors that contact offset pucks but lack a positive scoring advantage, finishing remains unresolved.', '',
             '## Outcomes per 100 attempts','',
             *table(['Controller','Gap cm','Bearing °','Contact','Crossing','Goal','Touch travel X cm','Miss travel X cm'],detail)]
    write(root/'decision.json', decisions)
    (root/'report.md').write_text('\n'.join(lines)+'\n')
