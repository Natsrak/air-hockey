# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Training-only reset distributions, indexed by aggregate transition count."""
import copy
import math


def preset(environment, reference_steps):
    if environment == 'patricks_env':
        from .patricks_env import PHASES
        return dict(reference_steps=reference_steps, phases=[
            dict(end_fraction=end, mixture=dict(mixture)) for end, mixture in PHASES])
    if environment == 'match_2d':
        return dict(reference_steps=reference_steps, phases=[dict(end_fraction=end,
            opponent_speed_multiplier=scale, opponent_acceleration_multiplier=scale)
            for end, scale in ((.25, .5), (.5, .75), (1., 1.))])
    if environment not in ('interception_2d', 'return_2d'):
        raise ValueError('Curriculum supports interception_2d and return_2d')
    phases = [dict(end_fraction=.1, mixture={'possession':1.}, stationary_probability=1.),
              dict(end_fraction=.2, mixture={'possession':1.}, stationary_probability=.5)]
    if environment == 'interception_2d':
        mixtures = [{'possession':.2,'ordinary':.8}, {'possession':.2,'ordinary':.5,'fast':.3}]
    else:
        mixtures = [{'possession':.6,'ordinary':.4}, {'possession':.2,'ordinary':.4,'fast':.3,'recovery':.1}]
    phases.extend(dict(end_fraction=end, mixture=mix, stationary_probability=.5)
                  for end,mix in zip((.5,1.),mixtures))
    return dict(reference_steps=reference_steps, phases=phases)


def scoring_curriculum(curriculum):
    """Recognize the scoring-feed phase format after validating its structure."""
    return 'easy_feed_probability' in curriculum['phases'][0]


def validate(value, environment):
    from .hardware_scenarios import validate_mixture
    if environment == 'patricks_env':
        if (not isinstance(value, dict) or type(value.get('reference_steps')) is not int
                or value['reference_steps'] < 1
                or value != preset(environment, value['reference_steps'])):
            raise ValueError('Invalid patricks_env curriculum')
        return
    if environment == 'match_2d':
        return validate_match(value)
    if environment not in ('interception_2d','return_2d'):
        raise ValueError('Curriculum supports single-paddle 2D environments only')
    if not isinstance(value,dict) or set(value) != {'reference_steps','phases'}:
        raise ValueError('Invalid curriculum fields')
    if type(value['reference_steps']) is not int or value['reference_steps'] < 1:
        raise ValueError('Curriculum reference_steps must be positive')
    if not isinstance(value['phases'],list) or not value['phases']:
        raise ValueError('Curriculum phases must be nonempty')
    first = value['phases'][0]
    if isinstance(first, dict) and 'easy_feed_probability' in first:
        if environment != 'return_2d':
            raise ValueError('Easy scoring feeds require return_2d')
        previous = 0.
        for phase in value['phases']:
            if not isinstance(phase, dict) or set(phase) != {'end_fraction', 'easy_feed_probability'}:
                raise ValueError('Invalid scoring phase fields')
            end, probability = phase['end_fraction'], phase['easy_feed_probability']
            if (type(end) not in (int, float) or not previous < end <= 1.
                    or type(probability) not in (int, float) or not 0. <= probability <= 1.):
                raise ValueError('Invalid scoring phase boundary or probability')
            previous = end
        if previous != 1. or value['phases'][-1]['easy_feed_probability'] != 0.:
            raise ValueError('Scoring curriculum must finish with standard feeds')
        return
    previous = 0.
    for phase in value['phases']:
        if not isinstance(phase,dict) or set(phase) != {'end_fraction','mixture','stationary_probability'}:
            raise ValueError('Invalid phase fields')
        end,prob = phase['end_fraction'],phase['stationary_probability']
        if (type(end) not in (int,float) or not math.isfinite(end) or not previous < end <= 1
                or type(prob) not in (int,float) or not math.isfinite(prob) or not 0 <= prob <= 1):
            raise ValueError('Invalid phase boundary or stationary probability')
        validate_mixture(phase['mixture'])
        if environment == 'interception_2d' and 'recovery' in phase['mixture']:
            raise ValueError('Recovery requires return training')
        previous = end
    if previous != 1.:
        raise ValueError('Curriculum must end at 1.0')


def phase_at(curriculum, completed_steps):
    fraction = completed_steps/curriculum['reference_steps']
    for index, phase in enumerate(curriculum['phases']):
        if fraction < phase['end_fraction']:
            return index, copy.deepcopy(phase)
    return len(curriculum['phases'])-1, copy.deepcopy(curriculum['phases'][-1])


def apply(env, curriculum, completed_steps):
    index, phase = phase_at(curriculum, completed_steps)
    if 'mixture' in phase and 'stationary_probability' not in phase:
        env.set_curriculum_phase(index, phase)
        return index, phase
    if 'easy_feed_probability' in phase:
        env.set_scoring_curriculum(curriculum, completed_steps)
        return index, phase
    if 'opponent_speed_multiplier' in phase:
        env.set_opponent_difficulty(index, phase['opponent_speed_multiplier'], phase['opponent_acceleration_multiplier'])
        return index, phase
    env.scenario_mixture = phase['mixture']
    env.possession_stationary_probability = phase['stationary_probability']
    env.curriculum_phase = index
    return index, phase


def validate_match(value):
    if not isinstance(value, dict) or set(value) != {'reference_steps', 'phases'}:
        raise ValueError('Invalid match curriculum fields')
    if type(value['reference_steps']) is not int or value['reference_steps'] < 1:
        raise ValueError('Invalid curriculum reference_steps')
    if not isinstance(value['phases'], list) or not value['phases']:
        raise ValueError('Match phases must be nonempty')
    previous = (0., 0., 0.)
    for phase in value['phases']:
        keys = ('end_fraction', 'opponent_speed_multiplier', 'opponent_acceleration_multiplier')
        if not isinstance(phase, dict) or set(phase) != set(keys):
            raise ValueError('Invalid match phase fields')
        current = tuple(phase[k] for k in keys)
        if any(type(v) not in (int, float) or not math.isfinite(v) or not 0 < v <= 1 for v in current):
            raise ValueError('Invalid match phase values')
        if current[0] <= previous[0] or any(a < b for a, b in zip(current[1:], previous[1:])):
            raise ValueError('Match phase progression must be nondecreasing')
        previous = current
    if previous != (1., 1., 1.):
        raise ValueError('Match curriculum must finish at full strength')
