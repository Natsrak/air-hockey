"""Training-only reset distributions, indexed by aggregate transition count."""
import copy
import math


def preset(environment, reference_steps):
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


def validate(value, environment):
    from .hardware_scenarios import validate_mixture
    if environment not in ('interception_2d','return_2d'):
        raise ValueError('Curriculum supports single-paddle 2D environments only')
    if not isinstance(value,dict) or set(value) != {'reference_steps','phases'}:
        raise ValueError('Invalid curriculum fields')
    if type(value['reference_steps']) is not int or value['reference_steps'] < 1:
        raise ValueError('Curriculum reference_steps must be positive')
    if not isinstance(value['phases'],list) or not value['phases']:
        raise ValueError('Curriculum phases must be nonempty')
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
    env.scenario_mixture = phase['mixture']
    env.possession_stationary_probability = phase['stationary_probability']
    env.curriculum_phase = index
    return index, phase
