# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Camera-like opponent observations. Independent RNG avoids changing serve sampling."""
import copy
import numpy as np
from decision_making.hardware.observations import encode_opponent_features

SCHEMA = 'opponent_position_v1'
DEFAULTS = dict(position_noise_std_m=.005, episode_bias_std_m=.01,
                dropout_start_probability=.01, dropout_duration_s=[.1, .5])


def validate_schema(config):
    """Check the config's observation schema matches its environment."""
    expected = 'goal_v1' if config.get('environment') in ('return_2d', 'match_2d') else 'sensor_v1'
    schema = config.get('observation_schema', expected)
    # Only match_2d may use the opponent-position schema instead.
    if schema != expected and not (config.get('environment') == 'match_2d' and schema == SCHEMA):
        raise ValueError('Invalid observation_schema for environment')
    # An opponent sensor is useless without opponent features.
    if 'opponent_sensor' in config.get('environment_kwargs', {}) and schema != SCHEMA:
        raise ValueError('opponent_sensor requires opponent_position_v1')


def sensor_config(value=None):
    """Merge opponent sensor settings over the defaults and validate them."""
    # Reject unknown setting names.
    if value is not None and (not isinstance(value, dict) or set(value) - set(DEFAULTS)):
        raise ValueError('Invalid opponent_sensor fields')
    result = copy.deepcopy(DEFAULTS)
    result.update(value or {})
    # Noise, bias and dropout rate must be finite and nonnegative.
    for name in ('position_noise_std_m', 'episode_bias_std_m', 'dropout_start_probability'):
        v = result[name]
        if type(v) not in (int, float) or not np.isfinite(v) or v < 0:
            raise ValueError('Invalid opponent sensor setting: ' + name)
    duration = np.asarray(result['dropout_duration_s'], dtype=float)
    # Dropout needs a probability <= 1 and a positive [min, max] duration.
    if (result['dropout_start_probability'] > 1 or duration.shape != (2,)
            or not np.isfinite(duration).all() or not 0 < duration[0] <= duration[1]):
        raise ValueError('Invalid opponent dropout settings')
    result['dropout_duration_s'] = duration.tolist()
    return result


class OpponentSensor:
    def __init__(self, config, rng):
        """Store settings and draw this episode's fixed position bias."""
        self.config, self.rng = sensor_config(config), rng
        self.bias = rng.normal(0, self.config['episode_bias_std_m'], 2)
        self.reset_history()

    def reset_history(self):
        """Forget the last sighting and any dropout in progress."""
        self.last_position = np.zeros(2)
        self.last_seen = None
        self.gap_until = -1.
        self.timestamp = None
        self.value = None

    def observe(self, timestamp, position):
        """Return noisy opponent features, holding the last sighting during dropouts."""
        # Repeat calls at the same time reuse the same sample.
        if self.timestamp == timestamp:
            return self.value.copy()
        # Time went backwards: a new episode started.
        if self.timestamp is not None and timestamp < self.timestamp:
            self.reset_history()
        self.timestamp = timestamp
        visible = timestamp >= self.gap_until
        # Randomly start a camera dropout of random length.
        if visible and self.rng.random() < self.config['dropout_start_probability']:
            self.gap_until = timestamp + self.rng.uniform(*self.config['dropout_duration_s'])
            visible = False
        # When seen, update the position with bias and noise.
        if visible:
            self.last_position = np.asarray(position) + self.bias + self.rng.normal(0, self.config['position_noise_std_m'], 2)
            self.last_seen = timestamp
        age = 1. if self.last_seen is None else min(1., max(0., timestamp-self.last_seen))
        self.value = encode_opponent_features(self.last_position, visible, age)
        return self.value.copy()
