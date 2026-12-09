# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Task 185 starts in learner-relative coordinates, shared by PPO and the viewer."""
import mujoco
import numpy as np

from .two_mallet_table import slow_serve

START_TYPES = ('serve', 'side_rail', 'end_rail', 'stationary_corner')
START_WEIGHTS = (.65, .125, .125, .10)
SPEED_BANDS = ((.12, .30), (.30, .60), (.60, 1.40), (1.40, 6.00))


class CornerStarts:
    def __init__(self, physics, side):
        """Cache table and rail geometry and a scratch MjData for overlap probes."""
        self.physics, self.side = physics, side
        model = physics.model
        table = model.geom('table')
        self.width, self.midfield = 2 * table.size[0], table.pos[1]
        self.radius = model.geom('puck_geom').size[0]
        rail = model.geom('rail_left_straight')
        self.rail_start = rail.pos[1] - rail.size[1]
        self.puck_geom = model.geom('puck_geom').id
        self.xy = [model.joint(f'puck_{axis}').qposadr[0] for axis in ('x', 'y')]
        self.probe = mujoco.MjData(model)
        self.deepest = {}

    def mirror(self, point, right):
        """Mirror a learner-relative point to the right side if asked, then to this end."""
        x, y = point
        return self.side.position((self.width - x if right else x, y))

    def overlaps(self, position):
        """True if the puck would overlap a rail, corner or mallet here."""
        self.probe.qpos[self.xy] = position
        mujoco.mj_fwdPosition(self.physics.model, self.probe)
        return any(hit.dist < 0. and self.puck_geom in (hit.geom1, hit.geom2)
                   for hit in self.probe.contact)

    def corner(self, right):
        """Find the rail tangent on the diagonal into the rounded corner."""
        # Compute each corner once and cache it.
        if right not in self.deepest:
            self.probe.qpos[:] = self.physics.data.qpos
            low, high = self.radius, self.rail_start
            # Bisect along the diagonal for the deepest clear spot.
            for _ in range(24):
                mid = (low + high) / 2.
                # Overlap means the probe went too deep.
                if self.overlaps(self.mirror((mid, mid), right)):
                    low = mid
                else:
                    high = mid
            position = self.mirror((high + .0001, high + .0001), right)
            self.deepest[right] = position
        return self.deepest[right]

    def sample(self, rng, serve_far, *, kind=None, right=None, band=None):
        """Sample a rally start: (puck position, velocity, start type)."""
        # Draw a start type by the training weights when none is given.
        if kind is None:
            kind = str(rng.choice(START_TYPES, p=START_WEIGHTS))
        # Serves reuse the slow serve toward the learner's end.
        if kind == 'serve':
            return (*slow_serve(self.physics, rng, -1. if serve_far else 1.), kind)
        # Reject unknown start types.
        if kind not in START_TYPES:
            raise ValueError(f'Unknown rally start: {kind}')
        right = bool(rng.integers(2)) if right is None else right
        # Stationary corner starts sit still in the corner.
        if kind == 'stationary_corner':
            return self.corner(right), (0., 0.), kind
        band = int(rng.integers(len(SPEED_BANDS))) if band is None else band
        speed = rng.uniform(*SPEED_BANDS[band])
        rail = self.radius + .0001
        self.probe.qpos[:] = self.physics.data.qpos
        # Retry until the rail feed lands clear of obstacles.
        for _ in range(64):
            # Side-rail feeds run down the rail; end-rail feeds slide along it.
            if kind == 'side_rail':
                point = (rail, rng.uniform(self.rail_start, self.midfield))
                velocity = (0., -speed)
            else:
                point = (rng.uniform(self.rail_start, self.width / 2.), rail)
                velocity = (speed if right else -speed, 0.)
            position = self.mirror(point, right)
            # Accept the first clear placement.
            if not self.overlaps(position):
                return position, self.side.velocity(velocity), kind
        raise ValueError(f'Could not place a legal {kind} feed')
