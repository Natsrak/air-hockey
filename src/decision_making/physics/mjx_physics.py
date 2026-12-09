# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Optional MJX-JAX kernels for the shared batched table driver."""
import os
import numpy as np


class MjxKernels:
    def __init__(self, platform='gpu'):
        """Import JAX and MJX lazily and pick the accelerator device."""
        os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
        try:
            import jax
            import jax.numpy as jnp
            from mujoco import mjx
        except ImportError as exc:
            raise RuntimeError('MJX physics requires the optional mujoco-mjx and JAX packages') from exc
        try:
            self.device = jax.devices(platform)[0]
        except (RuntimeError, IndexError) as exc:
            raise RuntimeError(f'MJX could not find a JAX {platform} device') from exc
        self.jax, self.jnp, self.mjx = jax, jnp, mjx

    def __call__(self, physics):
        """Compile batched step and puck-flight kernels for one table model."""
        jax, jnp, mjx = self.jax, self.jnp, self.mjx
        model = physics.model
        puck = model.geom('puck_geom').id
        puck_body = model.body('puck').id
        puck_dofs = np.array([physics._dof['puck_x'], physics._dof['puck_y']])
        puck_x = physics._qpos['puck_x']
        geom_count = model.ngeom
        gpu_model = mjx.put_model(model, device=self.device, impl='jax')
        template = mjx.make_data(gpu_model, device=self.device, impl='jax')
        rails = jax.device_put(np.asarray([model.geom(i).name.startswith(('rail_', 'corner_', 'nub_'))
                                          for i in range(geom_count)]), self.device)
        table = model.geom('table')
        radius = float(model.geom('puck_geom').size[0])
        goal_lines = (float(table.pos[1] - table.size[1] - radius),
                      float(table.pos[1] + table.size[1] + radius))
        home, away = (physics.goal_puck_center_bounds(prefix)
                      for prefix in ('rail_end_neg', 'rail_end_pos'))

        def sense(data):
            """Run collision detection and return body positions and per-geom puck contact distance."""
            sensed = mjx.collision(gpu_model, mjx.kinematics(gpu_model, data))
            contact = sensed._impl.contact
            first, second = contact.geom.T
            peer = jnp.where(first == puck, second, jnp.where(second == puck, first, geom_count))
            peer = jnp.where(peer >= 0, peer, geom_count)
            distances = jnp.full(geom_count, jnp.inf).at[peer].min(contact.dist, mode='drop')
            return sensed.xpos, distances

        def step(qpos, qvel, ctrl, warmstart):
            """Advance one MuJoCo tick and report the puck's contacts."""
            data = template.replace(qpos=qpos, qvel=qvel, ctrl=ctrl, qacc_warmstart=warmstart)
            stepped = mjx.step(gpu_model, data)
            # Match C MuJoCo's post-integration contact and position refresh.
            xpos, distances = sense(stepped)
            return stepped.qpos, stepped.qvel, stepped.qacc_warmstart, xpos, distances

        def goal(xpos):
            """Code the puck's goal state: 0 none, 1 robot goal, 2 opponent goal."""
            x, y = xpos[puck_body, :2]
            return jnp.where((y < goal_lines[0]) & (x >= home[0]) & (x <= home[1]), 1,
                             jnp.where((y > goal_lines[1]) & (x >= away[0]) & (x <= away[1]), 2, 0))

        def puck_flight(qpos, qvel, ctrl, warmstart, horizon, allowed_rail):
            """Roll the puck forward until a goal, the horizon or an illegal rail hit."""
            data = template.replace(qpos=qpos, qvel=qvel, ctrl=ctrl, qacc_warmstart=warmstart)
            xpos, distances = sense(data)
            initial = (data, rails & (distances <= 0.), jnp.zeros(geom_count, dtype=jnp.int32),
                       goal(xpos), jnp.int32(0))

            def keep_going(carry):
                """Continue while no goal, under the horizon, and rail hits are allowed."""
                counts, end, tick = carry[2:]
                total = jnp.sum(counts)
                legal = ((allowed_rail == -2) | (total == 0)
                         | ((allowed_rail >= 0) & (total == 1)
                            & (counts[jnp.maximum(allowed_rail, 0)] == 1)))
                return (end == 0) & (tick < horizon) & legal

            def advance(carry):
                """Step once, counting new rail contacts and checking for a goal."""
                data, previous, counts, _, tick = carry
                data = mjx.step(gpu_model, data)
                xpos, distances = sense(data)
                contacts = rails & (distances <= 0.)
                return data, contacts, counts + (contacts & ~previous), goal(xpos), tick + 1

            data, _, counts, end, ticks = jax.lax.while_loop(keep_going, advance, initial)
            return end, counts, ticks, data.qpos[puck_x], jnp.linalg.norm(data.qvel[puck_dofs])

        def batched(fn):
            """Wrap a kernel in jit(vmap) with NumPy-in, NumPy-out conversion."""
            kernel = jax.jit(jax.vmap(fn))

            def run(*inputs):
                """Move inputs to the device, run the kernel and copy results back."""
                values = tuple(np.asarray(value, dtype=np.float32)
                               if value.dtype.kind == 'f' else value for value in inputs)
                args = jax.device_put(values, self.device)
                return tuple(np.asarray(value) for value in jax.device_get(kernel(*args)))

            return run

        return batched(step), batched(puck_flight)
