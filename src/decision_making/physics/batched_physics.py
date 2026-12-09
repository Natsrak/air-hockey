# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Batch physics ticks while reusing the host environments' episode logic."""
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass
from hashlib import sha256
from queue import Queue
from threading import Event

import mujoco
import numpy as np


@dataclass(frozen=True)
class PuckContact:
    geom1: int
    geom2: int
    dist: float


@dataclass(frozen=True)
class PuckFlight:
    goal: str | None
    rail_onsets: dict[str, int]
    seconds: float
    x: float
    speed: float


class BatchedPhysics:
    """Rendezvous independent environment steps at their MuJoCo tick boundaries.

    Host episode logic can finish early, process a puck-only reward rollout,
    or start the next shot without forcing other environments onto that path.
    Only tables with identical compiled models share a physics batch.
    """

    def __init__(self, width, make_kernel):
        self.width = width
        self.make_kernel = make_kernel
        self.pool = ThreadPoolExecutor(max_workers=width)
        self.requests = Queue()
        self.stopped = Event()
        self.kernels = {}

    def attach(self, physics):
        model = physics.model
        # The GPU state bridge supports the current planar, position-controlled
        # models. Additional MuJoCo state must be plumbed before adding it.
        if (model.na or model.nmocap or model.nplugin or not np.all(
                model.jnt_type == mujoco.mjtJoint.mjJNT_SLIDE)):
            raise ValueError('Batched physics requires planar slide joints and stateless actuators')
        buffer = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
        mujoco.mj_saveModel(model, None, buffer)
        key = sha256(buffer).digest()
        if key not in self.kernels:
            self.kernels[key] = self.make_kernel(physics)
        puck = model.geom('puck_geom').id

        def request(table, horizon=None, allowed_rail=-2):
            future = Future()
            self.requests.put(((key, horizon is not None), table, puck, future, horizon, allowed_rail))
            while not self.stopped.is_set():
                try:
                    return future.result(timeout=.25)
                except TimeoutError:
                    if future.done():
                        return future.result()
            raise RuntimeError('Batched physics was closed')

        physics.step_backend = request
        if not model.geom_contype[model.geom('mallet_geom').id] and not model.geom_conaffinity[
                model.geom('mallet_geom').id] and not physics.two_mallets:
            def probe(seconds, allowed_rails=None):
                rail = -2
                if allowed_rails is not None:
                    rail = model.geom(allowed_rails[0]).id if allowed_rails else -1
                return request(physics, seconds, rail)

            physics.puck_probe = probe

    def run(self, calls):
        """Run concurrent host calls, serving their physics requests in batches."""
        if len(calls) > self.width:
            raise ValueError('More calls than available simulation lanes')

        def invoke(call):
            try:
                return call()
            finally:
                self.requests.put(None)

        tasks = [self.pool.submit(invoke, call) for call in calls]
        active = len(tasks)
        waiting = []
        while active:
            request = self.requests.get()
            if request is None:
                active -= 1
            else:
                waiting.append(request)
            if waiting and len(waiting) == active:
                batches = defaultdict(list)
                for key, *item in waiting:
                    batches[key].append(item)
                waiting.clear()
                for (key, probe), batch in batches.items():
                    try:
                        results = self.advance(key, batch, probe=probe)
                    except BaseException as exc:
                        for _, _, future, _, _ in batch:
                            future.set_exception(exc)
                    else:
                        for (_, _, future, _, _), result in zip(batch, results):
                            future.set_result(result)
        return [task.result() for task in tasks]

    def advance(self, key, batch, *, probe):
        data = [table.data for table, _, _, _, _ in batch]
        # Pad partial batches to avoid recompiling when an episode ends early.
        data.extend([data[0]] * (self.width - len(data)))
        inputs = [np.stack([getattr(d, name) for d in data])
                  for name in ('qpos', 'qvel', 'ctrl', 'qacc_warmstart')]
        step, flight = self.kernels[key]
        if probe:
            model = batch[0][0].model
            dt = float(model.opt.timestep)
            horizons = [int(horizon / dt) for _, _, _, horizon, _ in batch]
            allowed = [rail for _, _, _, _, rail in batch]
            horizons.extend([0] * (self.width - len(horizons)))
            allowed.extend([-2] * (self.width - len(allowed)))
            goals, hits, ticks, x, speed = flight(*inputs, np.asarray(horizons, dtype=np.int32),
                                                np.asarray(allowed, dtype=np.int32))
            return [
                PuckFlight(
                    (None, 'robot', 'opponent')[int(goals[i])],
                    {model.geom(int(geom)).name: int(hits[i, geom])
                     for geom in np.flatnonzero(hits[i])},
                    float(ticks[i] * dt), float(x[i]), float(speed[i]),
                )
                for i in range(len(batch))
            ]
        qpos, qvel, warmstart, xpos, contacts = step(*inputs)
        for i, (table, puck, _, _, _) in enumerate(batch):
            d = table.data
            d.qpos[:] = qpos[i]
            d.qvel[:] = qvel[i]
            d.qacc_warmstart[:] = warmstart[i]
            d.xpos[:] = xpos[i]
            d.time += table.model.opt.timestep
            distances = contacts[i]
            table.accelerated_contacts = tuple(
                PuckContact(puck, int(geom), float(distances[geom]))
                for geom in np.flatnonzero(distances <= 0.)
            )
        return [None] * len(batch)

    def close(self):
        self.stopped.set()
        self.pool.shutdown()
        self.kernels.clear()
