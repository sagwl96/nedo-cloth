"""Time stepper: incremental potential minimised by the learned optimizer (port of nedo/solver/solver.py).

This is the non-CUDA-graph path of nedo (prepare -> N x iterate -> finish), which the CUDA graph
replays with the same math.
"""
import math

import numpy as np

from . import cpu

F32 = np.float32


class State:
    def __init__(self, positions, velocity):
        self.positions = positions.astype(F32)
        self.velocity = velocity.astype(F32)
        self.previous_velocity = None
        self.history = None
        self.candidate = None
        self.inertial = None
        self.snapshot = None  # (reference positions, pairs)
        self.body = None
        self.frame = 0


class Solver:
    def __init__(self, model, weights, body_faces, body_first, config, *, prescribe_pins=False, stitch=None):
        self.model, self.config = model, config
        self.pin_ids = np.flatnonzero(model.pinned)
        self.has_pins = len(self.pin_ids) > 0
        self.prescribe_pins = prescribe_pins
        self.energy = cpu.Energy(model, config, stitch)
        self.network = cpu.Network(weights, cpu.mesh_graph(model.network_edges, len(model.rest)))
        self.initial_scale = 1e-4
        self.body_query = (cpu.BodyQuery(body_faces, len(body_first), body_first, config.track_body)
                           if len(body_faces) else None)
        self.dat = cpu.DAT(model, config.query_radius, config.dat_gamma) if config.dat else None
        self.detections = 0

    def update_model(self, state):
        """The model changed in place (tearing, plasticity): detect contacts again at the next step."""
        state.snapshot = None

    # ---------------------------------------------------------------- pieces
    def detect(self, x):
        self.detections += 1
        return (x.copy(), cpu.detect(x, self.model, self.config.query_radius, self.config.edge_eps))

    def constrain(self, x, pins):
        if not self.has_pins:
            return x
        x = x.copy()
        x[self.pin_ids] = pins
        return x

    def truncate(self, state, proposed):
        if self.dat is None:
            return proposed
        current = state.positions if state.candidate is None else state.candidate
        pos, refresh = self.dat.project(state.snapshot[0], state.snapshot[1], proposed, current)
        if refresh:
            state.snapshot = self.detect(pos)
        return pos

    def predict(self, state, pins):
        c = self.model.config
        dt = c.dt
        damping = math.exp(-c.damping_rate * dt) if c.damping_rate else 1.0
        g_step = F32(c.gravity * dt * dt)
        mode = self.config.initialization
        inertial = (state.positions + F32(dt * damping) * state.velocity).astype(F32)
        if mode == "inertial" or g_step == 0:
            target = inertial
        elif mode == "gravity":
            target = inertial.copy()
            target[:, 1] -= g_step
        else:
            dy = np.clip((state.previous_velocity[:, 1] - state.velocity[:, 1]) * F32(dt), 0, g_step)
            target = inertial.copy()
            target[:, 1] -= dy
        if self.has_pins:
            inertial[self.pin_ids] = pins
            target[self.pin_ids] = pins
        return inertial, target

    def prepare(self, state, body_cur, body_next, pins, attach, force=None):
        if attach is not None:
            self.energy.targets = attach
        self.energy.force = force
        if self.prescribe_pins and self.has_pins:
            state.positions = self.constrain(state.positions, pins)
        state.body = (self.body_query.query(state.positions, body_next, body_cur)
                      if self.body_query is not None else None)
        if state.previous_velocity is None:
            state.previous_velocity = state.velocity.copy()
        state.inertial, target = self.predict(state, pins)
        same = target is state.inertial
        if self.config.track_body and state.body is not None:  # fast colliders: start outside them
            target = cpu.push_out(target, state.body, self.model.config.body_contact_radius)
            if self.has_pins:
                target[self.pin_ids] = pins
            same = False
        if self.dat is None:
            if self.model.config.cloth_contact_stiffness == 0.0:
                state.snapshot = (target, cpu.Pairs.empty())
            else:
                state.snapshot = self.detect(target)
            state.candidate = target
        else:
            if not self.config.reuse_contacts or state.snapshot is None:
                state.snapshot = self.detect(state.positions)
            if not same:
                state.candidate = state.positions
                for _ in range(8):
                    pos, refresh = self.dat.project(state.snapshot[0], state.snapshot[1], target, state.candidate)
                    state.candidate = pos
                    if not refresh:
                        break
                    state.snapshot = self.detect(state.candidate)
            else:
                state.candidate = None
                state.candidate = self.truncate(state, state.inertial)
        if state.history is None:
            z = np.zeros_like(state.positions)
            state.history = (z, z, np.full((1, 3), math.log(self.initial_scale), F32))

    def iterate(self, state, pins):
        grad = self.energy.gradient(state.candidate, state.inertial, state.positions, state.body, state.snapshot[1])
        update, history = self.network(grad, state.history, self.model.pinned)
        current = state.candidate
        proposal = self.truncate(state, self.constrain(current + update, pins))
        state.history = (history[0], (proposal - current).astype(F32), history[2])
        state.candidate = proposal

    def finish(self, state):
        velocity = ((state.candidate - state.positions) / F32(self.model.config.dt)).astype(F32)
        state.previous_velocity = state.velocity
        state.velocity = velocity
        state.positions = state.candidate
        state.candidate = state.inertial = state.body = None
        if not self.config.reuse_contacts:
            state.snapshot = None
        state.frame += 1

    def step(self, state, body_cur, body_next, pins=None, attach=None, compute_energy=False, force=None):
        self.prepare(state, body_cur, body_next, pins, attach, force)
        for _ in range(self.config.iterations):
            self.iterate(state, pins)
        terms = {}
        if compute_energy:
            _, terms = self.energy.evaluate(state.candidate, state.inertial, state.positions, state.body,
                                            state.snapshot[1])
        self.finish(state)
        return terms
