"""The step-retry paths give the same trajectory as a normal run: pair-buffer overflow (capacity forced to 4) and
too few prepare rounds (forced to 1). Reference noise: a second normal run (float atomics are not ordered)."""
import sys
from pathlib import Path

import numpy as np

import os
from nedo_solver.gpu import GpuSolver
from nedo_solver.infer import DEFAULT_WEIGHTS, load_plan_and_scene, load_weights
from nedo_solver.model import build_model
if os.environ.get("NEDO_DEVICE") == "cuda":  # same checks on the Warp backend
    from nedo_solver.cuda import CudaSolver as GpuSolver  # noqa: F811
from nedo_solver.solver import State

plan_path, steps = Path(sys.argv[1]), int(sys.argv[2])
plan, config, scene = load_plan_and_scene(plan_path)
model = build_model(scene.rest, scene.faces, config.material, config.physics, pinned=scene.pin_mask,
                    filter_rings=config.solver.filter_rings)
w = load_weights(DEFAULT_WEIGHTS)
dt = config.physics.dt


def run(setup):
    s = GpuSolver(model, w, scene.body_faces, scene.body_at(0), config.solver, prescribe_pins=scene.prescribe_before_step)
    setup(s)
    st, prev, out = State(scene.positions.copy(), scene.velocity.copy()), scene.body_at(0), []
    for f in range(1, steps + 1):
        body = scene.body_at(f * dt)
        s.step(st, prev, body, scene.pins_at(f * dt) if s.has_pins else None)
        prev = body
        out.append(s.positions(st))
    return np.array(out), s


def small_caps(s):
    s.cap = {"vt": 4, "ee": 4}
    s._alloc_pairs()


def one_round(s):
    s.prep_rounds = 1


ref, _ = run(lambda s: None)
again, _ = run(lambda s: None)
for name, setup in (("second normal run", lambda s: None), ("overflow + grow", small_caps), ("1 prepare round", one_round)):
    got, s = run(setup)
    d = np.abs(got - ref).max(axis=(1, 2))
    print(f"{name:18s} max diff vs normal: step 10 {d[9]:.2e}  step {steps // 2} {d[steps // 2 - 1]:.2e}  "
          f"step {steps} {d[-1]:.2e} m   caps {s.cap} rounds {s.prep_rounds} detections {s.detections}")
