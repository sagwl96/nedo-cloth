"""Run a nedo rollout without torch/CUDA (port of nedo's infer.py).

python -m nedo_solver.infer --config plan.yaml --output out/ [--weights w.npz] [--device auto|cuda|webgpu|cpu]
Writes the same rollout.npz / metrics.jsonl / result.json as nedo.
"""
import argparse
import importlib
import json
import time
from pathlib import Path

import numpy as np

from . import cpu
from .config import load_config, read_plan
from .model import build_model
from .scene import Scene, generated_scene

DEFAULT_WEIGHTS = Path(__file__).with_name("weights") / "2026-12-05.npz"


def load_weights(path):
    with np.load(path) as w:
        return {k: w[k] for k in w.files}


def load_plan_and_scene(path: Path):
    plan = read_plan(path)
    config = load_config(plan, path.parent)
    if "scene" in plan:
        scene = generated_scene(plan, path.parent, config.physics.dt)
    else:
        scene = Scene.from_dir((path.parent / plan["sequence"]).resolve())
    if plan.get("hold_seconds", 0.0):
        scene.bodies = np.concatenate((scene.bodies, scene.bodies[-1:]))
        scene.times = np.append(scene.times, scene.times[-1] + plan["hold_seconds"])
    return plan, config, scene


def make_solver(device, model, weights, body_faces, body0, config, scene, stitch):
    kw = dict(prescribe_pins=scene.prescribe_before_step, stitch=stitch)
    for name, module, cls in (("cuda", ".cuda", "CudaSolver"), ("webgpu", ".gpu", "GpuSolver")):
        if device not in ("auto", name):
            continue
        try:
            solver_cls = getattr(importlib.import_module(module, __package__), cls)
            return solver_cls(model, weights, body_faces, body0, config.solver, **kw)
        except Exception as err:  # no NVIDIA GPU / no adapter / missing wheel: the next device keeps the bake working
            if device == name:
                raise
            print(json.dumps({"warning": f"{name} unavailable ({type(err).__name__}: {err})"}), flush=True)
    from .solver import Solver
    return Solver(model, weights, body_faces, body0, config.solver,
                  prescribe_pins=scene.prescribe_before_step, stitch=stitch)


def run_rollout(config_path, output_dir, weights_path=DEFAULT_WEIGHTS, device="auto", steps=None):
    path = Path(config_path).resolve()
    plan, config, scene = load_plan_and_scene(path)
    weights = load_weights(weights_path)
    collision_faces = scene.body_faces
    if plan.get("exclude_hand_contact"):
        collision_faces = scene.body_faces_without_hands
    stitches = (scene.stitch_indices, scene.stitch_ratios) if len(scene.stitch_indices) else None
    model = build_model(scene.rest, scene.faces, config.material, config.physics, pinned=scene.pin_mask,
                        stitches=stitches, filter_rings=config.solver.filter_rings,
                        face_material=scene.face_material, vertex_friction=scene.vertex_friction)
    att_k = plan.get("attachment_stiffness", 0.0)
    att_ids = scene.attachment_ids if att_k else scene.attachment_ids[:0]
    stitch = None
    if len(scene.stitch_indices) or len(att_ids):
        k = plan["stitch_stiffness"] if len(scene.stitch_indices) else 0.0
        start = cpu.length(cpu.stitch_gap(scene.positions, scene.stitch_indices, scene.stitch_ratios))
        stitch = (scene.stitch_indices, scene.stitch_ratios, k, att_ids, att_k, start,
                  int(plan.get("stitch_close_steps", 0)))
    has_att = stitch is not None and len(att_ids) > 0

    previous_body = scene.body_at(0)
    solver = make_solver(device, model, weights, collision_faces, previous_body, config, scene, stitch)
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "plan.yaml").write_text(path.read_text())

    from .solver import State
    state = State(scene.positions.copy(), scene.velocity.copy())
    dt = config.physics.dt
    save_stride, check_stride = plan["save_stride"], plan["check_stride"]
    if steps is None:
        steps = plan.get("steps", int(np.floor(float(scene.times[-1] - scene.times[0]) / dt + 1e-7)))
    saved_pos, saved_body, saved_steps = [state.positions.copy()], [previous_body], [0]
    started = time.monotonic()
    failure = None
    pending = []  # metric rows whose energy (a Future on the GPU backend) is still computing

    def write_rows(wait):
        while pending and (wait or not hasattr(pending[0]["energy"], "done") or pending[0]["energy"].done()):
            row = pending.pop(0)
            if hasattr(row["energy"], "result"):
                row["energy"] = row["energy"].result()
            print(json.dumps(row), flush=True)
            with (out / "metrics.jsonl").open("a") as fh:
                fh.write(json.dumps(row) + "\n")
    print(json.dumps({"backend": solver.describe() if hasattr(solver, "describe") else "cpu (numpy)",
                      "vertices": len(model.rest), "faces": len(model.faces), "steps": steps}), flush=True)
    try:
        while state.frame < steps:
            frame = state.frame + 1
            t = frame * dt
            body = scene.body_at(t)
            pins = scene.pins_at(t) if solver.has_pins else None
            att = scene.targets(body) if has_att else None
            measure = frame % check_stride == 0 or frame == steps
            terms = solver.step(state, previous_body, body, pins, att, compute_energy=measure)
            previous_body = body
            if frame % save_stride == 0 or frame == steps:
                saved_pos.append(solver.positions(state).copy() if hasattr(solver, "positions") else state.positions.copy())
                saved_body.append(body)
                saved_steps.append(frame)
            if measure:
                x = saved_pos[-1] if saved_steps[-1] == frame else solver.positions(state)
                ratio = model.edge_ratios(x)
                row = {"step": frame, "time": frame * dt, "seconds": time.monotonic() - started,
                       "edge_p99": float(np.quantile(ratio, 0.99)), "edge_max": float(ratio.max()),
                       "bad_edge_fraction": float((ratio > 4).mean()), "energy": terms,
                       "detections": solver.detections}
                pending.append(row)
            write_rows(wait=False)
        write_rows(wait=True)
    except (Exception, KeyboardInterrupt) as err:
        failure = f"{type(err).__name__}: {err}"
        raise
    finally:
        result = {"case": path.stem, "weights": str(weights_path), "steps": state.frame, "total_steps": steps,
                  "status": "failed" if failure else "complete", "failure": failure,
                  "seconds": round(time.monotonic() - started, 3)}
        np.savez(out / "rollout.npz", positions=np.stack(saved_pos), body_positions=np.stack(saved_body),
                 faces=scene.faces, body_faces=scene.body_faces, component_id=scene.components,
                 saved_steps=np.array(saved_steps), times=np.array(saved_steps) * dt, dt=dt * save_stride,
                 metadata_json=json.dumps(result))
        (out / "result.json").write_text(json.dumps(result, indent=2))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "webgpu", "cpu"))
    p.add_argument("--steps", type=int, default=None, help="stop early (tests)")
    a = p.parse_args()
    run_rollout(a.config, a.output, a.weights, a.device, a.steps)


if __name__ == "__main__":
    main()
