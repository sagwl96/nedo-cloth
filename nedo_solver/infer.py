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

from .config import load_config, read_plan
from .damage import Damage
from .forces import wind_force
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
                        face_material=scene.face_material, vertex_friction=scene.vertex_friction,
                        tets=scene.tets, tet_lame=scene.tet_lame, tet_density=scene.tet_density,
                        rest_exclusion_radius=config.solver.rest_exclusion_radius)
    att_k = plan.get("attachment_stiffness", 0.0)
    att_ids = scene.attach_ids() if att_k else scene.attachment_ids[:0]
    stitch = None
    if len(scene.stitch_indices) or len(att_ids):
        k = plan["stitch_stiffness"] if len(scene.stitch_indices) else 0.0
        stitch = (scene.stitch_indices, scene.stitch_ratios, k, att_ids, att_k)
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
    live = open(out / "live.f32", "wb")  # every saved frame as it is solved (the add-on's live preview)
    live.write(np.ascontiguousarray(saved_pos[0], "<f4").tobytes())
    live.flush()
    # Wind: one force per frame (save_stride steps) from the last saved positions and their frame velocity.
    turbulence, frame_dt = float(plan.get("wind_turbulence", 0.0)), save_stride * dt
    force, wind_x, wind_v = None, state.positions.copy(), state.velocity.copy()
    damage = None
    if scene.damage is not None:  # tearing / plasticity, rate per second -> fraction per frame
        pad = len(model.faces) - len(scene.faces)  # soft-body surface faces: they never tear or flow
        d = {k: np.concatenate((v, np.zeros(pad))) for k, v in scene.damage.items()}
        damage = Damage(model, d["tear"], d["stretch_yield"], d["bend_yield"], 1 - np.exp(-d["rate"] * frame_dt))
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
            att = scene.attach_targets(body, t) if has_att else None
            measure = frame % check_stride == 0 or frame == steps
            if scene.wind_frames is not None and (frame - 1) % save_stride == 0:
                t0 = (frame - 1) * dt
                force = wind_force(wind_x, wind_v, model.faces, model.vertex_mass, scene.wind_at(t0), turbulence,
                                   t0, frame_dt).astype(np.float32)
            terms = solver.step(state, previous_body, body, pins, att, compute_energy=measure, force=force)
            previous_body = body
            if frame % save_stride == 0 or frame == steps:
                saved_pos.append(solver.positions(state).copy() if hasattr(solver, "positions") else state.positions.copy())
                saved_body.append(body)
                saved_steps.append(frame)
                live.write(np.ascontiguousarray(saved_pos[-1], "<f4").tobytes())
                live.flush()
                if scene.wind_frames is not None:
                    wind_v = (saved_pos[-1] - wind_x) / np.float32(frame_dt)
                    wind_x = saved_pos[-1]
            if damage is not None and (damage.tears or frame % save_stride == 0):
                # tears every step (a rip runs fast), plastic flow once per frame; the frame a face shows torn
                x = saved_pos[-1] if saved_steps[-1] == frame else (
                    solver.positions(state) if hasattr(solver, "positions") else state.positions)
                if damage.update(x, -(-frame // save_stride), plastic=frame % save_stride == 0):
                    solver.update_model(state)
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
        live.close()
        result = {"case": path.stem, "weights": str(weights_path), "steps": state.frame, "total_steps": steps,
                  "status": "failed" if failure else "complete", "failure": failure,
                  "seconds": round(time.monotonic() - started, 3)}
        extra = {}
        if damage is not None:
            result["damage"] = damage.stats()
            extra["face_tear_frame"] = damage.tear_frame  # saved-frame index of each face's tear, -1: never
        positions, faces = np.stack(saved_pos), scene.faces
        if scene.vertex_order is not None:  # back to the scene's own vertex order
            positions = positions[:, np.argsort(scene.vertex_order)]
            faces = scene.vertex_order[model.faces]
        np.savez(out / "rollout.npz", positions=positions, body_positions=np.stack(saved_body),
                 faces=faces, body_faces=scene.body_faces, component_id=scene.components,
                 saved_steps=np.array(saved_steps), times=np.array(saved_steps) * dt, dt=dt * save_stride,
                 metadata_json=json.dumps(result), **extra)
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
