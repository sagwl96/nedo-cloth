"""Op-by-op: WebGPU kernels vs the NumPy port on the same state (no torch needed)."""
import sys
from pathlib import Path
import numpy as np
import os
from nedo_solver.gpu import F32, GpuSolver
from nedo_solver.infer import load_plan_and_scene, load_weights, DEFAULT_WEIGHTS
from nedo_solver.model import build_model
if os.environ.get("NEDO_DEVICE") == "cuda":  # same checks on the Warp backend
    from nedo_solver.cuda import CudaSolver as GpuSolver  # noqa: F811
from nedo_solver.solver import Solver, State


def selftest_ops(model, weights, cand, inert, x, body, pairs, grad_ref, net_ref, ref_pos, proposal, dat_ref, force=None,
                 energy=None, cpu=None):
    """Compare GPU ops with the CPU port on identical inputs."""
    s = GpuSolver(model, weights, np.zeros((0, 3), np.int64), np.zeros((0, 3), F32), config.solver)  # the plan's solver settings (query radius) as the CPU reference
    g = s.g
    print("GPU:", g.describe())
    if os.environ.get("NEDO_MUTATE"):  # tearing / plasticity: change the model in place, upload, recompute the ref
        rng = np.random.default_rng(2)
        model.bending_rest[:] = rng.uniform(-1, 1, len(model.bending_rest))
        torn = rng.random(len(model.faces)) < 0.05
        model.face_stiffness[torn] = 0
        model.faces[torn] = model.faces[torn][:, :1]
        model.bending_weight[rng.random(len(model.hinges)) < 0.05] = 0
        model.dm_inverse *= np.float32(0.9)
        model.face_area *= np.float32(1.2)
        s.update_model(None)
        grad_ref = energy.gradient(cand, inert, x, body, pairs)
        net_ref = (net_ref[0], *cpu.network(grad_ref, net_ref[0], model.pinned))
        pairs_ref = cpu.detect(ref_pos)[1]  # torn faces drop out of the contacts
        print(f"mutated model: {torn.sum()} torn faces, random rest angles")

    else:
        pairs_ref = pairs

    def rep(name, ref, got):
        err = np.abs(np.asarray(ref, np.float64) - got).max()
        print(f"  gpu {name:22s} max|err| {err:.3e}  max|ref| {np.abs(ref).max():.3e}")

    g.write(s.pos, x)
    g.write(s.inertial, inert)
    g.write(s.cand, cand)
    g.write(s.ref, ref_pos)
    if force is not None:
        g.write(s.fext, force)
    if body is not None:
        s.nc = body[0].shape[1]
        s.bpts, s.bdisp, s.bnrm = (g.buf(a) for a in body)
    for k, (a, b) in (("vt", (pairs.vt_v, pairs.vt_f)), ("ee", (pairs.ee_a, pairs.ee_b))):
        s.pairs[k] = g.buf(np.stack((a, b), 1), dtype=np.uint32)
        s.cap[k] = max(len(a), 1)
    g.write(s.dstate, np.array([0, 0, len(pairs.vt_v), len(pairs.ee_a)], np.uint32), np.uint32)
    s.gate(2)
    s.gradient(s.cand)
    gg = g.read(s.grad, count=3 * s.n).reshape(-1, 3)
    rep("gradient", grad_ref, gg)
    (lg, lu, ls), upd, hist = net_ref
    g.write(s.grad, grad_ref)
    g.write(s.lastg, lg)
    g.write(s.lastu, lu)
    g.write(s.ls, ls.ravel())
    s.network(s.cand)
    prop = g.read(s.prop, count=3 * s.n).reshape(-1, 3)
    rep("network update", upd, prop - cand)
    rep("log_scale", hist[2].ravel(), g.read(s.ls_new, count=3))
    g.write(s.prop, proposal)
    refresh = s.project(s.prop, s.cand)
    rep("DAT positions", dat_ref, g.read(s.outp, count=3 * s.n).reshape(-1, 3))
    # detect in a fresh solver: the pair buffers above came from this test (the kernels' bind groups and dispatch
    # sizes are made for the solver's own buffers)
    s = GpuSolver(model, weights, np.zeros((0, 3), np.int64), np.zeros((0, 3), F32), config.solver)  # the plan's solver settings (query radius) as the CPU reference
    s.g.write(s.ref, ref_pos)
    s.detect(s.ref)
    _, _, _, _, gp = s.readback()
    A = set(zip(pairs_ref.vt_v.tolist(), pairs_ref.vt_f.tolist()))
    B = set(zip(gp.vt_v.tolist(), gp.vt_f.tolist()))
    C = set(zip(pairs_ref.ee_a.tolist(), pairs_ref.ee_b.tolist()))
    D = set(zip(gp.ee_a.tolist(), gp.ee_b.tolist()))
    print(f"  gpu detect: VT ref {len(A)} gpu {len(B)} common {len(A & B)}; EE ref {len(C)} gpu {len(D)} common {len(C & D)}")

plan_path, warm, scale = Path(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
plan, config, scene = load_plan_and_scene(plan_path)
mixed = {}
if os.environ.get("NEDO_MIXED_MATERIAL"):  # per-face material / per-vertex friction (add-on per-object material)
    rng = np.random.default_rng(0)
    nf, mat = len(scene.faces), config.material
    mixed = dict(face_material={k: getattr(mat, k) * rng.uniform(0.5, 2.0, nf) for k in ("tri_ke", "tri_ka", "edge_ke", "density")},
                 vertex_friction=rng.uniform(0.1, 1.0, len(scene.rest)))
    print("mixed per-face material")
model = build_model(scene.rest, scene.faces, config.material, config.physics, pinned=scene.pin_mask,
                    filter_rings=config.solver.filter_rings, tets=scene.tets, tet_lame=scene.tet_lame,
                    tet_density=scene.tet_density, rest_exclusion_radius=config.solver.rest_exclusion_radius, **mixed)
if model.tets is not None:
    print(f"soft body: {len(model.tets)} tets, {model.n_surface} of {len(model.rest)} vertices on the surface")
w = load_weights(DEFAULT_WEIGHTS)
dt = config.physics.dt
s = Solver(model, w, scene.body_faces, scene.body_at(0), config.solver)
st = State(scene.positions, scene.velocity)
prev = scene.body_at(0)
for f in range(1, warm + 1):
    body = scene.body_at(f * dt)
    s.step(st, prev, body, scene.pins_at(f * dt) if s.has_pins else None)
    prev = body
body = scene.body_at((warm + 1) * dt)
s.prepare(st, prev, body, None, None)
for _ in range(3):
    s.iterate(st, None)
ref, pairs = st.snapshot
force = None
if os.environ.get("NEDO_FORCE"):  # external force (wind) in the gradient
    force = (np.random.default_rng(1).normal(size=st.candidate.shape) * 1e-3).astype(np.float32)
    s.energy.force = force
    print("external force")
g = s.energy.gradient(st.candidate, st.inertial, st.positions, st.body, pairs)
hist = st.history
u, hp = s.network(g, hist, model.pinned)
proposal = st.candidate + scale * u
pos, refresh = s.dat.project(ref, pairs, proposal, st.candidate)
print(f"pairs vt {len(pairs.vt_v)} ee {len(pairs.ee_a)}; DAT truncated {(np.abs(pos - proposal).max(1) > 0).sum()} vertices, refresh {refresh}")
selftest_ops(model, w, st.candidate, st.inertial, st.positions, st.body, pairs, g, (hist, u, hp), ref, proposal, pos,
             force, s.energy, s)
