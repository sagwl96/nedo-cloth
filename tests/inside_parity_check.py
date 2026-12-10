"""Inside/outside of a collider: the NumPy and WebGPU body queries against Warp's mesh_query_point_sign_parity (what
nedo and the CUDA backend use), on an open ground plane, a closed box and a closed sphere.

A vertex below an open plane must count as inside (its contact normal points up), or the contact pushes it on down.
Usage: python tests/inside_parity_check.py [webgpu] [warp]
"""
import sys

import numpy as np

from nedo_solver.config import Material, PhysicsConfig, SolverConfig
from nedo_solver.cpu import BodyQuery
from nedo_solver.infer import DEFAULT_WEIGHTS, load_weights
from nedo_solver.model import build_model

F32 = np.float32


def plane(n=17, size=1.0):
    u = np.linspace(-size / 2, size / 2, n)
    v = np.array([(a, 0.0, b) for a in u for b in u], F32)  # y = 0, normal +y
    q = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    return v, np.concatenate((np.stack((q, q + 1, q + n + 1), 1), np.stack((q, q + n + 1, q + n), 1)))


def box():
    c = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], F32) * F32(0.2)
    q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return c, np.array([t for a, b, c_, d in q for t in ((a, b, c_), (a, c_, d))], np.int64)


def sphere(n_lat=10, n_lon=20, r=0.25):
    th = np.linspace(0, np.pi, n_lat + 1)[1:-1]
    ph = np.linspace(0, 2 * np.pi, n_lon, endpoint=False)
    ring = np.stack([np.outer(np.sin(th), np.cos(ph)), np.outer(np.cos(th), np.ones(n_lon)),
                     np.outer(np.sin(th), np.sin(ph))], -1).reshape(-1, 3)
    v = (np.concatenate(([[0, 1, 0]], ring, [[0, -1, 0]])) * r).astype(F32)
    f, last = [], 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        f += [(0, 1 + (j + 1) % n_lon, 1 + j), (len(v) - 1, last + j, last + (j + 1) % n_lon)]
    for i in range(n_lat - 2):
        for j in range(n_lon):
            a, b = 1 + i * n_lon + j, 1 + i * n_lon + (j + 1) % n_lon
            f += [(a, b, a + n_lon), (b, b + n_lon, a + n_lon)]
    return v, np.array(f, np.int64)


def sign_of(p, pts, nrm):
    return np.sign(((p - pts) * nrm).sum(1))


def main(backends):
    rng = np.random.default_rng(0)
    p = rng.uniform(-0.4, 0.4, (3000, 3)).astype(F32)
    for name, (bv, bf) in (("plane", plane()), ("box", box()), ("sphere", sphere())):
        pts, _, nrm = (a[:, 0] for a in BodyQuery(bf, len(bv), bv).query(p, bv, bv))
        far = np.linalg.norm(p - pts, axis=1) > 1e-4  # on the surface the sign has no meaning
        ref = sign_of(p, pts, nrm)
        if name == "plane":  # over the plane, or under it where the parity ray goes through it: the normal points up
            from nedo_solver.cpu import RAY
            hit = p - (np.minimum(p[:, 1], 0) / RAY[1])[:, None] * RAY  # where the ray from below meets y = 0
            over = (np.abs(hit[:, 0]) < 0.49) & (np.abs(hit[:, 2]) < 0.49) & far
            assert (nrm[over & (p[:, 1] < 0), 1] > 0.99).all(), "below an open plane: the normal points up"
            assert (nrm[over & (p[:, 1] > 0), 1] > 0.99).all()
        if name != "plane":  # closed: inside = in the shape
            inner = (np.abs(p) < 0.2).all(1) if name == "box" else np.linalg.norm(p, axis=1) < 0.24
            outer = (np.abs(p) > 0.2).any(1) if name == "box" else np.linalg.norm(p, axis=1) > 0.26
            assert (ref[inner & far] < 0).all() and (ref[outer & far] > 0).all(), name
        line = f"{name:6s}: {int((ref[far] < 0).sum())} of {int(far.sum())} points inside"
        if "warp" in backends:
            import warp as wp
            wp.config.quiet = True
            mesh = wp.Mesh(wp.array(bv, dtype=wp.vec3), wp.array(bf.ravel().astype(np.int32), dtype=wp.int32))
            out = wp.zeros(len(p), dtype=float)

            @wp.kernel
            def q(m: wp.uint64, x: wp.array(dtype=wp.vec3), s: wp.array(dtype=float)):
                i = wp.tid()
                s[i] = wp.mesh_query_point_sign_parity(m, x[i], 1.0e6).sign
            wp.launch(q, len(p), [mesh.id, wp.array(p, dtype=wp.vec3), out])
            bad = int((out.numpy()[far] != ref[far]).sum())
            assert bad == 0, f"{name}: numpy and Warp disagree on {bad} points"
            line += ", warp agrees"
        if "webgpu" in backends:
            from nedo_solver.gpu import GpuSolver
            cv = rng.uniform(-0.1, 0.1, (3, 3)).astype(F32)  # the solver needs a cloth; its vertices are replaced
            model = build_model(np.concatenate((cv, p)), np.array([[0, 1, 2]]), Material(), PhysicsConfig())
            s = GpuSolver(model, load_weights(DEFAULT_WEIGHTS), bf, bv, SolverConfig())
            s.g.write(s.pos, model.rest)
            s.g.write(s.bnext, bv)
            s.g.write(s.bcur, bv)
            s.body_contacts()
            gp, gn = (s.g.read(b, count=3 * s.n).reshape(-1, 3)[3:] for b in (s.bpts, s.bnrm))
            bad = int((sign_of(p, gp, gn)[far] != ref[far]).sum())
            assert bad == 0, f"{name}: numpy and WebGPU disagree on {bad} points"
            line += ", webgpu agrees"
        print(line)
    print("inside parity check ok")


if __name__ == "__main__":
    main(sys.argv[1:])
