"""Fast colliders (SolverConfig.track_body): a thin paddle moving more than half its thickness in one step.

Without tracking the closest point on the moved paddle is on its back face, so the contact pushes the cloth out the
back (tunneling). With tracking the contact plane is the front face, carried with the paddle. Checks the NumPy query
against that, then the WebGPU and CUDA kernels against the NumPy query, with tracking on and off.
Usage: python tests/body_track_check.py [webgpu] [cuda]
"""
import sys

import numpy as np

from nedo_solver.config import Material, PhysicsConfig, SolverConfig
from nedo_solver.cpu import BodyQuery, push_out
from nedo_solver.infer import DEFAULT_WEIGHTS, load_weights
from nedo_solver.model import build_model

F32 = np.float32
HALF = np.array([0.01, 0.1, 0.1])  # paddle half size: 2 cm thick along x


def box(center):
    c = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float) * HALF + center
    q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]  # outward
    faces = np.array([t for a, b, c_, d in q for t in ((a, b, c_), (a, c_, d))], np.int64)
    return c.astype(F32), faces


def turn(p, angle, center):
    c, s = np.cos(angle), np.sin(angle)
    r = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])  # about z
    return ((p - center) @ r.T + center).astype(F32), r


def sheet():
    """A cloth sheet 1 cm in front of the paddle's front face (x = 0.02)."""
    n = 9
    u = np.linspace(-0.08, 0.08, n)
    rest = np.array([(0.02, a, b) for a in u for b in u], F32)
    q = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    faces = np.concatenate((np.stack((q, q + n, q + n + 1), 1), np.stack((q, q + n + 1, q + 1), 1)))
    return rest, faces


def main(backends):
    cloth, cfaces = sheet()
    bcur, bfaces = box(np.zeros(3))
    worst = 0.0
    cases = []
    for dx in (0.005, 0.015, 0.025, 0.06):
        for angle in (0.0, 0.1):
            nxt, r = turn(bcur + np.array([dx, 0, 0], F32), angle, np.array([dx, 0, 0]))
            cases.append((dx, angle, nxt, r))
            for track in (False, True):
                pts, disp, nrm = (a[:, 0] for a in BodyQuery(bfaces, 8, bcur, track).query(cloth, nxt, bcur))
                gap = ((cloth - pts) * nrm).sum(1)
                want = r @ np.array([1.0, 0, 0])
                ok = np.abs(nrm - want).max(1) < 1e-5
                if track:  # the front face, carried: normal R x, the gap 1 cm minus the paddle's move at the vertex
                    front = bcur[:, 0].max()
                    moved, _ = turn(np.c_[np.full(len(cloth), front), cloth[:, 1:]] + np.array([dx, 0, 0], F32),
                                    angle, np.array([dx, 0, 0]))
                    want_gap = ((cloth - moved) * want).sum(1)
                    assert ok.all() and np.allclose(gap, want_gap, atol=1e-5), (dx, angle, gap[:3], want_gap[:3])
                elif dx > 0.02 and angle == 0:
                    assert not ok.any(), "without tracking the paddle should push the sheet out its back"
                print(f"dx {dx:5.3f} turn {angle:.1f} track {track:d}: normals toward the sheet {ok.mean():4.0%}, "
                      f"min gap {gap.min() * 1000:7.2f} mm")
    for name in backends:
        if name == "cuda":
            from nedo_solver.cuda import CudaSolver as Gpu
        else:
            from nedo_solver.gpu import GpuSolver as Gpu
        model = build_model(cloth, cfaces, Material(), PhysicsConfig())
        w = load_weights(DEFAULT_WEIGHTS)
        for track in (False, True):
            s = Gpu(model, w, bfaces, bcur, SolverConfig(track_body=track))
            g = s.g
            for dx, angle, nxt, _ in cases:
                g.write(s.pos, cloth)
                g.write(s.bnext, nxt)
                g.write(s.bcur, bcur)
                s.body_contacts()
                got = [g.read(b, count=3 * s.n).reshape(-1, 3) for b in (s.bpts, s.bdisp, s.bnrm)]
                ref = [a[:, 0] for a in BodyQuery(bfaces, 8, bcur, track).query(cloth, nxt, bcur)]
                g.write(s.target, cloth)
                g.run("push_out", s.n, x=s.target, pts=s.bpts, nrm=s.bnrm, n=s.n, nc=1, radius=0.002)
                pushed = push_out(cloth, [a[:, None] for a in got], 0.002)
                got.append(g.read(s.target, count=3 * s.n).reshape(-1, 3))
                ref.append(pushed)
                if track:  # pushed out: no vertex is inside its carried contact plane
                    assert (((pushed - got[0]) * got[2]).sum(1) > 0.002 - 1e-6).all()
                err = [float(np.abs(a - b).max()) for a, b in zip(got, ref)]
                worst = np.maximum(worst, err)
                # normals: f32 rel/|rel| at mm gaps (the default query has the same 1e-5 spread)
                assert err[0] < 1e-6 and err[1] < 1e-6 and err[2] < 1e-4 and err[3] < 1e-5, (name, track, dx, angle, err)
            print(f"{name} track {track:d}: max |gpu - numpy| point {worst[0]:.1e} motion {worst[1]:.1e} "
                  f"normal {worst[2]:.1e} push_out {worst[3]:.1e}")
            worst = 0.0
    print("body track check ok")


if __name__ == "__main__":
    main(sys.argv[1:])
