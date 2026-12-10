"""Compare two rollout.npz files (per saved step): position error, edge stats, self-intersections, body depth.

python tests/trajectory_parity.py ref/rollout.npz port/rollout.npz plan.yaml [max_steps]
"""
import json
import sys
from pathlib import Path

import numpy as np

from nedo_solver import cpu
from nedo_solver.geometry import cross, dot
from nedo_solver.infer import load_plan_and_scene
from nedo_solver.model import build_model


def edge_triangle_intersections(x, model):
    """Count cloth edges that pass through a non-incident cloth triangle (exact segment-triangle test)."""
    f = model.faces
    e = model.edges
    tri = x[f]
    lo, hi = tri.min(1), tri.max(1)
    seg = x[e]
    elo, ehi = seg.min(1), seg.max(1)
    rows, prims = cpu._grid_candidates(0.5 * (elo + ehi), 0.5 * (lo + hi),
                                       max(float((hi - lo).max()), float((ehi - elo).max())) + 1e-6)
    ok = ~(((ehi[rows] < lo[prims]) | (hi[prims] < elo[rows])).any(1))
    rows, prims = rows[ok], prims[ok]
    ev, fv = e[rows], f[prims]
    ok = (ev[:, :1] != fv).all(1) & (ev[:, 1:] != fv).all(1)
    rows, prims = rows[ok], prims[ok]
    p, q = x[e[rows, 0]].astype(np.float64), x[e[rows, 1]].astype(np.float64)
    a, b, c = (x[f[prims, k]].astype(np.float64) for k in range(3))
    n = cross(b - a, c - a)
    dp, dq = dot(p - a, n), dot(q - a, n)
    cross_plane = (dp * dq) < 0
    t = dp / np.where(dp - dq == 0, 1, dp - dq)
    s = p + t[:, None] * (q - p)
    inside = (dot(cross(b - a, s - a), n) >= 0) & (dot(cross(c - b, s - b), n) >= 0) & (dot(cross(a - c, s - c), n) >= 0)
    return int((cross_plane & inside).sum())


def main():
    ref, got, plan_path = sys.argv[1:4]
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else None
    R, G = np.load(ref), np.load(got)
    plan, config, scene = load_plan_and_scene(Path(plan_path))
    model = build_model(scene.rest, scene.faces, config.material, config.physics, pinned=scene.pin_mask,
                        filter_rings=config.solver.filter_rings, tets=scene.tets, tet_lame=scene.tet_lame, tet_density=scene.tet_density,
                        rest_exclusion_radius=config.solver.rest_exclusion_radius)
    order = scene.vertex_order  # rollouts are in the scene's own order; the model in the solver's
    common = sorted(set(R["saved_steps"].tolist()) & set(G["saved_steps"].tolist()))
    if limit:
        common = [s for s in common if s <= limit]
    ri = {s: i for i, s in enumerate(R["saved_steps"])}
    gi = {s: i for i, s in enumerate(G["saved_steps"])}
    bq = cpu.BodyQuery(scene.body_faces, len(scene.body_at(0)), scene.body_at(0)) if len(scene.body_faces) else None
    report_every = max(1, len(common) // 12)
    rows = []
    for k, s in enumerate(common):
        a, b = R["positions"][ri[s]], G["positions"][gi[s]]
        err = np.linalg.norm(a - b, axis=1)
        row = {"step": int(s), "max_err_mm": float(err.max() * 1e3), "mean_err_mm": float(err.mean() * 1e3)}
        if k % report_every == 0 or s == common[-1]:
            for tag, x in (("ref", a), ("port", b)):
                x = x if order is None else x[order]
                ratio = model.edge_ratios(x)
                row[f"{tag}_edge_p99"] = round(float(np.quantile(ratio, 0.99)), 4)
                row[f"{tag}_edge_max"] = round(float(ratio.max()), 4)
                row[f"{tag}_self_isect"] = edge_triangle_intersections(x, model)
                if bq is not None:
                    body = R["body_positions"][ri[s]]
                    pts, _, nrm = bq.query(x, body, body)
                    gap = ((x[:, None] - pts) * nrm).sum(-1)
                    row[f"{tag}_body_depth_mm"] = round(float(np.clip(-gap, 0, None).max() * 1e3), 3)
            print(json.dumps(row), flush=True)
        rows.append(row)
    err = np.array([r["max_err_mm"] for r in rows])
    print(json.dumps({"steps_compared": len(rows), "max_err_mm_overall": float(err.max()),
                      "mean_of_mean_err_mm": float(np.mean([r["mean_err_mm"] for r in rows]))}))


if __name__ == "__main__":
    main()
