"""CUDA (Warp fp16 tile) learned optimizer vs the NumPy float32 network on one state, plus kernel times.
usage: tests/cuda_net_check.py <plan.yaml> [calls]   (NEDO_CUDA_BM / _BLOCK / _CH pick the tile sizes)"""
import sys
from pathlib import Path

import numpy as np
import warp as wp

from nedo_wgpu import cpu, cuda_net
from nedo_wgpu.infer import DEFAULT_WEIGHTS, load_plan_and_scene, load_weights
from nedo_wgpu.model import build_model

plan, config, scene = load_plan_and_scene(Path(sys.argv[1]))
calls = int(sys.argv[2]) if len(sys.argv) > 2 else 20
model = build_model(scene.rest, scene.faces, config.material, config.physics, pinned=scene.pin_mask,
                    filter_rings=config.solver.filter_rings)
w = load_weights(DEFAULT_WEIGHTS)
n = len(model.rest)
rng = np.random.default_rng(0)
grad = (rng.standard_normal((n, 3)) * 1e-3).astype(np.float32)
lastg = (rng.standard_normal((n, 3)) * 1e-3).astype(np.float32)
lastu = (rng.standard_normal((n, 3)) * 1e-4).astype(np.float32)
ls = np.full((1, 3), -7.0, np.float32)
cand = rng.standard_normal((n, 3)).astype(np.float32)
upd_ref, (_, _, ls_ref) = cpu.Network(w, cpu.mesh_graph(model.edges, n))((grad), (lastg, lastu, ls), model.pinned)

wp.config.quiet = True
dev = wp.get_device("cuda:0")
net = cuda_net.Network(w, model, dev)
A = lambda x, dt=float: wp.array(np.ascontiguousarray(x).ravel(), dtype=dt, device=dev)  # noqa: E731
args = [A(grad), A(model.pinned.astype(np.int32), wp.int32), A(lastg), A(lastu), A(ls), A(cand), A(np.zeros(3 * n)),
        A(np.zeros(3)), A(np.zeros(3 * n))]
net(*args)
wp.synchronize()
upd = args[8].numpy().reshape(-1, 3) - cand
ls_new = args[7].numpy()
err = np.abs(upd - upd_ref).max() / np.abs(upd_ref).max()
print(f"BM {cuda_net.BM} BLOCK {cuda_net.BLOCK} CH {cuda_net.CH}: update rel err {err:.2e}, "
      f"log_scale err {np.abs(ls_new - ls_ref.ravel()).max():.2e}")
with wp.ScopedTimer("net", cuda_filter=wp.TIMING_KERNEL, report_func=lambda *a, **k: None, synchronize=True) as tm:
    for _ in range(calls):
        net(*args)
agg = {}
for r in tm.timing_results:
    agg[r.name.split("kernel ")[-1].rsplit("_", 1)[0]] = agg.get(r.name.split("kernel ")[-1].rsplit("_", 1)[0], 0) + r.elapsed
print(f"  network {sum(agg.values()) / calls * 1000:.0f} us per call: "
      + ", ".join(f"{k} {v / calls * 1000:.0f}" for k, v in sorted(agg.items(), key=lambda kv: -kv[1])))
assert err < 2e-2, err
