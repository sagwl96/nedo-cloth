"""GPU GEMM vs NumPy float64 for every tile size, activation and residual, at awkward row counts."""
import math

import numpy as np

from nedo_solver.gpu import Gpu

g = Gpu()
rng = np.random.default_rng(0)
erf = np.vectorize(math.erf)
acts = {"none": lambda v: v, "silu": lambda v: v / (1 + np.exp(-v)), "gelu": lambda v: 0.5 * v * (1 + erf(v / math.sqrt(2)))}
worst = 0.0
for n in (37, 3000, 3100, 9000):  # tile rows 32 / 32 / 64 / 128
    for K, O in ((96, 96), (96, 384), (384, 96)):
        x = rng.standard_normal((n, K)).astype(np.float32)
        w = (rng.standard_normal((O, K)) / np.sqrt(K)).astype(np.float32)
        b = rng.standard_normal(O).astype(np.float32)
        res = rng.standard_normal((n, O)).astype(np.float32)
        for act in acts:
            for use_res in (False, True):
                out = g.buf(nbytes=4 * n * O)
                g.gemm(g.buf(x), (g.buf(w), g.buf(b)), out, n, K, O, act=act, res=g.buf(res) if use_res else None,
                       site=f"t{n}{K}{O}{act}{use_res}")
                got = g.read(out, count=n * O).reshape(n, O)
                ref = acts[act](x.astype(np.float64) @ w.T.astype(np.float64) + b) + (res if use_res else 0)
                err = np.abs(got - ref).max() / max(np.abs(ref).max(), 1)
                worst = max(worst, err)
                assert err < 2e-5, (n, K, O, act, use_res, err)
print(f"GEMM OK on {g.describe()}: worst relative error {worst:.2e}")
