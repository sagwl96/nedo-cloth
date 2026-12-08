"""Learned optimizer on the tensor cores (Warp tiles), after nedo's fused fp16 Triton pipeline (nedo/nn/fused.py):
fp16 activations and weights, fp32 sums between blocks, norm2 / output_norm folded into the next layer,
deterministic fixed-point mean pool."""
import os

import numpy as np
import warp as wp

from .cpu import mesh_graph

wp.set_module_options({"enable_backward": False})  # forward only: half the compile time
H = wp.float16
BM = int(os.environ.get("NEDO_CUDA_BM", 32))  # rows per tile block (tuning: env, see tests)
BLOCK = int(os.environ.get("NEDO_CUDA_BLOCK", 256))  # threads per tile block
CH = int(os.environ.get("NEDO_CUDA_CH", 64))  # MLP hidden units per chunk
TINY = wp.constant(1.1754943508222875e-38)
POOL = wp.constant(4294967296.0)  # 2^32 fixed point for the pool sums (atomic, order independent)
FA = wp.array(dtype=float)
F2 = wp.array2d(dtype=float)
H2 = wp.array2d(dtype=H)


@wp.func
def silu(x: float):
    return x / (1.0 + wp.exp(-x))


@wp.func
def gelu(x: float):
    return 0.5 * x * (1.0 + wp.erf(x * 0.7071067811865476))


@wp.func
def gelu_bias(v: H, b: float):
    return H(gelu(float(v) + b))


@wp.func
def unfix(x: wp.int64, scale: float):
    return float(x) * scale


@wp.func
def log_scale_step(z: float, ls: float):
    return wp.max(ls + (2.0 * wp.tanh(z * 0.5) - 1.0), -20.0)


@wp.func
def sq_scaled(x: float, peak: float):
    s = x / wp.where(peak > 0.0, peak, 1.0)
    return s * s


@wp.func
def fixed(x: float):
    return wp.int64(x * POOL)


# ---------------------------------------------------------------- statistics and features
@wp.kernel
def net_raw(grad: FA, pinned: wp.array(dtype=wp.int32), raw: FA, n: int):
    i = wp.tid()
    if i < 3 * n:
        raw[i] = wp.where(pinned[i // 3] != 0, 0.0, grad[i])


@wp.kernel
def net_part(raw: FA, stats: FA, nparts: int):
    b = wp.tid()
    t = wp.tile_load(raw, shape=1024, offset=b * 1024)
    peak = wp.tile_max(wp.tile_map(wp.abs, t))
    sq = wp.tile_sum(wp.tile_map(sq_scaled, t, wp.tile_extract(peak, 0)))
    wp.tile_store(stats, peak, offset=b)
    wp.tile_store(stats, sq, offset=nparts + b)


@wp.kernel
def net_feat(raw: FA, lastg: FA, lastu: FA, ls: FA, pinned: wp.array(dtype=wp.int32), stats: FA, feat: H2,
             n: int, nparts: int, count: float):
    r = wp.tid()
    if r >= n:
        return
    peak = float(0.0)
    for j in range(nparts):
        peak = wp.max(peak, stats[j])
    ms = float(0.0)
    for j in range(nparts):  # nedo: part sums of (x / part peak)^2, rescaled to the global peak
        ratio = stats[j] / wp.where(peak > 0.0, peak, 1.0)
        ms += stats[nparts + j] * ratio * ratio
    rms = wp.max(peak * wp.sqrt(wp.max(ms / count, TINY)), TINY)
    keep = wp.where(pinned[r] != 0, 0.0, 1.0)
    for c in range(3):
        step = wp.max(wp.exp(ls[c]), TINY)
        feat[r, c] = H(10.0 * wp.tanh(raw[3 * r + c] / rms * 0.1))
        feat[r, 3 + c] = H(10.0 * wp.tanh(keep * lastg[3 * r + c] / rms * 0.1))
        feat[r, 6 + c] = H(10.0 * wp.tanh(keep * lastu[3 * r + c] / step * 0.1))


@wp.func
def sq(x: float):
    return x * x


@wp.func
def mean96(x: float):
    return x * (1.0 / 96.0)


@wp.func
def rstd96(var: float):
    return 1.0 / wp.sqrt(var * (1.0 / 96.0) + 1e-5)


@wp.func
def silu_bias(v: H, b: float):
    return H(silu(float(v) + b))


# ---------------------------------------------------------------- tile kernels (BM rows per block)
# Layer norm of a (BM, 96) tile: row sums with tile_sum(axis=1), at the end of the kernel that makes its input.
@wp.kernel
def net_encode(feat: H2, w1: H2, b1: FA, w2: H2, b2: FA, g1: FA, be1: FA, h0: F2, v: H2):
    i = wp.tid()
    f = wp.tile_load(feat, shape=(BM, 16), offset=(i * BM, 0))
    a = wp.tile_matmul(f, wp.tile_load(w1, shape=(16, 96)))
    a = wp.tile_map(silu_bias, a, wp.tile_broadcast(wp.tile_load(b1, shape=96), shape=(BM, 96)))
    h = wp.tile_astype(wp.tile_matmul(a, wp.tile_load(w2, shape=(96, 96))), float)
    h = h + wp.tile_broadcast(wp.tile_load(b2, shape=96), shape=(BM, 96))
    wp.tile_store(h0, h, offset=(i * BM, 0))
    c = h - wp.tile_broadcast(wp.tile_reshape(wp.tile_map(mean96, wp.tile_sum(h, axis=1)), shape=(BM, 1)), shape=(BM, 96))
    inv = wp.tile_map(rstd96, wp.tile_sum(wp.tile_map(sq, c), axis=1))
    y = wp.tile_map(wp.mul, c, wp.tile_broadcast(wp.tile_reshape(inv, shape=(BM, 1)), shape=(BM, 96)))
    y = wp.tile_map(wp.mul, y, wp.tile_broadcast(wp.tile_load(g1, shape=96), shape=(BM, 96)))
    y = y + wp.tile_broadcast(wp.tile_load(be1, shape=96), shape=(BM, 96))
    wp.tile_store(v, wp.tile_astype(y, H), offset=(i * BM, 0))


@wp.kernel
def net_project(v: H2, nbr: wp.array(dtype=wp.int32), bdeg: wp.array(dtype=wp.int32), invdeg: FA,
                h0: F2, p: H2, bp: FA, r: F2, x2: H2, padded: int):
    i = wp.tid()
    m = wp.tile_zeros(shape=(BM, 96), dtype=float)
    for s in range(bdeg[i]):  # neighbour mean: gather V rows; padded slots are -1 and read as zero
        idx = wp.tile_load(nbr, shape=BM, offset=s * padded + i * BM)
        m += wp.tile_astype(wp.tile_load_indexed(v, idx, shape=(BM, 96), offset=(0, 0), axis=0), float)
    inv = wp.tile_broadcast(wp.tile_reshape(wp.tile_load(invdeg, shape=BM, offset=i * BM), shape=(BM, 1)), shape=(BM, 96))
    m = wp.tile_map(wp.mul, m, inv)
    y = wp.tile_astype(wp.tile_matmul(wp.tile_astype(m, H), wp.tile_load(p, shape=(96, 96))), float)
    y = y + wp.tile_broadcast(wp.tile_load(bp, shape=96), shape=(BM, 96))
    y = y + wp.tile_load(h0, shape=(BM, 96), offset=(i * BM, 0))
    wp.tile_store(r, y, offset=(i * BM, 0))
    c = y - wp.tile_broadcast(wp.tile_reshape(wp.tile_map(mean96, wp.tile_sum(y, axis=1)), shape=(BM, 1)), shape=(BM, 96))
    rs = wp.tile_map(rstd96, wp.tile_sum(wp.tile_map(sq, c), axis=1))
    c = wp.tile_map(wp.mul, c, wp.tile_broadcast(wp.tile_reshape(rs, shape=(BM, 1)), shape=(BM, 96)))
    wp.tile_store(x2, wp.tile_astype(c, H), offset=(i * BM, 0))  # norm2's scale and shift are folded into mlp.0


@wp.kernel
def net_mlp(x2: H2, w3: H2, b3: FA, w4: H2, b4: FA, r: F2, z: H2, chunks: int):
    i = wp.tid()
    x = wp.tile_load(x2, shape=(BM, 96), offset=(i * BM, 0))
    acc = wp.tile_load(r, shape=(BM, 96), offset=(i * BM, 0))
    for c in range(chunks):  # hidden units in chunks of CH (a runtime loop: one set of tiles in shared memory)
        t = wp.tile_matmul(x, wp.tile_load(w3, shape=(96, CH), offset=(0, c * CH)))
        t = wp.tile_map(gelu_bias, t, wp.tile_broadcast(wp.tile_load(b3, shape=CH, offset=c * CH), shape=(BM, CH)))
        acc += wp.tile_astype(wp.tile_matmul(t, wp.tile_load(w4, shape=(CH, 96), offset=(c * CH, 0))), float)
    h = acc + wp.tile_broadcast(wp.tile_load(b4, shape=96), shape=(BM, 96))
    cc = h - wp.tile_broadcast(wp.tile_reshape(wp.tile_map(mean96, wp.tile_sum(h, axis=1)), shape=(BM, 1)), shape=(BM, 96))
    rs = wp.tile_map(rstd96, wp.tile_sum(wp.tile_map(sq, cc), axis=1))
    cc = wp.tile_map(wp.mul, cc, wp.tile_broadcast(wp.tile_reshape(rs, shape=(BM, 1)), shape=(BM, 96)))
    wp.tile_store(z, wp.tile_astype(cc, H), offset=(i * BM, 0))  # output_norm is folded into the heads


@wp.kernel
def net_direction(z: H2, rowmask: FA, d1: H2, bd1: FA, d2: H2, bd2: FA, pool: wp.array(dtype=wp.int64), direction: F2):
    i = wp.tid()
    x = wp.tile_load(z, shape=(BM, 96), offset=(i * BM, 0))
    keep = wp.tile_broadcast(wp.tile_reshape(wp.tile_load(rowmask, shape=BM, offset=i * BM), shape=(BM, 1)), shape=(BM, 96))
    wp.tile_atomic_add(pool, wp.tile_map(fixed, wp.tile_sum(wp.tile_map(wp.mul, wp.tile_astype(x, float), keep), axis=0)))
    u = wp.tile_matmul(x, wp.tile_load(d1, shape=(96, 96)))
    u = wp.tile_map(silu_bias, u, wp.tile_broadcast(wp.tile_load(bd1, shape=96), shape=(BM, 96)))
    d = wp.tile_astype(wp.tile_matmul(u, wp.tile_load(d2, shape=(96, 16))), float)
    d = wp.tile_map(wp.tanh, d + wp.tile_broadcast(wp.tile_load(bd2, shape=16), shape=(BM, 16)))
    wp.tile_store(direction, d, offset=(i * BM, 0))


# ---------------------------------------------------------------- scale head and proposal
@wp.kernel
def net_scale(pool: wp.array(dtype=wp.int64), s1: F2, bs1: FA, s2: F2, bs2: FA, ls: FA, ls_new: FA, scale: float):
    _i = wp.tid()  # one block: pooled mean -> scale_head (96 -> 96 -> 3, padded to 4) -> new log step size
    p = wp.tile_reshape(wp.tile_map(unfix, wp.tile_load(pool, shape=96), scale), shape=(1, 96))
    y = wp.tile_matmul(p, wp.tile_load(s1, shape=(96, 96))) + wp.tile_reshape(wp.tile_load(bs1, shape=96), shape=(1, 96))
    z = wp.tile_matmul(wp.tile_map(silu, y), wp.tile_load(s2, shape=(96, 4)))
    z = wp.tile_reshape(z, shape=(4,)) + wp.tile_load(bs2, shape=4)
    wp.tile_store(ls_new, wp.tile_map(log_scale_step, z, wp.tile_load(ls, shape=4)))


@wp.kernel
def net_propose(direction: F2, ls_new: FA, cand: FA, out: FA, n: int):
    i = wp.tid()
    if i < 3 * n:
        out[i] = cand[i] + wp.exp(ls_new[i % 3]) * direction[i // 3, i % 3]


# ---------------------------------------------------------------- host side
def _pack(w, scale=None, rows=None, cols=None, dtype=np.float16):
    """(out, in) torch weight -> (in, out), optional per-input scale (a folded layer norm), zero padded."""
    m = np.asarray(w, np.float64).T
    if scale is not None:
        m = np.asarray(scale, np.float64)[:, None] * m
    out = np.zeros((rows or m.shape[0], cols or m.shape[1]))
    out[:m.shape[0], :m.shape[1]] = m
    return out.astype(dtype)


def _bias(b, norm_b=None, w=None, size=None):
    v = np.asarray(b, np.float64)
    if norm_b is not None:
        v = v + np.asarray(norm_b, np.float64) @ np.asarray(w, np.float64).T
    out = np.zeros(size or len(v))
    out[:len(v)] = v
    return out.astype(np.float32)


class Network:
    def __init__(self, weights, model, device):
        W = lambda k: weights[k + ".weight"]  # noqa: E731
        B = lambda k: weights[k + ".bias"]  # noqa: E731
        a = lambda x, dt=float: wp.array(np.ascontiguousarray(x), dtype=dt, device=device)  # noqa: E731
        n = self.n = len(model.rest)
        self.blocks = -(-n // BM)
        pad = self.padded = self.blocks * BM
        n2, no = "blocks.0.norm2", "output_norm"
        self.w1, self.b1 = a(_pack(W("input_encoder.0"), rows=16), H), a(_bias(B("input_encoder.0")))
        self.w2, self.b2 = a(_pack(W("input_encoder.2")), H), a(_bias(B("input_encoder.2")))
        self.g1, self.be1 = a(W("blocks.0.norm1").astype(np.float32)), a(B("blocks.0.norm1").astype(np.float32))
        self.p, self.bp = a(_pack(W("blocks.0.projection")), H), a(_bias(B("blocks.0.projection")))
        self.w3 = a(_pack(W("blocks.0.mlp.0"), scale=W(n2)), H)
        self.b3 = a(_bias(B("blocks.0.mlp.0"), B(n2), W("blocks.0.mlp.0")))
        self.w4, self.b4 = a(_pack(W("blocks.0.mlp.2")), H), a(_bias(B("blocks.0.mlp.2")))
        self.d1 = a(_pack(W("direction_head.0"), scale=W(no)), H)
        self.bd1 = a(_bias(B("direction_head.0"), B(no), W("direction_head.0")))
        self.d2, self.bd2 = a(_pack(W("direction_head.2"), cols=16), H), a(_bias(B("direction_head.2"), size=16))
        self.s1 = a(_pack(W("scale_head.0"), scale=W(no), dtype=np.float32))
        self.bs1 = a(_bias(B("scale_head.0"), B(no), W("scale_head.0")))
        self.s2 = a(_pack(W("scale_head.2"), cols=4, dtype=np.float32))
        self.bs2 = a(_bias(B("scale_head.2"), size=4))
        # neighbour table (slot, row) with -1 padding, and the largest degree of each block of rows
        indptr, nbr = mesh_graph(model.edges, n)
        deg = np.diff(indptr)
        table = np.full((max(int(deg.max()), 1), pad), -1, np.int32)
        rows = np.repeat(np.arange(n), deg)
        table[np.arange(len(rows)) - indptr[rows], rows] = nbr
        bdeg = np.zeros(pad, np.int32)
        bdeg[:n] = deg
        self.nbr = a(table.ravel(), wp.int32)
        self.bdeg = a(bdeg.reshape(-1, BM).max(1).astype(np.int32), wp.int32)
        inv = np.ones(pad, np.float32)
        inv[:n] = 1 / np.maximum(deg, 1)
        self.invdeg = a(inv)
        self.nparts = -(-3 * n // 1024)
        self.count = float(max((~model.pinned).sum() * 3, 1))
        self.stats = wp.zeros(2 * self.nparts, dtype=float, device=device)
        self.feat = wp.zeros((pad, 16), dtype=H, device=device)
        self.h0, self.r = (wp.zeros((pad, 96), dtype=float, device=device) for _ in range(2))
        mask = np.zeros(pad, np.float32)
        mask[:n] = 1
        self.rowmask = a(mask)
        self.v, self.x2, self.z = (wp.zeros((pad, 96), dtype=H, device=device) for _ in range(3))
        self.pool = wp.zeros(96, dtype=wp.int64, device=device)
        self.direction = wp.zeros((pad, 16), dtype=float, device=device)
        self.device = device

    def __call__(self, grad, pinned, lastg, lastu, ls, cand, raw, ls_new, prop):
        n, d, nb, pad = self.n, self.device, self.blocks, self.padded
        L = lambda k, dim, *args: wp.launch(k, dim=dim, inputs=list(args), device=d)  # noqa: E731
        T = lambda k, *args: wp.launch_tiled(k, dim=[nb], inputs=list(args), block_dim=BLOCK, device=d)  # noqa: E731
        L(net_raw, 3 * n, grad, pinned, raw, n)
        wp.launch_tiled(net_part, dim=[self.nparts], inputs=[raw, self.stats, self.nparts], block_dim=BLOCK, device=d)
        L(net_feat, n, raw, lastg, lastu, ls, pinned, self.stats, self.feat, n, self.nparts, self.count)
        T(net_encode, self.feat, self.w1, self.b1, self.w2, self.b2, self.g1, self.be1, self.h0, self.v)
        T(net_project, self.v, self.nbr, self.bdeg, self.invdeg, self.h0, self.p, self.bp, self.r, self.x2, pad)
        T(net_mlp, self.x2, self.w3, self.b3, self.w4, self.b4, self.r, self.z, 384 // CH)
        self.pool.zero_()
        T(net_direction, self.z, self.rowmask, self.d1, self.bd1, self.d2, self.bd2, self.pool, self.direction)
        wp.launch_tiled(net_scale, dim=[1], inputs=[self.pool, self.s1, self.bs1, self.s2, self.bs2, ls, ls_new,
                                                    2.0 ** -32 / n],
                        block_dim=BLOCK, device=d)
        L(net_propose, 3 * n, self.direction, ls_new, cand, prop, n)
