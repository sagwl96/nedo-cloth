"""Learned optimizer on the tensor cores, after nedo's fused fp16 Triton pipeline (nedo/nn/fused.py): four kernels
(statistics; features + encode; neighbour mean + block + heads with mma.sync; scale head + proposal), fp16
activations and weights with fp32 sums, norm2 / output_norm folded into the next layer, fixed-point mean pool."""
import numpy as np
import warp as wp

from .cpu import mesh_graph

wp.set_module_options({"enable_backward": False})  # forward only: half the compile time
H = wp.float16
FA = wp.array(dtype=float)
F2 = wp.array2d(dtype=float)
H2 = wp.array2d(dtype=H)


# ---------------------------------------------------------------- statistics (CUDA C through Warp)
# 256 threads per block, 1024 gradient values per block (nedo fused_reduce): raw = gradient with pinned vertices
# zeroed, the block's peak |raw| and sum of (raw / peak)^2. Block 0 also clears the pool.
_BLOCKMAX = r"""
#define BLOCK_REDUCE(v, OP, sh) { \
    _Pragma("unroll") for (int o = 16; o > 0; o >>= 1) v = OP(v, __shfl_xor_sync(0xffffffffu, v, o)); \
    if ((lt & 31) == 0) sh[lt >> 5] = v; __syncthreads(); \
    v = sh[0]; _Pragma("unroll") for (int w = 1; w < 8; ++w) v = OP(v, sh[w]); __syncthreads(); }
#define FMAX(a, b) fmaxf(a, b)
#define FADD(a, b) ((a) + (b))
"""
_STATS = _BLOCKMAX + r"""
    const int blk = tid >> 8, lt = tid & 255;
    __shared__ float sh[8];
    float x[4], peak = 0.f, sq = 0.f;
    _Pragma("unroll") for (int k = 0; k < 4; ++k) {
        const int i = blk * 1024 + k * 256 + lt;
        x[k] = (i < 3 * n && pinned.data[i / 3] == 0) ? grad.data[i] : 0.f;
        if (i < 3 * n) raw.data[i] = x[k];
        peak = fmaxf(peak, fabsf(x[k])); }
    BLOCK_REDUCE(peak, FMAX, sh)
    const float div = peak > 0.f ? peak : 1.f;
    _Pragma("unroll") for (int k = 0; k < 4; ++k) sq += (x[k] / div) * (x[k] / div);
    BLOCK_REDUCE(sq, FADD, sh)
    if (lt == 0) { stats.data[blk] = peak; stats.data[nparts + blk] = sq; }
    if (blk == 0 && lt < 96) pool.data[lt] = 0;
"""
IA = wp.array(dtype=wp.int32)


@wp.func_native(_STATS)
def stats_block(grad: FA, pinned: IA, raw: FA, stats: FA, pool: wp.array(dtype=wp.int64), n: int, nparts: int,
                tid: int):
    ...


@wp.kernel
def net_stats(grad: FA, pinned: IA, raw: FA, stats: FA, pool: wp.array(dtype=wp.int64), n: int, nparts: int):
    stats_block(grad, pinned, raw, stats, pool, n, nparts, wp.tid())


# ---------------------------------------------------------------- tensor-core kernels (CUDA C through Warp)
# One warp = 16 rows. mma.sync m16n8k16 (fp16 in, fp32 sums); an mma result tile pair is the next layer's A operand,
# so activations stay in registers. Weights are packed on the host in B-fragment order (see _frag).
# Thread (g = lane / 4, t = lane % 4) holds rows g, g + 8 and columns 8 nt + 2t, +1 of every 8-column tile nt.
_COMMON = r"""
    const int lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int R0 = (tid >> 5) * 16 + g, R1 = R0 + 8;
#define F2H(f, h) asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f))
#define H2F(h, f) asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h))
#define MMA(c, a, b) asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" \
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) \
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"((unsigned)(b)), "r"((unsigned)((b) >> 32)))
    auto pk = [](float lo, float hi) { unsigned short a, b; F2H(lo, a); F2H(hi, b); return (unsigned)a | ((unsigned)b << 16); };
    auto lo = [](unsigned u) { float f; unsigned short h = (unsigned short)(u & 0xffffu); H2F(h, f); return f; };
    auto hi = [](unsigned u) { float f; unsigned short h = (unsigned short)(u >> 16); H2F(h, f); return f; };
// fp16 rows of 96 in fragment order: lane t of a row's quad owns 12 words (column pairs 8 nt + 2t, nt = 0..11),
// 48 contiguous bytes = 3 x 16-byte loads / stores
#define STORE_ROWS(P, X0, X1, X2, X3) { unsigned w0[12], w1[12]; \
    _Pragma("unroll") for (int nt = 0; nt < 12; ++nt) { w0[nt] = pk(X0, X1); w1[nt] = pk(X2, X3); } \
    _Pragma("unroll") for (int i = 0; i < 3; ++i) { \
        (P)[R0 * 12 + t * 3 + i] = make_uint4(w0[4 * i], w0[4 * i + 1], w0[4 * i + 2], w0[4 * i + 3]); \
        (P)[R1 * 12 + t * 3 + i] = make_uint4(w1[4 * i], w1[4 * i + 1], w1[4 * i + 2], w1[4 * i + 3]); } }
#define LOAD_ROW(P, ROW, DST) { _Pragma("unroll") for (int i = 0; i < 3; ++i) { const uint4 q = (P)[(ROW) * 12 + t * 3 + i]; \
    DST[4 * i] = q.x; DST[4 * i + 1] = q.y; DST[4 * i + 2] = q.z; DST[4 * i + 3] = q.w; } }
    auto quad = [](float v) { v += __shfl_xor_sync(0xffffffffu, v, 1); return v + __shfl_xor_sync(0xffffffffu, v, 2); };
"""
# out[NT][4] = bias; out += A[KT] x W  (W packed (KT, NT, 32) of uint64)
_LINEAR = r"""
#define LINEAR(out, A, W, KT, NT, NT0, NTW, BIAS, B0) \
    _Pragma("unroll") for (int nt = 0; nt < NT; ++nt) { \
        out[nt][0] = out[nt][2] = BIAS[B0 + nt * 8 + 2 * t]; out[nt][1] = out[nt][3] = BIAS[B0 + nt * 8 + 2 * t + 1]; } \
    _Pragma("unroll") for (int kt = 0; kt < KT; ++kt) \
        _Pragma("unroll") for (int nt = 0; nt < NT; ++nt) MMA(out[nt], A[kt], W[((kt) * (NTW) + NT0 + nt) * 32 + lane]);
#define TO_A(A, C, KT) _Pragma("unroll") for (int kt = 0; kt < KT; ++kt) { \
    A[kt][0] = pk(C[2 * kt][0], C[2 * kt][1]); A[kt][1] = pk(C[2 * kt][2], C[2 * kt][3]); \
    A[kt][2] = pk(C[2 * kt + 1][0], C[2 * kt + 1][1]); A[kt][3] = pk(C[2 * kt + 1][2], C[2 * kt + 1][3]); }
#define NORM(C, m0, m1, r0, r1) { float s0 = 0.f, s1 = 0.f; \
    _Pragma("unroll") for (int nt = 0; nt < 12; ++nt) { s0 += C[nt][0] + C[nt][1]; s1 += C[nt][2] + C[nt][3]; } \
    m0 = quad(s0) * (1.f / 96.f); m1 = quad(s1) * (1.f / 96.f); s0 = 0.f; s1 = 0.f; \
    _Pragma("unroll") for (int nt = 0; nt < 12; ++nt) { \
        C[nt][0] -= m0; C[nt][1] -= m0; C[nt][2] -= m1; C[nt][3] -= m1; \
        s0 += C[nt][0] * C[nt][0] + C[nt][1] * C[nt][1]; s1 += C[nt][2] * C[nt][2] + C[nt][3] * C[nt][3]; } \
    r0 = 1.f / sqrtf(quad(s0) * (1.f / 96.f) + 1e-5f); r1 = 1.f / sqrtf(quad(s1) * (1.f / 96.f) + 1e-5f); \
    _Pragma("unroll") for (int nt = 0; nt < 12; ++nt) { C[nt][0] *= r0; C[nt][1] *= r0; C[nt][2] *= r1; C[nt][3] *= r1; } }
"""
_ENCODE = _COMMON + _LINEAR + r"""
    // feature inputs first (their loads overlap the statistics below): lane (g, t) owns rows R0, R1 and columns
    // 2t, 2t+1, 2t+8, 2t+9 of the 16-wide feature tile; columns 0-5 are divided by rms, 6-8 by the step size
    const float TINY = 1.1754943508222875e-38f;
    float x[8], div[8];
    _Pragma("unroll") for (int e = 0; e < 8; ++e) {
        const int row = (e & 2) ? R1 : R0, col = 2 * t + (e & 1) + ((e & 4) ? 8 : 0), c3 = col % 3;
        x[e] = 0.f; div[e] = 0.f;  // div 0: divide by rms
        if (row < n && col < 9) {
            const float keep = (col < 3 || pinned.data[row] == 0) ? 1.f : 0.f;
            const float* src = col < 3 ? raw.data : col < 6 ? lastg.data : lastu.data;
            x[e] = keep * src[3 * row + c3];
            if (col >= 6) div[e] = fmaxf(__expf(ls.data[c3]), TINY); } }
    // rms of the free gradient from the per-block statistics (nedo: part sums rescaled to the global peak)
    float peak = 0.f, ms = 0.f;
    for (int j = lane; j < nparts; j += 32) peak = fmaxf(peak, stats.data[j]);
    _Pragma("unroll") for (int o = 16; o > 0; o >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, o));
    for (int j = lane; j < nparts; j += 32) {
        const float q = stats.data[j] / (peak > 0.f ? peak : 1.f); ms += stats.data[nparts + j] * q * q; }
    _Pragma("unroll") for (int o = 16; o > 0; o >>= 1) ms += __shfl_xor_sync(0xffffffffu, ms, o);
    const float rms = fmaxf(peak * sqrtf(fmaxf(ms / count, TINY)), TINY);
    _Pragma("unroll") for (int e = 0; e < 8; ++e) x[e] = 10.f * tanhf(0.1f * x[e] / (div[e] > 0.f ? div[e] : rms));
    unsigned fa[1][4] = {{pk(x[0], x[1]), pk(x[2], x[3]), pk(x[4], x[5]), pk(x[6], x[7])}};
    float c[12][4], m0, m1, r0, r1;
    unsigned a[6][4];
    LINEAR(c, fa, ((const unsigned long long*)w1.data), 1, 12, 0, 12, b1.data, 0)
    _Pragma("unroll") for (int nt = 0; nt < 12; ++nt) _Pragma("unroll") for (int j = 0; j < 4; ++j)
        c[nt][j] = c[nt][j] / (1.f + __expf(-c[nt][j]));
    TO_A(a, c, 6)
    LINEAR(c, a, ((const unsigned long long*)w2.data), 6, 12, 0, 12, b2.data, 0)
    STORE_ROWS((uint4*)h0.data, c[nt][0], c[nt][1], c[nt][2], c[nt][3])
    NORM(c, m0, m1, r0, r1)
    _Pragma("unroll") for (int nt = 0; nt < 12; ++nt) {
        const int col = nt * 8 + 2 * t;
        const float ga = g1.data[col], gb = g1.data[col + 1], ba = be1.data[col], bb = be1.data[col + 1];
        c[nt][0] = c[nt][0] * ga + ba; c[nt][1] = c[nt][1] * gb + bb; c[nt][2] = c[nt][2] * ga + ba; c[nt][3] = c[nt][3] * gb + bb; }
    STORE_ROWS((uint4*)v.data, c[nt][0], c[nt][1], c[nt][2], c[nt][3])
"""
_UPDATE = _COMMON + _LINEAR + r"""
    const uint4* VI = (const uint4*)v.data;
    float m[6][8];
    _Pragma("unroll") for (int kt = 0; kt < 6; ++kt) _Pragma("unroll") for (int j = 0; j < 8; ++j) m[kt][j] = 0.f;
    const int deg = wdeg.data[tid >> 5];
    for (int s = 0; s < deg; ++s) {  // neighbour mean (fp32 sums of fp16 rows); padded slots are -1
        const int n0 = nbr.data[s * padded + R0], n1 = nbr.data[s * padded + R1];
        unsigned x[12];
        if (n0 >= 0) { LOAD_ROW(VI, n0, x) _Pragma("unroll") for (int kt = 0; kt < 6; ++kt) {
            m[kt][0] += lo(x[2 * kt]); m[kt][1] += hi(x[2 * kt]); m[kt][4] += lo(x[2 * kt + 1]); m[kt][5] += hi(x[2 * kt + 1]); } }
        if (n1 >= 0) { LOAD_ROW(VI, n1, x) _Pragma("unroll") for (int kt = 0; kt < 6; ++kt) {
            m[kt][2] += lo(x[2 * kt]); m[kt][3] += hi(x[2 * kt]); m[kt][6] += lo(x[2 * kt + 1]); m[kt][7] += hi(x[2 * kt + 1]); } }
    }
    const float i0 = invdeg.data[R0], i1 = invdeg.data[R1];
    unsigned a[6][4];
    _Pragma("unroll") for (int kt = 0; kt < 6; ++kt) {
        a[kt][0] = pk(m[kt][0] * i0, m[kt][1] * i0); a[kt][1] = pk(m[kt][2] * i1, m[kt][3] * i1);
        a[kt][2] = pk(m[kt][4] * i0, m[kt][5] * i0); a[kt][3] = pk(m[kt][6] * i1, m[kt][7] * i1); }
    float c[12][4], m0, m1, r0, r1;
    LINEAR(c, a, ((const unsigned long long*)p.data), 6, 12, 0, 12, bp.data, 0)
    {  // r = h0 + projection
        unsigned u[12], w[12];
        LOAD_ROW(((const uint4*)h0.data), R0, u) LOAD_ROW(((const uint4*)h0.data), R1, w)
        _Pragma("unroll") for (int nt = 0; nt < 12; ++nt) {
            c[nt][0] += lo(u[nt]); c[nt][1] += hi(u[nt]); c[nt][2] += lo(w[nt]); c[nt][3] += hi(w[nt]); } }
    float r[12][4];
    _Pragma("unroll") for (int nt = 0; nt < 12; ++nt) _Pragma("unroll") for (int j = 0; j < 4; ++j) r[nt][j] = c[nt][j];
    NORM(c, m0, m1, r0, r1)  // norm2 (scale and shift folded into mlp.0)
    TO_A(a, c, 6)
    const unsigned long long* W3 = (const unsigned long long*)w3.data;
    const unsigned long long* W4 = (const unsigned long long*)w4.data;
    for (int ch = 0; ch < 6; ++ch) {  // hidden units 64 at a time: gelu(x W3 + b3) W4, summed onto r
        float h[8][4];
        unsigned ha[4][4];
        LINEAR(h, a, W3, 6, 8, ch * 8, 48, b3.data, ch * 64)
        _Pragma("unroll") for (int nt = 0; nt < 8; ++nt) _Pragma("unroll") for (int j = 0; j < 4; ++j)
            h[nt][j] = 0.5f * h[nt][j] * (1.f + erff(h[nt][j] * 0.7071067811865476f));
        TO_A(ha, h, 4)
        _Pragma("unroll") for (int kt = 0; kt < 4; ++kt)
            _Pragma("unroll") for (int nt = 0; nt < 12; ++nt) MMA(r[nt], ha[kt], W4[((ch * 4 + kt) * 12 + nt) * 32 + lane]);
    }
    _Pragma("unroll") for (int nt = 0; nt < 12; ++nt) {
        const float ba = b4.data[nt * 8 + 2 * t], bb = b4.data[nt * 8 + 2 * t + 1];
        r[nt][0] += ba; r[nt][1] += bb; r[nt][2] += ba; r[nt][3] += bb; }
    NORM(r, m0, m1, r0, r1)  // output_norm (folded into the heads)
    const bool k0 = R0 < n, k1 = R1 < n;
    unsigned long long* PO = (unsigned long long*)pool.data;
    _Pragma("unroll") for (int nt = 0; nt < 12; ++nt) _Pragma("unroll") for (int j = 0; j < 2; ++j) {
        float s = (k0 ? r[nt][j] : 0.f) + (k1 ? r[nt][2 + j] : 0.f);
        s += __shfl_xor_sync(0xffffffffu, s, 4); s += __shfl_xor_sync(0xffffffffu, s, 8);
        s += __shfl_xor_sync(0xffffffffu, s, 16);
        if (g == 0) atomicAdd(PO + nt * 8 + 2 * t + j, (unsigned long long)(long long)(s * 4294967296.f)); }
    TO_A(a, r, 6)
    LINEAR(c, a, ((const unsigned long long*)d1.data), 6, 12, 0, 12, bd1.data, 0)
    _Pragma("unroll") for (int nt = 0; nt < 12; ++nt) _Pragma("unroll") for (int j = 0; j < 4; ++j)
        c[nt][j] = c[nt][j] / (1.f + __expf(-c[nt][j]));
    TO_A(a, c, 6)
    float d[2][4];
    LINEAR(d, a, ((const unsigned long long*)d2.data), 6, 2, 0, 2, bd2.data, 0)
    float* D = (float*)direction.data;
    _Pragma("unroll") for (int nt = 0; nt < 2; ++nt) {
        D[R0 * 16 + nt * 8 + 2 * t] = tanhf(d[nt][0]); D[R0 * 16 + nt * 8 + 2 * t + 1] = tanhf(d[nt][1]);
        D[R1 * 16 + nt * 8 + 2 * t] = tanhf(d[nt][2]); D[R1 * 16 + nt * 8 + 2 * t + 1] = tanhf(d[nt][3]); }
"""
U32 = wp.array(dtype=wp.uint32)


@wp.func_native(_ENCODE)
def encode_rows(raw: FA, lastg: FA, lastu: FA, ls: FA, pinned: IA, stats: FA, w1: U32, b1: FA, w2: U32, b2: FA, g1: FA,
                be1: FA, h0: H2, v: H2, n: int, nparts: int, count: float, tid: int):
    ...


@wp.func_native(_UPDATE)
def update_rows(v: H2, nbr: IA, wdeg: IA, invdeg: FA, h0: H2, p: U32, bp: FA, w3: U32, b3: FA, w4: U32, b4: FA,
                d1: U32, bd1: FA, d2: U32, bd2: FA, pool: wp.array(dtype=wp.int64), direction: F2, n: int,
                padded: int, tid: int):
    ...


@wp.kernel
def net_encode(raw: FA, lastg: FA, lastu: FA, ls: FA, pinned: IA, stats: FA, w1: U32, b1: FA, w2: U32, b2: FA,
               g1: FA, be1: FA, h0: H2, v: H2, n: int, nparts: int, count: float):
    """Features, input_encoder (9 -> 96 -> 96) and norm1: h0 (residual) and v (fp16)."""
    encode_rows(raw, lastg, lastu, ls, pinned, stats, w1, b1, w2, b2, g1, be1, h0, v, n, nparts, count, wp.tid())


@wp.kernel
def net_update(v: H2, nbr: IA, wdeg: IA, invdeg: FA, h0: H2, p: U32, bp: FA, w3: U32, b3: FA, w4: U32, b4: FA,
               d1: U32, bd1: FA, d2: U32, bd2: FA, pool: wp.array(dtype=wp.int64), direction: F2, n: int, padded: int):
    """Neighbour mean, projection + norm2 + MLP + output_norm, the fixed-point mean pool and the direction head."""
    update_rows(v, nbr, wdeg, invdeg, h0, p, bp, w3, b3, w4, b4, d1, bd1, d2, bd2, pool, direction, n, padded,
                wp.tid())


# ---------------------------------------------------------------- scale head and proposal (nedo fused_finish)
# Every block computes the tiny scale head (pooled mean -> 96 -> 96 -> 3) itself, then proposes its 256 values.
_FINISH = r"""
    const int blk = tid >> 8, lt = tid & 255;
    __shared__ float pooled[96], y[96], lsn[3];
    if (lt < 96) pooled[lt] = (float)pool.data[lt] * scale;
    __syncthreads();
    if (lt < 96) {
        float a = bs1.data[lt];
        for (int k = 0; k < 96; ++k) a += pooled[k] * s1.data[k * 96 + lt];
        y[lt] = a / (1.f + __expf(-a)); }
    __syncthreads();
    if (lt < 3) {
        float z = bs2.data[lt];
        for (int k = 0; k < 96; ++k) z += y[k] * s2.data[k * 4 + lt];
        lsn[lt] = fmaxf(ls.data[lt] + (2.f * tanhf(0.5f * z) - 1.f), -20.f);
        if (blk == 0) ls_new.data[lt] = lsn[lt]; }
    __syncthreads();
    const int i = tid;
    if (i < 3 * n) out.data[i] = cand.data[i] + __expf(lsn[i % 3]) * direction.data[(i / 3) * 16 + i % 3];
"""


@wp.func_native(_FINISH)
def finish_block(pool: wp.array(dtype=wp.int64), s1: F2, bs1: FA, s2: F2, bs2: FA, ls: FA, ls_new: FA, direction: F2,
                 cand: FA, out: FA, n: int, scale: float, tid: int):
    ...


@wp.kernel
def net_finish(pool: wp.array(dtype=wp.int64), s1: F2, bs1: FA, s2: F2, bs2: FA, ls: FA, ls_new: FA, direction: F2,
               cand: FA, out: FA, n: int, scale: float):
    finish_block(pool, s1, bs1, s2, bs2, ls, ls_new, direction, cand, out, n, scale, wp.tid())


# ---------------------------------------------------------------- host side
def _pack(w, scale=None, rows=None, cols=None, dtype=np.float16):
    """(out, in) torch weight -> (in, out), optional per-input scale (a folded layer norm), zero padded."""
    m = np.asarray(w, np.float64).T
    if scale is not None:
        m = np.asarray(scale, np.float64)[:, None] * m
    out = np.zeros((rows or m.shape[0], cols or m.shape[1]))
    out[:m.shape[0], :m.shape[1]] = m
    return out.astype(dtype)


def _frag(w):
    """(K, N) fp16 weight -> mma B fragments: uint32 (K/16, N/8, lane, 2), lane (g, t) = (B[2t, g], B[2t+1, g]),
    (B[2t+8, g], B[2t+9, g]) of each 16 x 8 tile, so one 64-bit load per lane per mma."""
    h = np.asarray(w, np.float16).view(np.uint16).astype(np.uint32)
    lane = np.arange(32)
    g, t = lane >> 2, lane & 3
    r = (16 * np.arange(h.shape[0] // 16))[:, None, None] + 2 * t
    col = (8 * np.arange(h.shape[1] // 8))[None, :, None] + g
    return np.stack((h[r, col] | h[r + 1, col] << 16, h[r + 8, col] | h[r + 9, col] << 16), -1).ravel()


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
        f = lambda w: a(_frag(w), wp.uint32)  # noqa: E731
        n = self.n = len(model.rest)
        pad = self.padded = -(-n // 64) * 64  # 4 warps of 16 rows per block
        self.warps = pad // 16
        n2, no = "blocks.0.norm2", "output_norm"
        self.w1, self.b1 = f(_pack(W("input_encoder.0"), rows=16)), a(_bias(B("input_encoder.0")))
        self.w2, self.b2 = f(_pack(W("input_encoder.2"))), a(_bias(B("input_encoder.2")))
        self.g1, self.be1 = a(W("blocks.0.norm1").astype(np.float32)), a(B("blocks.0.norm1").astype(np.float32))
        self.p, self.bp = f(_pack(W("blocks.0.projection"))), a(_bias(B("blocks.0.projection")))
        self.w3 = f(_pack(W("blocks.0.mlp.0"), scale=W(n2)))
        self.b3 = a(_bias(B("blocks.0.mlp.0"), B(n2), W("blocks.0.mlp.0")))
        self.w4, self.b4 = f(_pack(W("blocks.0.mlp.2"))), a(_bias(B("blocks.0.mlp.2")))
        self.d1 = f(_pack(W("direction_head.0"), scale=W(no)))
        self.bd1 = a(_bias(B("direction_head.0"), B(no), W("direction_head.0")))
        self.d2, self.bd2 = f(_pack(W("direction_head.2"), cols=16)), a(_bias(B("direction_head.2"), size=16))
        self.s1 = a(_pack(W("scale_head.0"), scale=W(no), dtype=np.float32))
        self.bs1 = a(_bias(B("scale_head.0"), B(no), W("scale_head.0")))
        self.s2 = a(_pack(W("scale_head.2"), cols=4, dtype=np.float32))
        self.bs2 = a(_bias(B("scale_head.2"), size=4))
        # neighbour table (slot, row) with -1 padding, and the largest degree of each warp's 16 rows
        indptr, nbr = mesh_graph(model.network_edges, n)
        deg = np.diff(indptr)
        table = np.full((max(int(deg.max()), 1), pad), -1, np.int32)
        rows = np.repeat(np.arange(n), deg)
        table[np.arange(len(rows)) - indptr[rows], rows] = nbr
        wdeg = np.zeros(pad, np.int32)
        wdeg[:n] = deg
        self.nbr = a(table.ravel(), wp.int32)
        self.wdeg = a(wdeg.reshape(-1, 16).max(1).astype(np.int32), wp.int32)
        inv = np.ones(pad, np.float32)
        inv[:n] = 1 / np.maximum(deg, 1)
        self.invdeg = a(inv)
        self.nparts = -(-3 * n // 1024)
        self.count = float(max((~model.pinned).sum() * 3, 1))
        self.stats = wp.zeros(2 * self.nparts, dtype=float, device=device)
        self.h0, self.v = (wp.zeros((pad, 96), dtype=H, device=device) for _ in range(2))
        self.pool = wp.zeros(96, dtype=wp.int64, device=device)
        self.direction = wp.zeros((pad, 16), dtype=float, device=device)
        self.device = device

    def __call__(self, grad, pinned, lastg, lastu, ls, cand, raw, ls_new, prop):
        n, d, pad, np_ = self.n, self.device, self.padded, self.nparts
        B = lambda k, blocks, *args: wp.launch(k, dim=256 * blocks, inputs=list(args), block_dim=256, device=d)  # noqa
        M = lambda k, *args: wp.launch(k, dim=32 * self.warps, inputs=list(args), block_dim=128, device=d)  # noqa
        B(net_stats, np_, grad, pinned, raw, self.stats, self.pool, n, np_)
        M(net_encode, raw, lastg, lastu, ls, pinned, self.stats, self.w1, self.b1, self.w2, self.b2, self.g1, self.be1,
          self.h0, self.v, n, np_, self.count)
        M(net_update, self.v, self.nbr, self.wdeg, self.invdeg, self.h0, self.p, self.bp, self.w3, self.b3, self.w4,
          self.b4, self.d1, self.bd1, self.d2, self.bd2, self.pool, self.direction, n, pad)
        B(net_finish, -(-3 * n // 256), self.pool, self.s1, self.bs1, self.s2, self.bs2, ls, ls_new, self.direction,
          cand, prop, n, 2.0 ** -32 / n)
