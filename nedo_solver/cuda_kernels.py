"""Warp (CUDA) versions of the WGSL kernels in shaders.py: same names, bindings and params, same math.

Every kernel takes (ga, gs) first: the indirect-dispatch slot of the WebGPU backend. A kernel returns at once
when ga[gs] (the slot's workgroup count) is 0, which is how a gated or empty dispatch is skipped on CUDA.
Buffers are float32 or int32 views of the same memory (u32 buffers hold values below 2^31; the 0xFFFFFFFF
padding of body groups reads as -1).
"""
import warp as wp

wp.set_module_options({"enable_backward": False})  # forward only: half the compile time
TINY = wp.constant(1.1754943508222875e-38)
IA = wp.array(dtype=wp.int32)
FA = wp.array(dtype=wp.float32)
KERNELS = {}  # name -> (kernel, block_dim or 0 for a plain launch)


def kernel(fn=None, block=0):
    def wrap(f):
        k = wp.kernel(f)
        KERNELS[f.__name__] = (k, block)
        return k
    return wrap(fn) if fn is not None else wrap


# ---------------------------------------------------------------- helpers (shaders.PRELUDE)
@wp.func
def ld(a: FA, i: int):
    return wp.vec3(a[3 * i], a[3 * i + 1], a[3 * i + 2])


@wp.func
def st(a: FA, i: int, v: wp.vec3):
    a[3 * i] = v[0]
    a[3 * i + 1] = v[1]
    a[3 * i + 2] = v[2]


@wp.func
def add(a: FA, i: int, v: wp.vec3):
    wp.atomic_add(a, 3 * i, v[0])
    wp.atomic_add(a, 3 * i + 1, v[1])
    wp.atomic_add(a, 3 * i + 2, v[2])


@wp.func
def sep_eps(s: float):
    return wp.max(1e-6, 4.0 * 1.1920929e-7 * s)


@wp.func
def amax3(v: wp.vec3):
    return wp.max(wp.abs(v[0]), wp.max(wp.abs(v[1]), wp.abs(v[2])))


@wp.func
def vmax3(v: wp.vec3):
    return wp.max(v[0], wp.max(v[1], v[2]))


@wp.func
def tri_closest(a: wp.vec3, b: wp.vec3, c: wp.vec3, p: wp.vec3):
    ab = b - a
    ac = c - a
    n = wp.cross(ab, ac)
    area = wp.dot(n, n)
    if area > 0.0:
        v = wp.dot(wp.cross(p - a, ac), n) / area
        w = wp.dot(wp.cross(ab, p - a), n) / area
        u = 1.0 - v - w
        if wp.min(u, wp.min(v, w)) >= 0.0:
            return a + v * ab + w * ac, wp.vec3(u, v, w)
    verts = wp.matrix_from_rows(a, b, c)
    closest = a
    bary = wp.vec3(1.0, 0.0, 0.0)
    best = wp.dot(p - a, p - a)
    for i in range(3):
        j = (i + 1) % 3
        vi = verts[i]
        e = verts[j] - vi
        l2 = wp.dot(e, e)
        if l2 > 0.0:
            t = wp.clamp(wp.dot(p - vi, e) / l2, 0.0, 1.0)
            q = vi + t * e
            d = wp.dot(p - q, p - q)
            if d < best:
                best = d
                closest = q
                bary = wp.vec3(0.0)
                bary[i] = 1.0 - t
                bary[j] = t
    return closest, bary


@wp.func
def ericson(a: wp.vec3, b: wp.vec3, c: wp.vec3, p: wp.vec3):
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = wp.dot(ab, ap)
    d2 = wp.dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return wp.vec2(1.0, 0.0)
    bp = p - b
    d3 = wp.dot(ab, bp)
    d4 = wp.dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return wp.vec2(0.0, 1.0)
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        return wp.vec2(1.0 - v, v)
    cp = p - c
    d5 = wp.dot(ab, cp)
    d6 = wp.dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return wp.vec2(0.0, 0.0)
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        return wp.vec2(1.0 - w, 0.0)
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return wp.vec2(0.0, 1.0 - w)
    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    return wp.vec2(1.0 - v - w, v)


@wp.func
def cpee(p1: wp.vec3, q1: wp.vec3, p2: wp.vec3, q2: wp.vec3, eps: float):
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = wp.dot(d1, d1)
    e = wp.dot(d2, d2)
    f = wp.dot(d2, r)
    s = float(0.0)
    t = float(0.0)
    g1 = a <= eps
    g2 = e <= eps
    if g1 and g2:
        pass
    elif g1:
        t = wp.clamp(f / e, 0.0, 1.0)
    elif g2:
        s = wp.clamp(-wp.dot(d1, r) / a, 0.0, 1.0)
    else:
        c = wp.dot(d1, r)
        b = wp.dot(d1, d2)
        denom = a * e - b * b
        si = float(0.0)
        if denom > 0.0:
            si = wp.clamp((b * f - c * e) / denom, 0.0, 1.0)
        ti = (b * si + f) / e
        if ti < 0.0:
            s = wp.clamp(-c / a, 0.0, 1.0)
        elif ti > 1.0:
            s = wp.clamp((b - c) / a, 0.0, 1.0)
            t = 1.0
        else:
            s = si
            t = ti
    return wp.vec2(s, t)


@wp.func
def segment_distance(p: wp.vec3, q: wp.vec3, c: wp.vec3, d: wp.vec3, eps: float):
    u = q - p
    v = d - c
    r = p - c
    a = wp.dot(u, u)
    e = wp.dot(v, v)
    f = wp.dot(v, r)
    cc = wp.dot(u, r)
    b = wp.dot(u, v)
    denom = a * e - b * b
    s = float(0.0)
    if denom > 0.0:
        s = wp.clamp((b * f - cc * e) / denom, 0.0, 1.0)
    t = (b * s + f) / e
    if t < 0.0:
        s = wp.clamp(-cc / a, 0.0, 1.0)
    elif t > 1.0:
        s = wp.clamp((b - cc) / a, 0.0, 1.0)
    t = wp.clamp(t, 0.0, 1.0)
    if e <= eps:
        s = wp.clamp(-cc / a, 0.0, 1.0)
    if a <= eps:
        s = 0.0
        t = wp.clamp(f / e, 0.0, 1.0)
    if e <= eps:
        t = 0.0
    return wp.length(t * v - s * u - r)


@wp.func
def point_segment_sq(p: wp.vec3, a: wp.vec3, b: wp.vec3):
    d = b - a
    den = wp.dot(d, d)
    t = float(0.0)
    if den > 0.0:
        t = wp.clamp(wp.dot(p - a, d) / den, 0.0, 1.0)
    x = p - (a + t * d)
    return wp.dot(x, x)


@wp.func
def triangle_distance(p: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3):
    u = b - a
    v = c - a
    n = wp.cross(u, v)
    area = wp.dot(n, n)
    r = p - a
    bv = wp.dot(wp.cross(r, v), n) / area
    bw = wp.dot(wp.cross(u, r), n) / area
    if area > 0.0 and bv >= 0.0 and bw >= 0.0 and 1.0 - bv - bw >= 0.0:
        x = p - (a + bv * u + bw * v)
        return wp.sqrt(wp.dot(x, x))
    return wp.sqrt(wp.min(point_segment_sq(p, a, b), wp.min(point_segment_sq(p, a, c), point_segment_sq(p, b, c))))


@wp.func
def contact_pot(d: float, r: float, k: float):
    pen = wp.max(r - d, 0.0)
    load = k * (pen / r) * pen
    return wp.vec2(load * pen / 3.0, load)


@wp.func
def friction_grad(rel: wp.vec3, n: wp.vec3, load: float, eps: float):
    tg = rel - wp.dot(rel, n) * n
    d = wp.length(tg)
    ratio = wp.min(d / eps, 1.0)
    der = load
    if d < eps:
        der = load * ratio * (2.0 - ratio)
    g = wp.vec3(0.0)
    if d > 0.0:
        g = der * (tg / d)
        g = g - wp.dot(g, n) * n
    return g


# ---- DAT separators
@wp.func
def certify(raw: wp.vec3, pos: wp.mat33, np_: int, neg: wp.mat33, nn: int):
    l = wp.length(raw)
    if l <= 1e-9:
        return False, wp.vec3(0.0), neg[0], float(0.0)
    n = raw / l
    o = neg[0]
    pmin = wp.dot(n, pos[0] - o)
    for i in range(1, np_):
        pmin = wp.min(pmin, wp.dot(n, pos[i] - o))
    sup = neg[0]
    nmax = float(0.0)
    for i in range(1, nn):
        pr = wp.dot(n, neg[i] - o)
        if pr > nmax:
            nmax = pr
            sup = neg[i]
    gap = pmin - nmax
    return gap > 0.0, n, sup, gap


@wp.func
def certify_u(axis: wp.vec3, pos: wp.mat33, np_: int, neg: wp.mat33, nn: int):
    v, n, s, g = certify(axis, pos, np_, neg, nn)
    if v:
        return v, n, s, g
    return certify(-axis, pos, np_, neg, nn)


@wp.func
def better(bn: wp.vec3, bs: wp.vec3, bg: float, axis: wp.vec3, pos: wp.mat33, np_: int, neg: wp.mat33, nn: int):
    v, n, s, g = certify_u(axis, pos, np_, neg, nn)
    if v and g > bg:
        return n, s, g
    return bn, bs, bg


@wp.func
def feature_cross(u: wp.vec3, v: wp.vec3):
    u2 = wp.dot(u, u)
    v2 = wp.dot(v, v)
    if u2 <= 1e-18 or v2 <= 1e-18:
        return wp.vec3(0.0)
    c = wp.cross(u, v)
    c2 = wp.dot(c, c)
    if c2 <= 1e-8 * u2 * v2:
        return wp.vec3(0.0)
    return c / wp.sqrt(c2)


@wp.func
def closest_on_segment(p: wp.vec3, a: wp.vec3, b: wp.vec3):
    d = b - a
    d2 = wp.dot(d, d)
    if d2 <= 1e-18:
        return a
    if wp.dot(p - a, p - a) <= wp.dot(p - b, p - b):
        return a + wp.clamp(wp.dot(p - a, d) / d2, 0.0, 1.0) * d
    return b - wp.clamp(wp.dot(p - b, -d) / d2, 0.0, 1.0) * d


@wp.func
def vt_separator(v: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3, eps: float):
    pos = wp.matrix_from_rows(v, v, v)
    neg = wp.matrix_from_rows(a, b, c)
    cl, _bary = tri_closest(a, b, c, v)
    ok, bn, bs, bg = certify_u(v - cl, pos, 1, neg, 3)
    if ok and bg >= 2.0 * eps:
        return True, bn, bs, bg
    if not ok:
        bn = wp.vec3(0.0)
        bs = a
        bg = 0.0
    fn_ = feature_cross(b - a, c - a)
    bn, bs, bg = better(bn, bs, bg, fn_, pos, 1, neg, 3)
    bn, bs, bg = better(bn, bs, bg, wp.cross(fn_, b - a), pos, 1, neg, 3)
    bn, bs, bg = better(bn, bs, bg, wp.cross(fn_, c - a), pos, 1, neg, 3)
    bn, bs, bg = better(bn, bs, bg, wp.cross(fn_, c - b), pos, 1, neg, 3)
    return bg > 0.0, bn, bs, bg


@wp.func
def ee_separator(a0: wp.vec3, a1: wp.vec3, b0: wp.vec3, b1: wp.vec3, eps: float):
    pos = wp.matrix_from_rows(a0, a1, a1)
    neg = wp.matrix_from_rows(b0, b1, b1)
    da = a1 - a0
    db = b1 - b0
    st_ = cpee(a0, a1, b0, b1, 1e-18)
    axis0 = a0 + st_[0] * da - b0 - st_[1] * db
    ok, bn, bs, bg = certify_u(axis0, pos, 2, neg, 2)
    if ok and bg >= 2.0 * eps:
        return True, bn, bs, bg
    if not ok:
        bg = 0.0
    da2 = wp.dot(da, da)
    db2 = wp.dot(db, db)
    ax6 = wp.vec3(0.0)
    if da2 > 1e-18:
        ax6 = axis0 - wp.dot(axis0, da) / da2 * da
    ax7 = wp.vec3(0.0)
    if db2 > 1e-18:
        ax7 = axis0 - wp.dot(axis0, db) / db2 * db
    bn, bs, bg = better(bn, bs, bg, feature_cross(db, da), pos, 2, neg, 2)
    bn, bs, bg = better(bn, bs, bg, a0 - closest_on_segment(a0, b0, b1), pos, 2, neg, 2)
    bn, bs, bg = better(bn, bs, bg, a1 - closest_on_segment(a1, b0, b1), pos, 2, neg, 2)
    bn, bs, bg = better(bn, bs, bg, closest_on_segment(b0, a0, a1) - b0, pos, 2, neg, 2)
    bn, bs, bg = better(bn, bs, bg, closest_on_segment(b1, a0, a1) - b1, pos, 2, neg, 2)
    bn, bs, bg = better(bn, bs, bg, ax6, pos, 2, neg, 2)
    bn, bs, bg = better(bn, bs, bg, ax7, pos, 2, neg, 2)
    return bg > 0.0, bn, bs, bg


@wp.func
def division_plane(n: wp.vec3, sup: wp.vec3, gap: float, pa: float, na: float, eps: float):
    ratio = float(0.5)
    if gap >= 2.0 * eps:
        total = pa + na
        if total > 0.0:
            ratio = na / total
        lo = wp.max(0.05, eps / gap)
        ratio = wp.clamp(ratio, lo, 1.0 - lo)
    return sup + (ratio * gap) * n


@wp.func
def truncation_t(v: wp.vec3, dv: wp.vec3, n: wp.vec3, d: wp.vec3, gamma: float, eps: float):
    s0 = wp.dot(n, v - d) - eps
    s1 = s0 + wp.dot(n, dv)
    if s0 < 0.0:
        return wp.where(s1 >= s0, 1.0, 0.0)
    if s1 >= 0.0:
        return 1.0
    return wp.clamp(s0 / (s0 - s1) * gamma, 0.0, 1.0)


@wp.func
def expand_lo(lo: wp.vec3, hi: wp.vec3, motion: float):
    scale = wp.max(1.0, wp.max(amax3(lo), amax3(hi)))
    extent = vmax3(hi - lo)
    return (motion + 24.0 * sep_eps(scale) + 0.01 * extent) * (1.0 / 0.94) + 1e-5 * scale


@wp.func
def clip(frac: FA, v: int, p: wp.vec3, d: wp.vec3, n: wp.vec3, plane: wp.vec3, gamma: float, eps: float):
    t = truncation_t(p, d, n, plane, gamma, eps)
    if t < 1.0:
        wp.atomic_min(frac, v, t)


@wp.func
def cell_key(c: wp.vec3i):
    return (c[0] & 63) + 64 * (c[1] & 63) + 4096 * (c[2] & 63)


@wp.func
def floor3(p: wp.vec3):
    return wp.vec3i(int(wp.floor(p[0])), int(wp.floor(p[1])), int(wp.floor(p[2])))


@wp.func
def filtered(fptr: IA, fidx: IA, row: int, other: int):
    lo = fptr[row]
    hi = fptr[row + 1]
    while lo < hi:
        mid = (lo + hi) // 2
        if fidx[mid] < other:
            lo = mid + 1
        else:
            hi = mid
    return lo < fptr[row + 1] and fidx[lo] == other


# ---------------------------------------------------------------- kernels
@kernel
def predict(ga: IA, gs: int, pos: FA, vel: FA, pvel: FA, inertial: FA, goal: FA,
            n: int, vel_scale: float, dt: float, gstep: float, mode: int):
    i = wp.tid()
    if ga[gs] == 0 or i >= n:
        return
    v = ld(vel, i)
    inert = ld(pos, i) + vel_scale * v
    st(inertial, i, inert)
    t = wp.vec3(inert)
    if mode == 2:
        t[1] = t[1] - gstep
    if mode == 1:
        t[1] = t[1] - wp.clamp((ld(pvel, i)[1] - v[1]) * dt, 0.0, gstep)
    st(goal, i, t)


@kernel
def set_pins(ga: IA, gs: int, x: FA, ids: IA, pins: FA, n: int):
    i = wp.tid()
    if ga[gs] == 0 or i >= n:
        return
    st(x, ids[i], ld(pins, i))


@kernel
def vertex_grad(ga: IA, gs: int, x: FA, inertial: FA, current: FA, vmat: FA, bpts: FA, bdisp: FA, bnrm: FA, grad: FA,
                n: int, nc: int, dt: float, gravity: float, radius: float, k: float, eps: float):
    i = wp.tid()
    if ga[gs] == 0 or i >= n:
        return
    xi = ld(x, i)
    m = vmat[2 * i]
    mu = vmat[2 * i + 1]
    g = m * (xi - ld(inertial, i)) / (dt * dt)
    g[1] = g[1] + gravity * m
    for c in range(nc):
        s = i * nc + c
        nrm = ld(bnrm, s)
        gap = wp.dot(xi - ld(bpts, s), nrm)
        pl = contact_pot(gap, radius, k)
        if pl[1] > 0.0:
            g = g - pl[1] * nrm
            g = g + friction_grad(xi - ld(current, i) - ld(bdisp, s), nrm, mu * pl[1], eps)
    st(grad, i, g)


@kernel
def elastic_grad(ga: IA, gs: int, x: FA, faces: IA, dm: FA, area: FA, fmat: FA, hinges: IA, bw: FA, grad: FA,
                 nf: int, nh: int):
    i = wp.tid()
    if ga[gs] == 0:
        return
    if i < nf:
        a = faces[3 * i]
        b = faces[3 * i + 1]
        c = faces[3 * i + 2]
        xa = ld(x, a)
        e1 = ld(x, b) - xa
        e2 = ld(x, c) - xa
        d00 = dm[4 * i]
        d01 = dm[4 * i + 1]
        d10 = dm[4 * i + 2]
        d11 = dm[4 * i + 3]
        f0 = e1 * d00 + e2 * d10
        f1 = e1 * d01 + e2 * d11
        cr = wp.cross(f0, f1)
        det = wp.dot(cr, cr)
        ratio = wp.sqrt(wp.max(det, 1e-20))
        mu = fmat[3 * i]
        der = (fmat[3 * i + 1] * (ratio - 1.0) - mu) / (2.0 * ratio)
        if det < 1e-20:
            der = fmat[3 * i + 2]
        ar = area[i]
        p0 = ar * (mu * f0 + 2.0 * der * wp.cross(f1, cr))
        p1 = ar * (mu * f1 + 2.0 * der * wp.cross(cr, f0))
        g1 = p0 * d00 + p1 * d01
        g2 = p0 * d10 + p1 * d11
        add(grad, a, -g1 - g2)
        add(grad, b, g1)
        add(grad, c, g2)
    if i < nh:
        h0 = hinges[4 * i]
        h1 = hinges[4 * i + 1]
        h2 = hinges[4 * i + 2]
        h3 = hinges[4 * i + 3]
        x0 = ld(x, h0)
        x1 = ld(x, h1)
        x2 = ld(x, h2)
        x3 = ld(x, h3)
        va = x2 - x0
        vb = x3 - x0
        vc = x3 - x1
        vd = x2 - x1
        first = wp.cross(va, vb)
        second = wp.cross(vc, vd)
        edge = x3 - x2
        al = wp.length(first)
        bl = wp.length(second)
        el = wp.length(edge)
        if al >= 1e-6 and bl >= 1e-6 and el >= 1e-6:
            n1 = first / al
            n2 = second / bl
            tg = edge / el
            cr = wp.cross(n1, n2)
            cosine = wp.dot(n1, n2)
            sine = wp.dot(tg, cr)
            angle = wp.atan2(sine, cosine)
            scale = bw[i] * angle / (cosine * cosine + sine * sine)
            dc = -sine * scale
            ds = cosine * scale
            q1 = dc * n2 + ds * wp.cross(n2, tg)
            q2 = dc * n1 + ds * wp.cross(tg, n1)
            q3 = ds * cr
            g1 = (q1 - n1 * wp.dot(n1, q1)) / al
            g2 = (q2 - n2 * wp.dot(n2, q2)) / bl
            ge = (q3 - tg * wp.dot(tg, q3)) / el
            gaa = wp.cross(vb, g1)
            gbb = wp.cross(g1, va)
            gcc = wp.cross(vd, g2)
            gdd = wp.cross(g2, vc)
            add(grad, h0, -gaa - gbb)
            add(grad, h1, -gcc - gdd)
            add(grad, h2, gaa + gdd - ge)
            add(grad, h3, gbb + gcc + ge)


@wp.func
def cloth_force(x: FA, current: FA, grad: FA, sep: wp.vec3, ids: wp.vec4i, w: wp.vec4,
                radius: float, k: float, mu: float, eps: float):
    dist = wp.length(sep)
    if not (dist < radius):
        return
    pl = contact_pot(dist, radius, k)
    load = pl[1]
    n = wp.vec3(0.0)
    if dist > 0.0:
        n = sep / dist
    else:
        load = 0.0
    rel = wp.vec3(0.0)
    for c in range(4):
        rel = rel + w[c] * (ld(x, ids[c]) - ld(current, ids[c]))
    force = -load * n + friction_grad(rel, n, mu * load, eps)
    for c in range(4):
        add(grad, ids[c], w[c] * force)


@wp.func
def vt_grad_one(x: FA, current: FA, faces: IA, pairs: IA, grad: FA, dstate: IA,
            n: int, slot: int, radius: float, k: float, mu: float, eps: float, i: int):
    v = pairs[2 * i]
    f = pairs[2 * i + 1]
    ids = wp.vec4i(v, faces[3 * f], faces[3 * f + 1], faces[3 * f + 2])
    xv = ld(x, v)
    cl, b = tri_closest(ld(x, ids[1]), ld(x, ids[2]), ld(x, ids[3]), xv)
    cloth_force(x, current, grad, xv - cl, ids, wp.vec4(1.0, -b[0], -b[1], -b[2]), radius, k, mu, eps)


@kernel
def vt_grad(ga: IA, gs: int, x: FA, current: FA, faces: IA, pairs: IA, grad: FA, dstate: IA,
            n: int, slot: int, radius: float, k: float, mu: float, eps: float, groups: int):
    if ga[gs] == 0:
        return
    for i in range(wp.tid(), wp.min(dstate[slot], n), groups):  # grid-stride over the pair count
        vt_grad_one(x, current, faces, pairs, grad, dstate, n, slot, radius, k, mu, eps, i)


@wp.func
def ee_grad_one(x: FA, current: FA, edges: IA, pairs: IA, grad: FA, dstate: IA,
            n: int, slot: int, radius: float, k: float, mu: float, eps: float, edge_eps: float, i: int):
    ea = pairs[2 * i]
    eb = pairs[2 * i + 1]
    ids = wp.vec4i(edges[2 * ea], edges[2 * ea + 1], edges[2 * eb], edges[2 * eb + 1])
    a = ld(x, ids[0])
    b = ld(x, ids[1])
    c = ld(x, ids[2])
    d = ld(x, ids[3])
    s = cpee(a, b, c, d, edge_eps)
    sep = (a + s[0] * (b - a)) - (c + s[1] * (d - c))
    cloth_force(x, current, grad, sep, ids, wp.vec4(1.0 - s[0], s[0], s[1] - 1.0, -s[1]), radius, k, mu, eps)


@kernel
def ee_grad(ga: IA, gs: int, x: FA, current: FA, edges: IA, pairs: IA, grad: FA, dstate: IA,
            n: int, slot: int, radius: float, k: float, mu: float, eps: float, edge_eps: float, groups: int):
    if ga[gs] == 0:
        return
    for i in range(wp.tid(), wp.min(dstate[slot], n), groups):  # grid-stride over the pair count
        ee_grad_one(x, current, edges, pairs, grad, dstate, n, slot, radius, k, mu, eps, edge_eps, i)


@kernel
def stitch_grad(ga: IA, gs: int, x: FA, sidx: IA, ratio: FA, slen: FA, aid: IA, atarget: FA, grad: FA,
                ns: int, na: int, k: float, ak: float):
    i = wp.tid()
    if ga[gs] == 0:
        return
    if i < ns:
        a = sidx[3 * i]
        b = sidx[3 * i + 1]
        c = sidx[3 * i + 2]
        r = ratio[i]
        g0 = (ld(x, a) - ld(x, b)) - r * (ld(x, c) - ld(x, b))
        gap = g0 - slen[i] * g0 / wp.max(wp.length(g0), 1.0e-12)  # rest length slen while a seam closes
        f = k * gap
        add(grad, a, f)
        add(grad, b, -(1.0 - r) * f)
        add(grad, c, -r * f)
    if i < na:
        add(grad, aid[i], ak * (ld(x, aid[i]) - ld(atarget, i)))


# ---- DAT
@kernel
def dat_init(ga: IA, gs: int, proposed: FA, origin: FA, disp: FA, vb: FA, frac: FA, flags: IA, n: int):
    i = wp.tid()
    if ga[gs] == 0:
        return
    if i == 0:
        flags[0] = 0
        flags[1] = 0
    if i >= n:
        return
    p = ld(origin, i)
    d = ld(proposed, i) - p
    st(disp, i, d)
    pad = expand_lo(p, p, wp.length(d))
    st(vb, 2 * i, p - wp.vec3(pad))
    st(vb, 2 * i + 1, p + wp.vec3(pad))
    frac[i] = 1.0


@kernel
def dat_bounds(ga: IA, gs: int, origin: FA, disp: FA, faces: IA, edges: IA, fb: FA, eb: FA, nf: int, ne: int):
    i = wp.tid()
    if ga[gs] == 0:
        return
    if i < nf:
        a = faces[3 * i]
        b = faces[3 * i + 1]
        c = faces[3 * i + 2]
        pa = ld(origin, a)
        pb = ld(origin, b)
        pc = ld(origin, c)
        lo = wp.min(pa, wp.min(pb, pc))
        hi = wp.max(pa, wp.max(pb, pc))
        da = ld(disp, a)
        db = ld(disp, b)
        dc = ld(disp, c)
        m = wp.sqrt(wp.max(wp.dot(da, da), wp.max(wp.dot(db, db), wp.dot(dc, dc))))
        pad = expand_lo(lo, hi, m)
        st(fb, 2 * i, lo - wp.vec3(pad))
        st(fb, 2 * i + 1, hi + wp.vec3(pad))
    if i < ne:
        a = edges[2 * i]
        b = edges[2 * i + 1]
        pa = ld(origin, a)
        pb = ld(origin, b)
        lo = wp.min(pa, pb)
        hi = wp.max(pa, pb)
        da = ld(disp, a)
        db = ld(disp, b)
        m = wp.sqrt(wp.max(wp.dot(da, da), wp.dot(db, db)))
        pad = expand_lo(lo, hi, m)
        st(eb, 2 * i, lo - wp.vec3(pad))
        st(eb, 2 * i + 1, hi + wp.vec3(pad))


@wp.func
def separated(lo0: wp.vec3, hi0: wp.vec3, lo1: wp.vec3, hi1: wp.vec3):
    return (hi0[0] < lo1[0] or hi0[1] < lo1[1] or hi0[2] < lo1[2]
            or hi1[0] < lo0[0] or hi1[1] < lo0[1] or hi1[2] < lo0[2])


@wp.func
def dat_vt_one(origin: FA, disp: FA, vb: FA, fb: FA, faces: IA, pairs: IA, frac: FA, dstate: IA,
           n: int, slot: int, gamma: float, i: int):
    v = pairs[2 * i]
    f = pairs[2 * i + 1]
    if separated(ld(vb, 2 * v), ld(vb, 2 * v + 1), ld(fb, 2 * f), ld(fb, 2 * f + 1)):
        return
    t0 = faces[3 * f]
    t1 = faces[3 * f + 1]
    t2 = faces[3 * f + 2]
    dv = ld(disp, v)
    d0 = ld(disp, t0)
    d1 = ld(disp, t1)
    d2 = ld(disp, t2)
    if wp.dot(dv, dv) == 0.0 and wp.dot(d0, d0) == 0.0 and wp.dot(d1, d1) == 0.0 and wp.dot(d2, d2) == 0.0:
        return
    pv = ld(origin, v)
    p0 = ld(origin, t0)
    p1 = ld(origin, t1)
    p2 = ld(origin, t2)
    eps = sep_eps(wp.max(1.0, wp.max(wp.max(amax3(pv), amax3(p0)), wp.max(amax3(p1), amax3(p2)))))
    ok, sn, ss, sg = vt_separator(pv, p0, p1, p2, eps)
    if not ok:
        return
    va = wp.max(-wp.dot(sn, dv), 0.0)
    ta = wp.max(wp.max(wp.dot(sn, d0), wp.dot(sn, d1)), wp.max(wp.dot(sn, d2), 0.0))
    plane = division_plane(sn, ss, sg, va, ta, eps)
    clip(frac, v, pv, dv, sn, plane, gamma, eps)
    clip(frac, t0, p0, d0, -sn, plane, gamma, eps)
    clip(frac, t1, p1, d1, -sn, plane, gamma, eps)
    clip(frac, t2, p2, d2, -sn, plane, gamma, eps)


@kernel
def dat_vt(ga: IA, gs: int, origin: FA, disp: FA, vb: FA, fb: FA, faces: IA, pairs: IA, frac: FA, dstate: IA,
           n: int, slot: int, gamma: float, groups: int):
    if ga[gs] == 0:
        return
    for i in range(wp.tid(), wp.min(dstate[slot], n), groups):  # grid-stride over the pair count
        dat_vt_one(origin, disp, vb, fb, faces, pairs, frac, dstate, n, slot, gamma, i)


@wp.func
def dat_ee_one(origin: FA, disp: FA, eb: FA, edges: IA, pairs: IA, frac: FA, dstate: IA,
           n: int, slot: int, gamma: float, i: int):
    ea = pairs[2 * i]
    ebi = pairs[2 * i + 1]
    if separated(ld(eb, 2 * ea), ld(eb, 2 * ea + 1), ld(eb, 2 * ebi), ld(eb, 2 * ebi + 1)):
        return
    a0 = edges[2 * ea]
    a1 = edges[2 * ea + 1]
    b0 = edges[2 * ebi]
    b1 = edges[2 * ebi + 1]
    da0 = ld(disp, a0)
    da1 = ld(disp, a1)
    db0 = ld(disp, b0)
    db1 = ld(disp, b1)
    if wp.dot(da0, da0) == 0.0 and wp.dot(da1, da1) == 0.0 and wp.dot(db0, db0) == 0.0 and wp.dot(db1, db1) == 0.0:
        return
    pa0 = ld(origin, a0)
    pa1 = ld(origin, a1)
    pb0 = ld(origin, b0)
    pb1 = ld(origin, b1)
    eps = sep_eps(wp.max(1.0, wp.max(wp.max(amax3(pa0), amax3(pa1)), wp.max(amax3(pb0), amax3(pb1)))))
    ok, sn, ss, sg = ee_separator(pa0, pa1, pb0, pb1, eps)
    if not ok:
        return
    aa = wp.max(wp.max(-wp.dot(sn, da0), -wp.dot(sn, da1)), 0.0)
    ba = wp.max(wp.max(wp.dot(sn, db0), wp.dot(sn, db1)), 0.0)
    plane = division_plane(sn, ss, sg, aa, ba, eps)
    clip(frac, a0, pa0, da0, sn, plane, gamma, eps)
    clip(frac, a1, pa1, da1, sn, plane, gamma, eps)
    clip(frac, b0, pb0, db0, -sn, plane, gamma, eps)
    clip(frac, b1, pb1, db1, -sn, plane, gamma, eps)


@kernel
def dat_ee(ga: IA, gs: int, origin: FA, disp: FA, eb: FA, edges: IA, pairs: IA, frac: FA, dstate: IA,
           n: int, slot: int, gamma: float, groups: int):
    if ga[gs] == 0:
        return
    for i in range(wp.tid(), wp.min(dstate[slot], n), groups):  # grid-stride over the pair count
        dat_ee_one(origin, disp, eb, edges, pairs, frac, dstate, n, slot, gamma, i)


@kernel
def dat_apply(ga: IA, gs: int, reference: FA, origin: FA, disp: FA, frac: FA, out: FA, flags: IA,
              n: int, radius: float, refresh_radius: float):
    i = wp.tid()
    if ga[gs] == 0 or i >= n:
        return
    point = ld(origin, i)
    d = ld(disp, i) * frac[i]
    off = point - ld(reference, i)
    a = wp.dot(d, d)
    b = 2.0 * wp.dot(off, d)
    c = wp.dot(off, off) - radius * radius
    budget = float(1.0)
    if wp.length(off + d) > radius and a > 0.0:
        disc = wp.sqrt(wp.max(b * b - 4.0 * a * c, 0.0))
        root = float(0.0)
        if b >= 0.0:
            root = -2.0 * c / wp.max(b + disc, 1e-30)
        else:
            root = (-b + disc) / wp.max(2.0 * a, 1e-30)
        budget = wp.clamp(root, 0.0, 1.0)
    p = point + d * budget
    st(out, i, p)
    if budget < 1.0 or wp.length(p - ld(reference, i)) >= refresh_radius:
        wp.atomic_max(flags, 0, 1)


@kernel
def history(ga: IA, gs: int, prop: FA, cand: FA, lastu: FA, n: int):
    i = wp.tid()
    if ga[gs] == 0 or i >= 3 * n:
        return
    lastu[i] = prop[i] - cand[i]
    cand[i] = prop[i]


@kernel
def finish(ga: IA, gs: int, cand: FA, pos: FA, vel: FA, pvel: FA, n: int, dt: float):
    i = wp.tid()
    if ga[gs] == 0 or i >= 3 * n:
        return
    pvel[i] = vel[i]
    vel[i] = (cand[i] - pos[i]) / dt
    pos[i] = cand[i]


# ---- broad phase
@kernel
def grid_extent(ga: IA, gs: int, x: FA, prims: IA, ext: FA, n: int, k: int, slot: int):
    i = wp.tid()
    if ga[gs] == 0 or i >= n:
        return
    lo = ld(x, prims[i * k])
    hi = lo
    for j in range(1, k):
        p = ld(x, prims[i * k + j])
        lo = wp.min(lo, p)
        hi = wp.max(hi, p)
    wp.atomic_max(ext, slot, vmax3(hi - lo))


@kernel
def grid_keys(ga: IA, gs: int, x: FA, prims: IA, ext: FA, keys: IA, cell: FA,
              n: int, k: int, radius: float, pair_margin: int, slot: int):
    i = wp.tid()
    if ga[gs] == 0:
        return
    e = ext[slot]
    bound = wp.where(pair_margin != 0, e, e * 0.5)
    cs = (radius + bound) * 1.001 + 1e-6
    if i == 0:
        cell[0] = cs
    if i >= n:
        return
    lo = ld(x, prims[i * k])
    hi = lo
    for j in range(1, k):
        p = ld(x, prims[i * k + j])
        lo = wp.min(lo, p)
        hi = wp.max(hi, p)
    keys[i] = cell_key(floor3((lo + hi) * 0.5 / cs))


LANES = {}  # kernel name -> threads per item (cooperative kernels); WarpGpu.run multiplies the launch size


@wp.func
def cell_run(offsets: IA, c: wp.vec3i, row: int, part: int):
    """Sorted-primitive range of 3 x-adjacent cells (x-1..x+1) in neighbour row `row` (0..8) of cell c.
    Keys are x + 64y + 4096z, so the 3 cells are one range, or two (`part` 0 / 1) where x wraps at 64."""
    y = (c[1] + row % 3 - 1) & 63
    z = (c[2] + row // 3 - 1) & 63
    base = 64 * y + 4096 * z
    x0 = (c[0] - 1) & 63
    lo = int(0)
    hi = int(0)
    if part == 0:
        lo = offsets[base + x0]
        hi = offsets[base + wp.min(x0 + 3, 64)]
    elif x0 + 3 > 64:
        lo = offsets[base]
        hi = offsets[base + x0 + 3 - 64]
    return wp.vec2i(lo, hi)


@kernel
def pack_prims(ga: IA, gs: int, x: FA, prims: IA, order: IA, pv: IA, pc: FA, n: int, k: int):
    """Vertex ids and coordinates of the grid-sorted primitives, structure of arrays (row r = order[r])."""
    r = wp.tid()
    if ga[gs] == 0 or r >= n:
        return
    f = order[r]
    for s in range(k):
        v = prims[k * f + s]
        pv[s * n + r] = v
        for a in range(3):
            pc[(3 * s + a) * n + r] = x[3 * v + a]


@wp.func
def packed(pc: FA, slot: int, r: int, n: int):
    return wp.vec3(pc[3 * slot * n + r], pc[(3 * slot + 1) * n + r], pc[(3 * slot + 2) * n + r])


@wp.func_native("""
    const unsigned m = __ballot_sync(0xffffffffu, hit);
    const int lane = threadIdx.x & 31;
    int base = 0;
    if (lane == 0 && m) base = atomicAdd(&count.data[slot], __popc(m));
    base = __shfl_sync(0xffffffffu, base, 0);
    return hit ? base + __popc(m & ((1u << lane) - 1u)) : -1;
""")
def warp_append(count: IA, slot: int, hit: bool) -> int:
    """Output slot of this lane's hit (-1 if none): one atomic per warp. All 32 lanes must call it together."""
    ...


@wp.func_native("""
    int v = x;
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, v, o); if ((threadIdx.x & 31) >= o) v += y; }
    return v;
""")
def warp_scan(x: int) -> int:
    """Inclusive prefix sum over the 32 lanes (all lanes together)."""
    ...


@wp.func_native("""return __shfl_sync(0xffffffffu, x, src);""")
def warp_get(x: int, src: int) -> int:
    """Lane `src`'s x (all lanes together)."""
    ...


@wp.func
def run_of(k: int, excl: int):
    """Run holding flat candidate k: the last run r < 18 whose start (lane r's excl) is <= k. Warp-uniform."""
    r = int(0)
    for sh in range(5):
        probe = r + (16 >> sh)
        e = warp_get(excl, wp.min(probe, 17))
        if probe < 18 and e <= k:
            r = probe
    return r


@wp.func
def vt_test(pv: IA, pc: FA, order: IA, fptr: IA, fidx: IA, p: wp.vec3, i: int, j: int, ok: bool, nprim: int,
            r2: float, radius: float):
    """Candidate face row j of vertex i: (contact, face id)."""
    hit = False
    f = int(0)
    if ok:
        pa = packed(pc, 0, j, nprim)
        pb = packed(pc, 1, j, nprim)
        pcc = packed(pc, 2, j, nprim)
        g = wp.max(wp.max(wp.min(pa, wp.min(pb, pcc)) - p, p - wp.max(pa, wp.max(pb, pcc))), wp.vec3(0.0))
        if wp.dot(g, g) < r2 and pv[j] != i and pv[nprim + j] != i and pv[2 * nprim + j] != i:
            if triangle_distance(p, pa, pb, pcc) < radius:
                f = order[j]
                hit = not filtered(fptr, fidx, i, f)
    return hit, f


@wp.func
def ee_test(pv: IA, pc: FA, order: IA, fptr: IA, fidx: IA, p: wp.vec3, q: wp.vec3, lo0: wp.vec3, hi0: wp.vec3,
            a: int, b: int, row: int, j: int, ok: bool, n: int, r2: float, radius: float, edge_eps: float):
    """Candidate edge row j of edge row `row`: (contact, (min, max) edge ids)."""
    hit = False
    e = wp.vec2i(0, 0)
    if ok:
        u = packed(pc, 0, j, n)
        v = packed(pc, 1, j, n)
        g = wp.max(wp.max(lo0 - wp.max(u, v), wp.min(u, v) - hi0), wp.vec3(0.0))
        cc = pv[j]
        d = pv[n + j]
        if wp.dot(g, g) < r2 and a != cc and a != d and b != cc and b != d:
            if segment_distance(p, q, u, v, edge_eps) < radius:
                e = wp.vec2i(wp.min(order[row], order[j]), wp.max(order[row], order[j]))
                hit = not filtered(fptr, fidx, e[0], e[1])
    return hit, e


# Contact queries: 32 lanes (one warp) per source. Lane r < 18 owns neighbour run r (3 x-adjacent cells); the runs
# are flattened into one candidate range (lanes stay busy on short runs) and read from the packed sorted arrays
# (coalesced). `groups` sources at a time (grid-stride). Loops are warp-uniform: the shuffles need all lanes.
@kernel
def query_vt(ga: IA, gs: int, x: FA, pv: IA, pc: FA, order: IA, offsets: IA, cell: FA, fptr: IA, fidx: IA, out: IA,
             count: IA, n: int, nprim: int, radius: float, cap: int, groups: int):
    t = wp.tid()
    if ga[gs] == 0:
        return
    r2 = (radius + 1e-6) * (radius + 1e-6)
    lane = t % 32
    for i in range(t // 32, n, groups):
        p = ld(x, i)
        rng = cell_run(offsets, floor3(p / cell[0]), wp.min(lane, 17) // 2, lane % 2)
        ln = wp.where(lane < 18, wp.max(rng[1] - rng[0], 0), 0)
        incl = warp_scan(ln)
        excl = incl - ln
        total = warp_get(incl, 31)
        for k0 in range(0, total, 32):
            k = k0 + lane
            r = run_of(k, excl)
            hit, f = vt_test(pv, pc, order, fptr, fidx, p, i, warp_get(rng[0], r) + k - warp_get(excl, r), k < total,
                             nprim, r2, radius)
            s = warp_append(count, 2, hit)
            if s >= 0 and s < cap:
                out[2 * s] = i
                out[2 * s + 1] = f


@kernel
def query_ee(ga: IA, gs: int, pv: IA, pc: FA, order: IA, offsets: IA, cell: FA, fptr: IA, fidx: IA, out: IA,
             count: IA, n: int, radius: float, cap: int, edge_eps: float, groups: int):
    t = wp.tid()
    if ga[gs] == 0:
        return
    r2 = (radius + 1e-6) * (radius + 1e-6)
    lane = t % 32
    for row in range(t // 32, n, groups):  # sources in sorted order: candidates only after `row` (each pair once)
        a = pv[row]
        b = pv[n + row]
        p = packed(pc, 0, row, n)
        q = packed(pc, 1, row, n)
        lo0 = wp.min(p, q)
        hi0 = wp.max(p, q)
        rng = cell_run(offsets, floor3((lo0 + hi0) * 0.5 / cell[0]), wp.min(lane, 17) // 2, lane % 2)
        start = wp.max(rng[0], row + 1)
        ln = wp.where(lane < 18, wp.max(rng[1] - start, 0), 0)
        incl = warp_scan(ln)
        excl = incl - ln
        total = warp_get(incl, 31)
        for k0 in range(0, total, 32):
            k = k0 + lane
            r = run_of(k, excl)
            hit, e = ee_test(pv, pc, order, fptr, fidx, p, q, lo0, hi0, a, b, row,
                             warp_get(start, r) + k - warp_get(excl, r), k < total, n, r2, radius, edge_eps)
            s = warp_append(count, 3, hit)
            if s >= 0 and s < cap:
                out[2 * s] = e[0]
                out[2 * s + 1] = e[1]


LANES.update(query_vt=32, query_ee=32, vt_grad=1, ee_grad=1, dat_vt=1, dat_ee=1)


# ---- counting sort of grid keys and dispatch gating
@kernel
def zero_u(ga: IA, gs: int, buf: IA, n: int):
    i = wp.tid()
    if ga[gs] == 0 or i >= n:
        return
    buf[i] = 0


@kernel
def copy_f(ga: IA, gs: int, src: FA, dst: FA, n: int):
    i = wp.tid()
    if ga[gs] == 0 or i >= n:
        return
    dst[i] = src[i]


@kernel
def hist(ga: IA, gs: int, keys: IA, cnt: IA, n: int):
    i = wp.tid()
    if ga[gs] == 0 or i >= n:
        return
    wp.atomic_add(cnt, keys[i], 1)


@kernel(block=256)
def scan_block(ga: IA, gs: int, cnt: IA, off: IA, bsum: IA, pad: int):
    b, _lane = wp.tid()
    if ga[gs] == 0:
        return
    t = wp.tile_load(cnt, shape=1024, offset=b * 1024)
    wp.tile_store(off, wp.tile_scan_exclusive(t), offset=b * 1024)
    wp.tile_store(bsum, wp.tile_sum(t), offset=b)


@kernel(block=256)
def scan_top(ga: IA, gs: int, bsum: IA, off: IA, ncell: int):
    _b, _lane = wp.tid()
    if ga[gs] == 0:
        return
    t = wp.tile_load(bsum, shape=256)
    s = wp.tile_scan_exclusive(t)
    total = wp.tile_sum(t)
    wp.tile_store(bsum, s)
    wp.tile_store(off, total, offset=ncell)


@kernel
def scan_add(ga: IA, gs: int, off: IA, bsum: IA, ncell: int):
    i = wp.tid()
    if ga[gs] == 0 or i >= ncell:
        return
    off[i] = off[i] + bsum[i // 1024]


@kernel
def scatter(ga: IA, gs: int, keys: IA, off: IA, cnt: IA, order: IA, n: int):
    i = wp.tid()
    if ga[gs] == 0 or i >= n:
        return
    k = keys[i]
    c = wp.atomic_sub(cnt, k, 1)
    order[off[k] + c - 1] = i


@kernel
def gate(ga: IA, gs: int, flags: IA, live: IA, dstate: IA, table: IA, args: IA, status: IA,
         nslots: int, mode: int, cap_vt: int, cap_ee: int):
    s = wp.tid()  # one thread per slot; thread 0 also updates live and status
    if ga[gs] == 0 or s >= nslots:
        return
    # live is read here and written by thread 0 below: l(new live) == l(old live) in every mode, so the order is free
    f = flags[0] != 0
    old = live[0] != 0
    l = True
    if mode == 0:
        l = f
    if mode == 1:
        l = old and f
    if mode == 2:
        l = old
    kind = table[4 * s]
    wg = wp.max(table[4 * s + 2], 1)
    t = table[4 * s + 1]
    if kind == 1:
        t = wp.min(dstate[2], cap_vt)
    if kind == 2:
        t = wp.min(dstate[3], cap_ee)
    g = (t + wg - 1) // wg
    x = wp.min(g, 65535)
    y = int(1)
    if x > 0:
        y = (g + x - 1) // x
    if table[4 * s + 3] != 0 and not l:
        x = 0
    args[3 * s] = x
    args[3 * s + 1] = y
    args[3 * s + 2] = 1
    if s == 0:
        live[0] = wp.where(l, 1, 0)
        if mode == 2 and l:
            status[0] = wp.max(status[0], dstate[2])
            status[1] = wp.max(status[1], dstate[3])
        if mode != 2 and l:
            status[3] = status[3] + 1


# ---- collider closest point
@kernel
def body_bounds(ga: IA, gs: int, bx: FA, bfaces: IA, groups: IA, gb: FA, ng: int):
    i = wp.tid()
    if ga[gs] == 0 or i >= ng:
        return
    lo = wp.vec3(3.0e38)
    hi = wp.vec3(-3.0e38)
    for j in range(32):
        f = groups[i * 32 + j]
        if f < 0:
            continue
        for c in range(3):
            p = ld(bx, bfaces[3 * f + c])
            lo = wp.min(lo, p)
            hi = wp.max(hi, p)
    st(gb, 3 * i, lo)
    st(gb, 3 * i + 1, hi)
    st(gb, 3 * i + 2, ld(bx, bfaces[3 * groups[i * 32]]))


@kernel
def body_query(ga: IA, gs: int, x: FA, bnext: FA, bcur: FA, bfaces: IA, groups: IA, gb: FA, crange: IA,
               pts: FA, disp: FA, nrm: FA, n: int, nc: int):
    i = wp.tid()
    if ga[gs] == 0 or i >= n * nc:
        return
    v = i // nc
    comp = i % nc
    g0 = crange[comp]
    g1 = crange[comp + 1]
    p = ld(x, v)
    best = float(3.0e38)
    for g in range(g0, g1):
        da = p - ld(gb, 3 * g + 2)
        best = wp.min(best, wp.dot(da, da))
    bf = int(0)
    buv = wp.vec2(1.0, 0.0)
    bestd = float(3.0e38)
    for g in range(g0, g1):
        gap = wp.max(wp.max(ld(gb, 3 * g) - p, p - ld(gb, 3 * g + 1)), wp.vec3(0.0))
        if wp.dot(gap, gap) > wp.min(best, bestd):
            continue
        for j in range(32):
            f = groups[g * 32 + j]
            if f < 0:
                continue
            pa = ld(bnext, bfaces[3 * f])
            pb = ld(bnext, bfaces[3 * f + 1])
            pc = ld(bnext, bfaces[3 * f + 2])
            e0 = pb - pa
            e1 = pc - pa
            e2 = pc - pb
            if wp.length(wp.cross(e0, e1)) / (wp.dot(e0, e0) + wp.dot(e1, e1) + wp.dot(e2, e2)) < 1e-6:
                continue
            uv = ericson(pa, pb, pc, p)
            q = uv[0] * pa + uv[1] * pb + (1.0 - uv[0] - uv[1]) * pc
            d = wp.dot(q - p, q - p)
            if d < bestd:
                bestd = d
                bf = f
                buv = uv
    votes = int(0)
    for axis in range(3):
        o1 = (axis + 1) % 3
        o2 = (axis + 2) % 3
        tmin = float(3.0e38)
        dsign = float(0.0)
        for g in range(g0, g1):
            lo = ld(gb, 3 * g)
            hi = ld(gb, 3 * g + 1)
            if p[o1] < lo[o1] or p[o1] > hi[o1] or p[o2] < lo[o2] or p[o2] > hi[o2] or hi[axis] < p[axis]:
                continue
            if lo[axis] - p[axis] > tmin:
                continue
            for j in range(32):
                f = groups[g * 32 + j]
                if f < 0:
                    continue
                a = ld(bnext, bfaces[3 * f]) - p
                b = ld(bnext, bfaces[3 * f + 1]) - p
                c = ld(bnext, bfaces[3 * f + 2]) - p
                U = c[o1] * b[o2] - c[o2] * b[o1]
                V = a[o1] * c[o2] - a[o2] * c[o1]
                W = b[o1] * a[o2] - b[o2] * a[o1]
                if (U < 0.0 or V < 0.0 or W < 0.0) and (U > 0.0 or V > 0.0 or W > 0.0):
                    continue
                det = U + V + W
                if det == 0.0:
                    continue
                t = (U * a[axis] + V * b[axis] + W * c[axis]) / det
                if t >= 0.0 and t < tmin:
                    tmin = t
                    dsign = det
        if dsign < 0.0:
            votes += 1
    sgn = wp.where(votes >= 2, -1.0, 1.0)
    ia = bfaces[3 * bf]
    ib = bfaces[3 * bf + 1]
    ic = bfaces[3 * bf + 2]
    pa = ld(bnext, ia)
    pb = ld(bnext, ib)
    pc = ld(bnext, ic)
    u = buv[0]
    vv = buv[1]
    w = 1.0 - buv[0] - buv[1]
    q = u * pa + vv * pb + w * pc
    rel = p - q
    ln = wp.length(rel)
    nn = wp.normalize(wp.cross(pb - pa, pc - pa))
    if ln > 1e-7:
        nn = sgn * (rel / ln)
    st(pts, i, q)
    st(disp, i, (pa - ld(bcur, ia)) * u + (pb - ld(bcur, ib)) * vv + (pc - ld(bcur, ic)) * w)
    st(nrm, i, nn)


# ---- collider closest point through Warp's BVH (as nedo BodyContactQuery in graph mode; CUDA backend only)
F2 = wp.array2d(dtype=wp.float32)


@wp.kernel
def body_reset(lo: F2, hi: F2):
    c = wp.tid()
    for a in range(3):
        lo[c, a] = 1.0e30
        hi[c, a] = -1.0e30


@wp.kernel
def body_extent(bx: FA, verts: IA, comp: IA, lo: F2, hi: F2):
    i = wp.tid()
    p = ld(bx, verts[i])
    c = comp[i]
    for a in range(3):
        wp.atomic_min(lo, c, a, p[a])
        wp.atomic_max(hi, c, a, p[a])


@wp.func
def body_far(pts: FA, disp: FA, nrm: FA, i: int, p: wp.vec3):
    up = wp.vec3(0.0, 1.0, 0.0)
    st(pts, i, p - 1.0e8 * up)  # no contact: the gap is ~1e8
    st(disp, i, wp.vec3(0.0))
    st(nrm, i, up)


@wp.kernel
def body_mesh_query(x: FA, bnext: FA, bcur: FA, meshes: wp.array(dtype=wp.uint64), cfaces: IA, foff: IA, lo: F2,
                    hi: F2, cull: float, prev: IA, pts: FA, disp: FA, nrm: FA, nc: int):
    i = wp.tid()
    v = i // nc
    c = i % nc
    p = ld(x, v)
    if (p[0] < lo[c, 0] - cull or p[0] > hi[c, 0] + cull or p[1] < lo[c, 1] - cull or p[1] > hi[c, 1] + cull
            or p[2] < lo[c, 2] - cull or p[2] > hi[c, 2] + cull):
        body_far(pts, disp, nrm, i, p)
        return
    base = foff[c]
    r = float(1.0e8)
    pf = prev[i]
    if pf >= 0:  # last step's face bounds the search radius
        uv = ericson(ld(bnext, cfaces[3 * (base + pf)]), ld(bnext, cfaces[3 * (base + pf) + 1]),
                     ld(bnext, cfaces[3 * (base + pf) + 2]), p)
        q = (uv[0] * ld(bnext, cfaces[3 * (base + pf)]) + uv[1] * ld(bnext, cfaces[3 * (base + pf) + 1])
             + (1.0 - uv[0] - uv[1]) * ld(bnext, cfaces[3 * (base + pf) + 2]))
        r = wp.min(r, wp.length(p - q) * 1.001 + 1.0e-4)
    res = wp.mesh_query_point_sign_parity(meshes[c], p, r)
    if not res.result:
        prev[i] = -1
        body_far(pts, disp, nrm, i, p)
        return
    f = res.face
    prev[i] = f
    ia = cfaces[3 * (base + f)]
    ib = cfaces[3 * (base + f) + 1]
    ic = cfaces[3 * (base + f) + 2]
    pa = ld(bnext, ia)
    pb = ld(bnext, ib)
    pc = ld(bnext, ic)
    u = res.u
    vv = res.v
    w = 1.0 - u - vv
    q = u * pa + vv * pb + w * pc
    rel = p - q
    ln = wp.length(rel)
    nn = wp.normalize(wp.cross(pb - pa, pc - pa))
    if ln > 1.0e-7:
        nn = res.sign * (rel / ln)
    st(pts, i, q)
    st(disp, i, (pa - ld(bcur, ia)) * u + (pb - ld(bcur, ib)) * vv + (pc - ld(bcur, ic)) * w)
    st(nrm, i, nn)


# ---- cloth contact energy for the metrics (CUDA backend; same terms as cpu._cloth_contact)
@wp.func
def contact_energy(x: FA, current: FA, sep: wp.vec3, ids: wp.vec4i, w: wp.vec4, radius: float, k: float, mu: float,
                   eps: float):
    dist = wp.length(sep)
    if not (dist < radius):
        return wp.vec2(0.0)
    pl = contact_pot(dist, radius, k)
    if not (dist > 0.0):
        return wp.vec2(pl[0], 0.0)
    nn = sep / dist
    rel = wp.vec3(0.0)
    for c in range(4):
        rel = rel + w[c] * (ld(x, ids[c]) - ld(current, ids[c]))
    tg = rel - wp.dot(rel, nn) * nn
    d = wp.length(tg)
    load = mu * pl[1]
    ratio = wp.min(d / eps, 1.0)
    work = load * (d - eps / 3.0)
    if d < eps:
        work = load * d * ratio * (1.0 - ratio / 3.0)
    return wp.vec2(pl[0], work)


@wp.kernel
def pair_energy(x: FA, current: FA, faces: IA, edges: IA, vt: IA, ee: IA, nvt: int, nee: int, radius: float,
                k: float, mu: float, eps: float, edge_eps: float, out: wp.array(dtype=wp.float64), groups: int):
    acc = wp.vec2(0.0)
    for i in range(wp.tid(), nvt + nee, groups):
        if i < nvt:
            v = vt[2 * i]
            f = vt[2 * i + 1]
            ids = wp.vec4i(v, faces[3 * f], faces[3 * f + 1], faces[3 * f + 2])
            xv = ld(x, v)
            cl, b = tri_closest(ld(x, ids[1]), ld(x, ids[2]), ld(x, ids[3]), xv)
            acc += contact_energy(x, current, xv - cl, ids, wp.vec4(1.0, -b[0], -b[1], -b[2]), radius, k, mu, eps)
        else:
            ea = ee[2 * (i - nvt)]
            eb = ee[2 * (i - nvt) + 1]
            ids = wp.vec4i(edges[2 * ea], edges[2 * ea + 1], edges[2 * eb], edges[2 * eb + 1])
            a = ld(x, ids[0])
            bb = ld(x, ids[1])
            c = ld(x, ids[2])
            d = ld(x, ids[3])
            s = cpee(a, bb, c, d, edge_eps)
            sep = (a + s[0] * (bb - a)) - (c + s[1] * (d - c))
            acc += contact_energy(x, current, sep, ids, wp.vec4(1.0 - s[0], s[0], s[1] - 1.0, -s[1]), radius, k, mu,
                                  eps)
    wp.atomic_add(out, 0, wp.float64(acc[0]))
    wp.atomic_add(out, 1, wp.float64(acc[1]))
