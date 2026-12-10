"""WGSL compute shaders (WebGPU) for the NeDO solver: energy gradient, learned optimizer, DAT,
contact broad/narrow phase and collider closest-point queries.

WGSL has no float atomics, so gradients use a compare-exchange float add and DAT step fractions
use atomicMin on the bit pattern of non-negative floats (order preserving).
"""

PRELUDE = r"""
const TINY: f32 = 1.1754943508222875e-38;

fn sep_eps(s: f32) -> f32 { return max(1e-6, 4.0 * 1.1920929e-7 * s); }
fn amax3(v: vec3f) -> f32 { return max(abs(v.x), max(abs(v.y), abs(v.z))); }
fn vmax3(v: vec3f) -> f32 { return max(v.x, max(v.y, v.z)); }
fn silu(x: f32) -> f32 { return x / (1.0 + exp(-x)); }
fn erf_(x: f32) -> f32 {
    let a = abs(x);
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-a * a);
    return select(-y, y, x >= 0.0);
}
fn tanh_(x: f32) -> f32 { return tanh(clamp(x, -15.0, 15.0)); }

struct TCP { c: vec3f, b: vec3f }
fn tri_closest(a: vec3f, b: vec3f, c: vec3f, p: vec3f) -> TCP {
    let ab = b - a; let ac = c - a;
    let n = cross(ab, ac);
    let area = dot(n, n);
    if (area > 0.0) {
        let v = dot(cross(p - a, ac), n) / area;
        let w = dot(cross(ab, p - a), n) / area;
        let u = 1.0 - v - w;
        if (min(u, min(v, w)) >= 0.0) { return TCP(a + v * ab + w * ac, vec3f(u, v, w)); }
    }
    var verts = array<vec3f, 3>(a, b, c);
    var closest = a;
    var bary = vec3f(1.0, 0.0, 0.0);
    var best = dot(p - a, p - a);
    for (var i = 0u; i < 3u; i++) {
        let j = (i + 1u) % 3u;
        let e = verts[j] - verts[i];
        let l2 = dot(e, e);
        if (l2 > 0.0) {
            let t = clamp(dot(p - verts[i], e) / l2, 0.0, 1.0);
            let q = verts[i] + t * e;
            let d = dot(p - q, p - q);
            if (d < best) {
                best = d; closest = q;
                bary = vec3f(0.0);
                bary[i] = 1.0 - t; bary[j] = t;
            }
        }
    }
    return TCP(closest, bary);
}

// Ericson closest point (Warp closest_point_to_triangle): weights (u, v) of a and b.
fn ericson(a: vec3f, b: vec3f, c: vec3f, p: vec3f) -> vec2f {
    let ab = b - a; let ac = c - a; let ap = p - a;
    let d1 = dot(ab, ap); let d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) { return vec2f(1.0, 0.0); }
    let bp = p - b;
    let d3 = dot(ab, bp); let d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) { return vec2f(0.0, 1.0); }
    let vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) { let v = d1 / (d1 - d3); return vec2f(1.0 - v, v); }
    let cp = p - c;
    let d5 = dot(ab, cp); let d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) { return vec2f(0.0, 0.0); }
    let vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) { let w = d2 / (d2 - d6); return vec2f(1.0 - w, 0.0); }
    let va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return vec2f(0.0, 1.0 - w);
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom; let w = vc * denom;
    return vec2f(1.0 - v - w, v);
}

// Warp native closest_point_edge_edge: (s, t).
fn cpee(p1: vec3f, q1: vec3f, p2: vec3f, q2: vec3f, eps: f32) -> vec2f {
    let d1 = q1 - p1; let d2 = q2 - p2; let r = p1 - p2;
    let a = dot(d1, d1); let e = dot(d2, d2); let f = dot(d2, r);
    var s = 0.0; var t = 0.0;
    let g1 = a <= eps; let g2 = e <= eps;
    if (g1 && g2) {
    } else if (g1) {
        t = clamp(f / e, 0.0, 1.0);
    } else if (g2) {
        s = clamp(-dot(d1, r) / a, 0.0, 1.0);
    } else {
        let c = dot(d1, r); let b = dot(d1, d2);
        let denom = fma(a, e, -b * b);
        var si = 0.0;
        if (denom > 0.0) { si = clamp(fma(b, f, -c * e) / denom, 0.0, 1.0); }
        let ti = (b * si + f) / e;
        if (ti < 0.0) { s = clamp(-c / a, 0.0, 1.0); }
        else if (ti > 1.0) { s = clamp((b - c) / a, 0.0, 1.0); t = 1.0; }
        else { s = si; t = ti; }
    }
    return vec2f(s, t);
}

// Broad-phase distances (nedo Triton segment_distance / triangle_distance).
fn segment_distance(p: vec3f, q: vec3f, c: vec3f, d: vec3f, eps: f32) -> f32 {
    let u = q - p; let v = d - c; let r = p - c;
    let a = dot(u, u); let e = dot(v, v); let f = dot(v, r); let cc = dot(u, r); let b = dot(u, v);
    let denom = fma(a, e, -b * b);
    var s = 0.0;
    if (denom > 0.0) { s = clamp(fma(b, f, -cc * e) / denom, 0.0, 1.0); }
    var t = (b * s + f) / e;
    if (t < 0.0) { s = clamp(-cc / a, 0.0, 1.0); } else if (t > 1.0) { s = clamp((b - cc) / a, 0.0, 1.0); }
    t = clamp(t, 0.0, 1.0);
    if (e <= eps) { s = clamp(-cc / a, 0.0, 1.0); }
    if (a <= eps) { s = 0.0; t = clamp(f / e, 0.0, 1.0); }
    if (e <= eps) { t = 0.0; }
    let x = t * v - s * u - r;
    return length(x);
}
fn point_segment_sq(p: vec3f, a: vec3f, b: vec3f) -> f32 {
    let d = b - a; let den = dot(d, d);
    var t = 0.0;
    if (den > 0.0) { t = clamp(dot(p - a, d) / den, 0.0, 1.0); }
    let x = p - (a + t * d);
    return dot(x, x);
}
fn triangle_distance(p: vec3f, a: vec3f, b: vec3f, c: vec3f) -> f32 {
    let u = b - a; let v = c - a; let n = cross(u, v);
    let area = dot(n, n);
    let r = p - a;
    let bv = dot(cross(r, v), n) / area;
    let bw = dot(cross(u, r), n) / area;
    if (area > 0.0 && bv >= 0.0 && bw >= 0.0 && 1.0 - bv - bw >= 0.0) {
        let x = p - (a + bv * u + bw * v);
        return sqrt(dot(x, x));
    }
    return sqrt(min(point_segment_sq(p, a, b), min(point_segment_sq(p, a, c), point_segment_sq(p, b, c))));
}

fn contact_pot(d: f32, r: f32, k: f32) -> vec2f {
    let pen = max(r - d, 0.0);
    let load = k * (pen / r) * pen;
    return vec2f(load * pen / 3.0, load);
}
struct FW { v: f32, g: vec3f }
fn friction_work(rel: vec3f, n: vec3f, load: f32, eps: f32) -> FW {
    let tg = rel - dot(rel, n) * n;
    let d = length(tg);
    let ratio = min(d / eps, 1.0);
    var v = load * (d - eps / 3.0);
    var der = load;
    if (d < eps) { v = load * d * ratio * (1.0 - ratio / 3.0); der = load * ratio * (2.0 - ratio); }
    var g = vec3f(0.0);
    if (d > 0.0) { g = der * (tg / d); g -= dot(g, n) * n; }
    return FW(v, g);
}

// ---------------------------------------------------------------- DAT separators
struct Cert { valid: bool, n: vec3f, s: vec3f, gap: f32 }
fn certify(raw: vec3f, pos: array<vec3f, 3>, np: u32, neg: array<vec3f, 3>, nn: u32) -> Cert {
    var PP = pos; var QQ = neg;
    let l = length(raw);
    if (l <= 1e-9) { return Cert(false, vec3f(0.0), QQ[0], 0.0); }
    let n = raw / l;
    let o = QQ[0];
    var pmin = dot(n, PP[0] - o);
    for (var i = 1u; i < np; i++) { pmin = min(pmin, dot(n, PP[i] - o)); }
    var sup = QQ[0]; var nmax = 0.0;
    for (var i = 1u; i < nn; i++) { let pr = dot(n, QQ[i] - o); if (pr > nmax) { nmax = pr; sup = QQ[i]; } }
    let gap = pmin - nmax;
    return Cert(gap > 0.0, n, sup, gap);
}
fn certify_u(axis: vec3f, pos: array<vec3f, 3>, np: u32, neg: array<vec3f, 3>, nn: u32) -> Cert {
    let c = certify(axis, pos, np, neg, nn);
    if (c.valid) { return c; }
    return certify(-axis, pos, np, neg, nn);
}
fn feature_cross(u: vec3f, v: vec3f) -> vec3f {
    let u2 = dot(u, u); let v2 = dot(v, v);
    if (u2 <= 1e-18 || v2 <= 1e-18) { return vec3f(0.0); }
    let c = cross(u, v); let c2 = dot(c, c);
    if (c2 <= 1e-8 * u2 * v2) { return vec3f(0.0); }
    return c / sqrt(c2);
}
fn closest_on_segment(p: vec3f, a: vec3f, b: vec3f) -> vec3f {
    let d = b - a; let d2 = dot(d, d);
    if (d2 <= 1e-18) { return a; }
    if (dot(p - a, p - a) <= dot(p - b, p - b)) { return a + clamp(dot(p - a, d) / d2, 0.0, 1.0) * d; }
    return b - clamp(dot(p - b, -d) / d2, 0.0, 1.0) * d;
}
// Returns (n, support, gap) in a Cert; valid = gap > 0.
fn vt_separator(v: vec3f, a: vec3f, b: vec3f, c: vec3f, eps: f32) -> Cert {
    let pos = array<vec3f, 3>(v, v, v);
    let neg = array<vec3f, 3>(a, b, c);
    let cl = tri_closest(a, b, c, v);
    var best = certify_u(v - cl.c, pos, 1u, neg, 3u);
    if (best.valid && best.gap >= 2.0 * eps) { return best; }
    if (!best.valid) { best = Cert(false, vec3f(0.0), a, 0.0); }
    let fn_ = feature_cross(b - a, c - a);
    var axes = array<vec3f, 4>(fn_, cross(fn_, b - a), cross(fn_, c - a), cross(fn_, c - b));
    for (var i = 0u; i < 4u; i++) {
        let k = certify_u(axes[i], pos, 1u, neg, 3u);
        if (k.valid && k.gap > best.gap) { best = k; }
    }
    best.valid = best.gap > 0.0;
    return best;
}
fn ee_separator(a0: vec3f, a1: vec3f, b0: vec3f, b1: vec3f, eps: f32) -> Cert {
    let pos = array<vec3f, 3>(a0, a1, a1);
    let neg = array<vec3f, 3>(b0, b1, b1);
    let da = a1 - a0; let db = b1 - b0;
    let st = cpee(a0, a1, b0, b1, 1e-18);
    let axis0 = a0 + st.x * da - b0 - st.y * db;
    var best = certify_u(axis0, pos, 2u, neg, 2u);
    if (best.valid && best.gap >= 2.0 * eps) { return best; }
    if (!best.valid) { best.gap = 0.0; }
    let da2 = dot(da, da); let db2 = dot(db, db);
    var ax6 = vec3f(0.0); if (da2 > 1e-18) { ax6 = axis0 - dot(axis0, da) / da2 * da; }
    var ax7 = vec3f(0.0); if (db2 > 1e-18) { ax7 = axis0 - dot(axis0, db) / db2 * db; }
    var axes = array<vec3f, 7>(feature_cross(db, da), a0 - closest_on_segment(a0, b0, b1),
        a1 - closest_on_segment(a1, b0, b1), closest_on_segment(b0, a0, a1) - b0,
        closest_on_segment(b1, a0, a1) - b1, ax6, ax7);
    for (var i = 0u; i < 7u; i++) {
        let k = certify_u(axes[i], pos, 2u, neg, 2u);
        if (k.valid && k.gap > best.gap) { best = k; }
    }
    best.valid = best.gap > 0.0;
    return best;
}
fn division_plane(n: vec3f, sup: vec3f, gap: f32, pa: f32, na: f32, eps: f32) -> vec3f {
    var ratio = 0.5;
    if (gap >= 2.0 * eps) {
        let total = pa + na;
        if (total > 0.0) { ratio = na / total; }
        let lo = max(0.05, eps / gap);
        ratio = clamp(ratio, lo, 1.0 - lo);
    }
    return sup + (ratio * gap) * n;
}
fn truncation_t(v: vec3f, dv: vec3f, n: vec3f, d: vec3f, gamma: f32, eps: f32) -> f32 {
    let s0 = dot(n, v - d) - eps;
    let s1 = s0 + dot(n, dv);
    if (s0 < 0.0) { return select(0.0, 1.0, s1 >= s0); }
    if (s1 >= 0.0) { return 1.0; }
    return clamp(s0 / (s0 - s1) * gamma, 0.0, 1.0);
}
fn expand_lo(lo: vec3f, hi: vec3f, motion: f32) -> f32 {
    let scale = max(1.0, max(amax3(lo), amax3(hi)));
    let extent = vmax3(hi - lo);
    return (motion + 24.0 * sep_eps(scale) + 0.01 * extent) * (1.0 / 0.94) + 1e-5 * scale;
}
"""


# ------------------------------------------------------------------ kernels
# Each kernel: bindings [(name, kind)] with kind in
#   "f" read f32, "fw" rw f32, "u" read u32, "uw" rw u32, "fa" atomic-float rw (u32 bits), "ua" atomic u32 rw
# params [(name, "u32"|"f32")]; vec3 accessors ld_/st_/add_ are generated for names listed in vec3.

KERNELS = {}


def kernel(name, bindings, params, body, vec3=(), wg=64, prelude=True, extra=""):
    KERNELS[name] = dict(bindings=bindings, params=params, body=body, vec3=vec3, wg=wg,
                         prelude=prelude, extra=extra)


kernel("predict", [("pos", "f"), ("vel", "f"), ("pvel", "f"), ("inertial", "fw"), ("goal", "fw")],
       [("n", "u32"), ("vel_scale", "f32"), ("dt", "f32"), ("gstep", "f32"), ("mode", "u32")], """
    if (i >= P.n) { return; }
    let v = ld_vel(i);
    let inert = ld_pos(i) + P.vel_scale * v;
    st_inertial(i, inert);
    var t = inert;
    if (P.mode == 2u) { t.y -= P.gstep; }
    if (P.mode == 1u) { t.y -= clamp((ld_pvel(i).y - v.y) * P.dt, 0.0, P.gstep); }
    st_goal(i, t);
""", vec3=("pos", "vel", "pvel", "inertial", "goal"))

kernel("push_out", [("x", "fw"), ("pts", "f"), ("nrm", "f")], [("n", "u32"), ("nc", "u32"), ("radius", "f32")], """
    if (i >= P.n) { return; }
    var p = ld_x(i);
    for (var c = 0u; c < P.nc; c++) {
        let n = ld_nrm(i * P.nc + c);
        p += max(P.radius - dot(p - ld_pts(i * P.nc + c), n), 0.0) * n;
    }
    st_x(i, p);
""", vec3=("x", "pts", "nrm"))

kernel("set_pins", [("x", "fw"), ("ids", "u"), ("pins", "f")], [("n", "u32")], """
    if (i >= P.n) { return; }
    st_x(ids[i], ld_pins(i));
""", vec3=("x", "pins"))

kernel("axpy3", [("out", "fw"), ("a", "f"), ("b", "f")], [("n", "u32"), ("sa", "f32"), ("sb", "f32")], """
    if (i >= 3u * P.n) { return; }
    out[i] = P.sa * a[i] + P.sb * b[i];
""")

# ---- energy gradient
kernel("vertex_grad",
       [("x", "f"), ("inertial", "f"), ("current", "f"), ("vmat", "f"), ("bpts", "f"), ("bdisp", "f"),
        ("bnrm", "f"), ("fext", "f"), ("grad", "fa")],
       [("n", "u32"), ("nc", "u32"), ("dt", "f32"), ("gravity", "f32"), ("radius", "f32"), ("k", "f32"),
        ("eps", "f32")], """
    if (i >= P.n) { return; }
    let xi = ld_x(i);
    let m = vmat[2u * i];
    let mu = vmat[2u * i + 1u];
    var g = m * (xi - ld_inertial(i)) / (P.dt * P.dt);
    g.y += P.gravity * m;
    g -= ld_fext(i);
    for (var c = 0u; c < P.nc; c++) {
        let s = i * P.nc + c;
        let n = ld_bnrm(s);
        let gap = dot(xi - ld_bpts(s), n);
        let pl = contact_pot(gap, P.radius, P.k);
        if (pl.y > 0.0) {
            g -= pl.y * n;
            let fw = friction_work(xi - ld_current(i) - ld_bdisp(s), n, mu * pl.y, P.eps);
            g += fw.g;
        }
    }
    st_grad(i, g);
""", vec3=("x", "inertial", "current", "bpts", "bdisp", "bnrm", "fext", "grad"))

kernel("tet_grad", [("x", "f"), ("tets", "u"), ("tdm", "f"), ("tvol", "f"), ("tlame", "f"), ("grad", "fa")],
       [("nt", "u32")], """
    // Stable Neo-Hookean soft-body tets (cpu geometry.tet_neo_hookean); tdm: row-major 3x3 Dm^-1
    if (i >= P.nt) { return; }
    let a = tets[4u * i]; let b = tets[4u * i + 1u]; let c = tets[4u * i + 2u]; let d = tets[4u * i + 3u];
    let xa = ld_x(a);
    let e0 = ld_x(b) - xa; let e1 = ld_x(c) - xa; let e2 = ld_x(d) - xa;
    let m = 9u * i;
    let f0 = e0 * tdm[m] + e1 * tdm[m + 3u] + e2 * tdm[m + 6u];
    let f1 = e0 * tdm[m + 1u] + e1 * tdm[m + 4u] + e2 * tdm[m + 7u];
    let f2 = e0 * tdm[m + 2u] + e1 * tdm[m + 5u] + e2 * tdm[m + 8u];
    let c0 = cross(f1, f2); let c1 = cross(f2, f0); let c2 = cross(f0, f1);
    let mu = tlame[2u * i]; let lam = tlame[2u * i + 1u];
    let pr = lam * (dot(f0, c0) - 1.0 - mu / lam);
    let vol = tvol[i];
    let p0 = vol * (mu * f0 + pr * c0); let p1 = vol * (mu * f1 + pr * c1); let p2 = vol * (mu * f2 + pr * c2);
    let gj = p0 * tdm[m] + p1 * tdm[m + 1u] + p2 * tdm[m + 2u];
    let gk = p0 * tdm[m + 3u] + p1 * tdm[m + 4u] + p2 * tdm[m + 5u];
    let gl = p0 * tdm[m + 6u] + p1 * tdm[m + 7u] + p2 * tdm[m + 8u];
    add_grad(a, -gj - gk - gl); add_grad(b, gj); add_grad(c, gk); add_grad(d, gl);
""", vec3=("x", "grad"))

kernel("elastic_grad",
       [("x", "f"), ("faces", "u"), ("dm", "f"), ("area", "f"), ("fmat", "f"), ("hinges", "u"), ("bw", "f"),
        ("brest", "f"), ("grad", "fa")],
       [("nf", "u32"), ("nh", "u32")], """
    if (i < P.nf) {
        let a = faces[3u * i]; let b = faces[3u * i + 1u]; let c = faces[3u * i + 2u];
        let xa = ld_x(a);
        let e1 = ld_x(b) - xa; let e2 = ld_x(c) - xa;
        let d00 = dm[4u * i]; let d01 = dm[4u * i + 1u]; let d10 = dm[4u * i + 2u]; let d11 = dm[4u * i + 3u];
        let f0 = e1 * d00 + e2 * d10; let f1 = e1 * d01 + e2 * d11;
        let cr = cross(f0, f1);
        let det = dot(cr, cr);
        let ratio = sqrt(max(det, 1e-20));
        let mu = fmat[3u * i]; let bulk = fmat[3u * i + 1u];
        var der = (bulk * (ratio - 1.0) - mu) / (2.0 * ratio);
        if (det < 1e-20) { der = fmat[3u * i + 2u]; }
        let ar = area[i];
        let p0 = ar * (mu * f0 + 2.0 * der * cross(f1, cr));
        let p1 = ar * (mu * f1 + 2.0 * der * cross(cr, f0));
        let g1 = p0 * d00 + p1 * d01; let g2 = p0 * d10 + p1 * d11;
        add_grad(a, -g1 - g2); add_grad(b, g1); add_grad(c, g2);
    }
    if (i < P.nh) {
        let h0 = hinges[4u * i]; let h1 = hinges[4u * i + 1u]; let h2 = hinges[4u * i + 2u]; let h3 = hinges[4u * i + 3u];
        let x0 = ld_x(h0); let x1 = ld_x(h1); let x2 = ld_x(h2); let x3 = ld_x(h3);
        let a = x2 - x0; let b = x3 - x0; let c = x3 - x1; let d = x2 - x1;
        let first = cross(a, b); let second = cross(c, d); let edge = x3 - x2;
        let al = length(first); let bl = length(second); let el = length(edge);
        if (al >= 1e-6 && bl >= 1e-6 && el >= 1e-6) {
            let n1 = first / al; let n2 = second / bl; let tg = edge / el;
            let cr = cross(n1, n2);
            let cosine = dot(n1, n2); let sine = dot(tg, cr);
            var angle = atan2(sine, cosine) - brest[i];
            if (angle > 3.14159265358979) { angle -= 6.28318530717959; }
            if (angle < -3.14159265358979) { angle += 6.28318530717959; }
            let scale = bw[i] * angle / (cosine * cosine + sine * sine);
            let dc = -sine * scale; let ds = cosine * scale;
            let q1 = dc * n2 + ds * cross(n2, tg);
            let q2 = dc * n1 + ds * cross(tg, n1);
            let q3 = ds * cr;
            let g1 = (q1 - n1 * dot(n1, q1)) / al;
            let g2 = (q2 - n2 * dot(n2, q2)) / bl;
            let ge = (q3 - tg * dot(tg, q3)) / el;
            let ga = cross(b, g1); let gb = cross(g1, a); let gc = cross(d, g2); let gd = cross(g2, c);
            add_grad(h0, -ga - gb); add_grad(h1, -gc - gd); add_grad(h2, ga + gd - ge); add_grad(h3, gb + gc + ge);
        }
    }
""", vec3=("x", "grad"))

_CLOTH_FORCE = """
    let dist = length(sep);
    if (!(dist < P.radius)) { return; }
    let pl = contact_pot(dist, P.radius, P.k);
    var load = pl.y;
    var n = vec3f(0.0);
    if (dist > 0.0) { n = sep / dist; } else { load = 0.0; }
    var rel = vec3f(0.0);
    for (var c = 0u; c < 4u; c++) { rel += w[c] * (ld_x(ids[c]) - ld_current(ids[c])); }
    let fw = friction_work(rel, n, P.mu * load, P.eps);
    let force = -load * n + fw.g;
    for (var c = 0u; c < 4u; c++) { add_grad(ids[c], w[c] * force); }
"""

kernel("vt_grad", [("x", "f"), ("current", "f"), ("faces", "u"), ("pairs", "u"), ("grad", "fa"), ("dstate", "u")],
       [("n", "u32"), ("slot", "u32"), ("radius", "f32"), ("k", "f32"), ("mu", "f32"), ("eps", "f32")], """
    if (i >= min(dstate[P.slot], P.n)) { return; }
    let v = pairs[2u * i]; let f = pairs[2u * i + 1u];
    var ids = array<u32, 4>(v, faces[3u * f], faces[3u * f + 1u], faces[3u * f + 2u]);
    let tc = tri_closest(ld_x(ids[1]), ld_x(ids[2]), ld_x(ids[3]), ld_x(v));
    let sep = ld_x(v) - tc.c;
    var w = array<f32, 4>(1.0, -tc.b.x, -tc.b.y, -tc.b.z);
""" + _CLOTH_FORCE, vec3=("x", "current", "grad"))

kernel("ee_grad", [("x", "f"), ("current", "f"), ("edges", "u"), ("pairs", "u"), ("grad", "fa"), ("dstate", "u")],
       [("n", "u32"), ("slot", "u32"), ("radius", "f32"), ("k", "f32"), ("mu", "f32"), ("eps", "f32"), ("edge_eps", "f32")], """
    if (i >= min(dstate[P.slot], P.n)) { return; }
    let ea = pairs[2u * i]; let eb = pairs[2u * i + 1u];
    var ids = array<u32, 4>(edges[2u * ea], edges[2u * ea + 1u], edges[2u * eb], edges[2u * eb + 1u]);
    let a = ld_x(ids[0]); let b = ld_x(ids[1]); let c = ld_x(ids[2]); let d = ld_x(ids[3]);
    let st = cpee(a, b, c, d, P.edge_eps);
    let sep = (a + st.x * (b - a)) - (c + st.y * (d - c));
    var w = array<f32, 4>(1.0 - st.x, st.x, st.y - 1.0, -st.y);
""" + _CLOTH_FORCE, vec3=("x", "current", "grad"))

kernel("stitch_grad", [("x", "f"), ("sidx", "u"), ("ratio", "f"), ("aid", "u"), ("atarget", "f"), ("grad", "fa")],
       [("ns", "u32"), ("na", "u32"), ("k", "f32"), ("ak", "f32")], """
    if (i < P.ns) {
        let a = sidx[3u * i]; let b = sidx[3u * i + 1u]; let c = sidx[3u * i + 2u];
        let r = ratio[i];
        let gap = (ld_x(a) - ld_x(b)) - r * (ld_x(c) - ld_x(b));
        let f = P.k * gap;
        add_grad(a, f); add_grad(b, -(1.0 - r) * f); add_grad(c, -r * f);
    }
    if (i < P.na) { add_grad(aid[i], P.ak * (ld_x(aid[i]) - ld_atarget(i))); }
""", vec3=("x", "atarget", "grad"))

# ---- learned optimizer
kernel("net_raw", [("grad", "f"), ("pinned", "u"), ("raw", "fw"), ("part", "fw")], [("n", "u32")], """
    var m = 0.0;
    if (i < 3u * P.n) {
        var g = grad[i];
        if (pinned[i / 3u] != 0u) { g = 0.0; }
        raw[i] = g;
        m = abs(g);
    }
    sh[lid.x] = m;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s >>= 1u) {
        if (lid.x < s) { sh[lid.x] = max(sh[lid.x], sh[lid.x + s]); }
        workgroupBarrier();
    }
    if (lid.x == 0u) { part[wid] = sh[0]; }
""", extra="var<workgroup> sh: array<f32, 64>;")

kernel("net_sq", [("raw", "f"), ("stats", "f"), ("part", "fw")], [("n", "u32")], """
    var m = 0.0;
    let peak = stats[0];
    if (i < 3u * P.n) { let s = raw[i] / select(1.0, peak, peak > 0.0); m = s * s; }
    sh[lid.x] = m;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s >>= 1u) {
        if (lid.x < s) { sh[lid.x] = sh[lid.x] + sh[lid.x + s]; }
        workgroupBarrier();
    }
    if (lid.x == 0u) { part[wid] = sh[0]; }
""", extra="var<workgroup> sh: array<f32, 64>;")

# single workgroup: mode 0 -> stats[0] = max(part), mode 1 -> stats[1] = rms
kernel("net_reduce", [("part", "f"), ("stats", "fw")], [("nparts", "u32"), ("mode", "u32"), ("count", "f32")], """
    var m = 0.0;
    for (var j = lid.x; j < P.nparts; j += 64u) {
        if (P.mode == 0u) { m = max(m, part[j]); } else { m = m + part[j]; }
    }
    sh[lid.x] = m;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s >>= 1u) {
        if (lid.x < s) {
            if (P.mode == 0u) { sh[lid.x] = max(sh[lid.x], sh[lid.x + s]); } else { sh[lid.x] = sh[lid.x] + sh[lid.x + s]; }
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        if (P.mode == 0u) { stats[0] = sh[0]; }
        else { stats[1] = max(stats[0] * sqrt(max(sh[0] / P.count, TINY)), TINY); }
    }
""", extra="var<workgroup> sh: array<f32, 64>;")

# the 9 squashed input features per vertex, once (net_enc1 uses them for all 96 outputs)
kernel("net_feat", [("raw", "f"), ("lastg", "f"), ("lastu", "f"), ("ls", "f"), ("pinned", "u"), ("stats", "f"),
                    ("feat", "fw")], [("n", "u32")], """
    if (i >= P.n) { return; }
    let rms = stats[1];
    let pin = pinned[i] != 0u;
    for (var c = 0u; c < 3u; c++) {
        let f0 = raw[3u * i + c] / rms;
        let f1 = select(lastg[3u * i + c], 0.0, pin) / rms;
        let f2 = select(lastu[3u * i + c], 0.0, pin) / max(exp(ls[c]), TINY);
        feat[9u * i + c] = tanh_(f0 * 0.1);
        feat[9u * i + 3u + c] = tanh_(f1 * 0.1);
        feat[9u * i + 6u + c] = tanh_(f2 * 0.1);
    }
""")

kernel("net_enc1", [("feat", "f"), ("w", "f"), ("b", "f"), ("out", "fw")], [("n", "u32")], """
    if (i >= P.n * 96u) { return; }
    let r = i / 96u; let o = i % 96u;
    var acc = b[o];
    for (var c = 0u; c < 3u; c++) {
        acc += w[o * 9u + c] * 10.0 * feat[9u * r + c];
        acc += w[o * 9u + 3u + c] * 10.0 * feat[9u * r + 3u + c];
        acc += w[o * 9u + 6u + c] * 10.0 * feat[9u * r + 6u + c];
    }
    out[i] = silu(acc);
""")

# 32 lanes per row, 4 rows per workgroup; lane l holds columns l, l + 32, l + 64.
ROW_REDUCE = """
var<workgroup> sh: array<f32, 128>;
fn row_sum(lane: u32, base: u32, v: f32) -> f32 {
    sh[base + lane] = v;
    workgroupBarrier();
    for (var s = 16u; s > 0u; s >>= 1u) {
        if (lane < s) { sh[base + lane] += sh[base + lane + s]; }
        workgroupBarrier();
    }
    let total = sh[base];
    workgroupBarrier();
    return total;
}
"""

kernel("layernorm", [("x", "f"), ("g", "f"), ("b", "f"), ("out", "fw")], [("n", "u32")], """
    let lane = lid.x % 32u; let base = lid.x - lane;
    let r = wid * 4u + lid.x / 32u;
    let ok = r < P.n;
    var v0 = 0.0; var v1 = 0.0; var v2 = 0.0;
    if (ok) { v0 = x[r * 96u + lane]; v1 = x[r * 96u + lane + 32u]; v2 = x[r * 96u + lane + 64u]; }
    let mean = row_sum(lane, base, v0 + v1 + v2) / 96.0;
    let d0 = v0 - mean; let d1 = v1 - mean; let d2 = v2 - mean;
    let inv = 1.0 / sqrt(row_sum(lane, base, d0 * d0 + d1 * d1 + d2 * d2) / 96.0 + 1e-5);
    if (ok) {
        out[r * 96u + lane] = d0 * inv * g[lane] + b[lane];
        out[r * 96u + lane + 32u] = d1 * inv * g[lane + 32u] + b[lane + 32u];
        out[r * 96u + lane + 64u] = d2 * inv * g[lane + 64u] + b[lane + 64u];
    }
""", wg=128, extra=ROW_REDUCE)

kernel("neighbor_mean", [("v", "f"), ("ptr", "u"), ("nbr", "u"), ("out", "fw")], [("n", "u32")], """
    if (i >= P.n * 96u) { return; }
    let r = i / 96u; let c = i % 96u;
    let s = ptr[r]; let e = ptr[r + 1u];
    var acc = 0.0;
    for (var j = s; j < e; j++) { acc += v[nbr[j] * 96u + c]; }
    out[i] = acc / f32(max(e - s, 1u));
""")

# column partial sums of z (rows chunked by 256) for the mean pool
# 4 x 96 threads: each quarter sums 32 rows of a 128-row block, then the quarters are added
kernel("pool_partial", [("z", "f"), ("part", "fw")], [("n", "u32")], """
    let c = lid.x % 96u; let q = lid.x / 96u;
    let r0 = wid * 128u + q * 32u;
    var acc = 0.0;
    for (var r = r0; r < min(r0 + 32u, P.n); r++) { acc += z[r * 96u + c]; }
    psum[lid.x] = acc;
    workgroupBarrier();
    if (q == 0u) { part[wid * 96u + c] = (psum[c] + psum[96u + c]) + (psum[192u + c] + psum[288u + c]); }
""", wg=384, extra="var<workgroup> psum: array<f32, 384>;")

# 4 x 96 threads: partial sums and the 96x96 layer split in quarters, combined in shared memory
kernel("scale_head", [("part", "f"), ("w1", "f"), ("b1", "f"), ("w2", "f"), ("b2", "f"), ("ls", "f"), ("ls_new", "fw")],
       [("nparts", "u32"), ("n", "u32")], """
    let c = lid.x % 96u; let q = lid.x / 96u;
    var acc = 0.0;
    for (var j = q; j < P.nparts; j += 4u) { acc += part[j * 96u + c]; }
    psum[lid.x] = acc;
    workgroupBarrier();
    if (q == 0u) { pooled[c] = ((psum[c] + psum[96u + c]) + (psum[192u + c] + psum[288u + c])) / f32(P.n); }
    workgroupBarrier();
    var h = 0.0;
    for (var k = q * 24u; k < q * 24u + 24u; k++) { h += w1[c * 96u + k] * pooled[k]; }
    psum[lid.x] = h;
    workgroupBarrier();
    if (q == 0u) { hid[c] = silu(b1[c] + ((psum[c] + psum[96u + c]) + (psum[192u + c] + psum[288u + c]))); }
    workgroupBarrier();
    if (c < 3u) {
        var z = b2[c];
        for (var k = 0u; k < 96u; k++) { z += w2[c * 96u + k] * hid[k]; }
        ls_new[c] = max(ls[c] + (2.0 * tanh_(z * 0.5) - 1.0), -20.0);
    }
""", wg=384, extra="var<workgroup> pooled: array<f32, 96>;\nvar<workgroup> hid: array<f32, 96>;\nvar<workgroup> psum: array<f32, 384>;")

kernel("propose", [("d1", "f"), ("w", "f"), ("b", "f"), ("ls_new", "f"), ("cand", "f"), ("out", "fw")], [("n", "u32")], """
    let lane = lid.x % 32u; let base = lid.x - lane;
    let r = wid * 4u + lid.x / 32u;
    let ok = r < P.n;
    var v0 = 0.0; var v1 = 0.0; var v2 = 0.0;
    if (ok) { v0 = d1[r * 96u + lane]; v1 = d1[r * 96u + lane + 32u]; v2 = d1[r * 96u + lane + 64u]; }
    for (var j = 0u; j < 3u; j++) {
        let acc = b[j] + row_sum(lane, base, w[j * 96u + lane] * v0 + w[j * 96u + lane + 32u] * v1 + w[j * 96u + lane + 64u] * v2);
        if (ok && lane == 0u) { out[3u * r + j] = cand[3u * r + j] + exp(ls_new[j]) * tanh_(acc); }
    }
""", wg=128, extra=ROW_REDUCE)


def gemm_rows(n):
    """Rows per thread for an n-row GEMM: big tiles for big meshes, more workgroups for small ones."""
    return 8 if n >= 8192 else 4 if n >= 3072 else 2


def gemm_source(K, O, act, residual, TM=8):
    """Register-tiled GEMM: out[r, o] = act(sum_k in[r, k] W[o, k] + b[o]) (+ res[r, o]).
    Workgroup tile (16 * TM) rows x 32 cols, K step 16, 128 threads with TM x 4 outputs each.
    K % 16 == 0, O % 32 == 0, TM in (2, 4, 8). Each output sums k in increasing order (same rounding as a plain loop)."""
    assert K % 16 == 0 and O % 32 == 0 and TM in (2, 4, 8), (K, O, TM)
    res_bind = "@group(0) @binding(5) var<storage, read> res: array<f32>;" if residual else ""
    acts = {"none": "v", "silu": "silu(v)", "gelu": "0.5 * v * (1.0 + erf_(v * 0.7071067811865476))"}
    add = " + res[r * {O}u + o]".format(O=O) if residual else ""
    BM, RG = 16 * TM, 4 * TM  # tile rows, vec4 row groups per k
    PAD = RG + 1  # padded row of As (shared-memory bank conflicts on the stores)
    NA = RG * 16 // 128  # vec4 A stores per thread per k step
    nv = TM // 4 or 1  # vec4 rows read per thread (TM 2 reads half a vec4)
    decl = " ".join(f"var c{r} = vec4f(0.0);" for r in range(TM))
    if TM == 2:
        loads = f"let a = As[kk * {PAD}u + ty / 2u]; let h = select(a.xy, a.zw, (ty % 2u) == 1u);"
        fma = "c0 += h.x * b; c1 += h.y * b;"
    else:
        loads = " ".join(f"let a{v} = As[kk * {PAD}u + {nv}u * ty + {v}u];" for v in range(nv))
        fma = " ".join(f"c{4 * v + q} += a{v}.{'xyzw'[q]} * b;" for v in range(nv) for q in range(4))
    emits = " ".join(f"emit(r + {r}u, o, c{r});" for r in range(TM))
    return PRELUDE + f"""
struct Prm {{ n: u32, p1: u32, p2: u32, p3: u32 }}
@group(0) @binding(0) var<uniform> P: Prm;
@group(0) @binding(1) var<storage, read> inp: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read> B: array<f32>;
@group(0) @binding(4) var<storage, read_write> outp: array<f32>;
{res_bind}
// [k][row / 4] and [k][col / 4], rows padded against shared-memory bank conflicts on the stores.
// Only whole-vec4 stores: vec4 component stores into workgroup memory break on Metal.
var<workgroup> As: array<vec4f, {16 * PAD}>;
var<workgroup> Bs: array<vec4f, 144>;
fn emit(r: u32, o0: u32, acc: vec4f) {{
    if (r >= P.n) {{ return; }}
    for (var j = 0u; j < 4u; j++) {{
        let o = o0 + j;
        let v = acc[j] + B[o];
        outp[r * {O}u + o] = {acts[act]}{add};
    }}
}}
fn ld_in(r: u32, k: u32) -> f32 {{
    if (r < P.n) {{ return inp[r * {K}u + k]; }}
    return 0.0;
}}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {{
    let r0 = wid.x * {BM}u;
    let o0 = wid.y * 32u;
    let tx = lid % 8u;
    let ty = lid / 8u;
    {decl}
    for (var k0 = 0u; k0 < {K}u; k0 += 16u) {{
        for (var t = 0u; t < {max(NA, 1)}u; t++) {{
            let idx = lid + 128u * t;
            if (idx < {RG * 16}u) {{
                let kc = idx % 16u; let rg = idx / 16u;
                let r = r0 + 4u * rg; let k = k0 + kc;
                As[kc * {PAD}u + rg] = vec4f(ld_in(r, k), ld_in(r + 1u, k), ld_in(r + 2u, k), ld_in(r + 3u, k));
            }}
        }}
        {{
            let kc = lid % 16u; let cg = lid / 16u;
            let o = o0 + 4u * cg; let k = k0 + kc;
            Bs[kc * 9u + cg] = vec4f(W[o * {K}u + k], W[(o + 1u) * {K}u + k], W[(o + 2u) * {K}u + k], W[(o + 3u) * {K}u + k]);
        }}
        workgroupBarrier();
        for (var kk = 0u; kk < 16u; kk++) {{
            {loads} let b = Bs[kk * 9u + tx];
            {fma}
        }}
        workgroupBarrier();
    }}
    let r = r0 + ty * {TM}u; let o = o0 + tx * 4u;
    {emits}
}}
"""


# ---- DAT
kernel("dat_init", [("proposed", "f"), ("origin", "f"), ("disp", "fw"), ("vb", "fw"), ("frac", "ua"), ("flags", "ua")],
       [("n", "u32")], """
    if (i == 0u) { atomicStore(&flags[0], 0u); atomicStore(&flags[1], 0u); }
    if (i >= P.n) { return; }
    let p = ld_origin(i);
    let d = ld_proposed(i) - p;
    st_disp(i, d);
    let pad = expand_lo(p, p, length(d));
    st_vb(2u * i, p - vec3f(pad)); st_vb(2u * i + 1u, p + vec3f(pad));
    atomicStore(&frac[i], bitcast<u32>(1.0));
""", vec3=("proposed", "origin", "disp", "vb"))

kernel("dat_bounds", [("origin", "f"), ("disp", "f"), ("faces", "u"), ("edges", "u"), ("fb", "fw"), ("eb", "fw")],
       [("nf", "u32"), ("ne", "u32")], """
    if (i < P.nf) {
        let a = faces[3u * i]; let b = faces[3u * i + 1u]; let c = faces[3u * i + 2u];
        let pa = ld_origin(a); let pb = ld_origin(b); let pc = ld_origin(c);
        let lo = min(pa, min(pb, pc)); let hi = max(pa, max(pb, pc));
        let m = sqrt(max(dot(ld_disp(a), ld_disp(a)), max(dot(ld_disp(b), ld_disp(b)), dot(ld_disp(c), ld_disp(c)))));
        let pad = expand_lo(lo, hi, m);
        st_fb(2u * i, lo - vec3f(pad)); st_fb(2u * i + 1u, hi + vec3f(pad));
    }
    if (i < P.ne) {
        let a = edges[2u * i]; let b = edges[2u * i + 1u];
        let pa = ld_origin(a); let pb = ld_origin(b);
        let lo = min(pa, pb); let hi = max(pa, pb);
        let m = sqrt(max(dot(ld_disp(a), ld_disp(a)), dot(ld_disp(b), ld_disp(b))));
        let pad = expand_lo(lo, hi, m);
        st_eb(2u * i, lo - vec3f(pad)); st_eb(2u * i + 1u, hi + vec3f(pad));
    }
""", vec3=("origin", "disp", "fb", "eb"))

_SEPARATED = "any(hi0 < lo1) || any(hi1 < lo0)"
_CLIP = """
fn clip(v: u32, p: vec3f, d: vec3f, n: vec3f, plane: vec3f, gamma: f32, eps: f32) {
    let t = truncation_t(p, d, n, plane, gamma, eps);
    if (t < 1.0) { atomicMin(&frac[v], bitcast<u32>(t)); }
}
"""

kernel("dat_vt", [("origin", "f"), ("disp", "f"), ("vb", "f"), ("fb", "f"), ("faces", "u"), ("pairs", "u"), ("frac", "ua"), ("dstate", "u")],
       [("n", "u32"), ("slot", "u32"), ("gamma", "f32")], """
    if (i >= min(dstate[P.slot], P.n)) { return; }
    let v = pairs[2u * i]; let f = pairs[2u * i + 1u];
    let lo0 = ld_vb(2u * v); let hi0 = ld_vb(2u * v + 1u);
    let lo1 = ld_fb(2u * f); let hi1 = ld_fb(2u * f + 1u);
    if (""" + _SEPARATED + """) { return; }
    let t0 = faces[3u * f]; let t1 = faces[3u * f + 1u]; let t2 = faces[3u * f + 2u];
    let dv = ld_disp(v); let d0 = ld_disp(t0); let d1 = ld_disp(t1); let d2 = ld_disp(t2);
    if (dot(dv, dv) == 0.0 && dot(d0, d0) == 0.0 && dot(d1, d1) == 0.0 && dot(d2, d2) == 0.0) { return; }
    let pv = ld_origin(v); let p0 = ld_origin(t0); let p1 = ld_origin(t1); let p2 = ld_origin(t2);
    let eps = sep_eps(max(1.0, max(max(amax3(pv), amax3(p0)), max(amax3(p1), amax3(p2)))));
    let s = vt_separator(pv, p0, p1, p2, eps);
    if (!s.valid) { return; }
    let va = max(-dot(s.n, dv), 0.0);
    let ta = max(max(dot(s.n, d0), dot(s.n, d1)), max(dot(s.n, d2), 0.0));
    let plane = division_plane(s.n, s.s, s.gap, va, ta, eps);
    clip(v, pv, dv, s.n, plane, P.gamma, eps);
    clip(t0, p0, d0, -s.n, plane, P.gamma, eps);
    clip(t1, p1, d1, -s.n, plane, P.gamma, eps);
    clip(t2, p2, d2, -s.n, plane, P.gamma, eps);
""", vec3=("origin", "disp", "vb", "fb"), extra=_CLIP)

kernel("dat_ee", [("origin", "f"), ("disp", "f"), ("eb", "f"), ("edges", "u"), ("pairs", "u"), ("frac", "ua"), ("dstate", "u")],
       [("n", "u32"), ("slot", "u32"), ("gamma", "f32")], """
    if (i >= min(dstate[P.slot], P.n)) { return; }
    let ea = pairs[2u * i]; let ebi = pairs[2u * i + 1u];
    let lo0 = ld_eb(2u * ea); let hi0 = ld_eb(2u * ea + 1u);
    let lo1 = ld_eb(2u * ebi); let hi1 = ld_eb(2u * ebi + 1u);
    if (""" + _SEPARATED + """) { return; }
    let a0 = edges[2u * ea]; let a1 = edges[2u * ea + 1u]; let b0 = edges[2u * ebi]; let b1 = edges[2u * ebi + 1u];
    let da0 = ld_disp(a0); let da1 = ld_disp(a1); let db0 = ld_disp(b0); let db1 = ld_disp(b1);
    if (dot(da0, da0) == 0.0 && dot(da1, da1) == 0.0 && dot(db0, db0) == 0.0 && dot(db1, db1) == 0.0) { return; }
    let pa0 = ld_origin(a0); let pa1 = ld_origin(a1); let pb0 = ld_origin(b0); let pb1 = ld_origin(b1);
    let eps = sep_eps(max(1.0, max(max(amax3(pa0), amax3(pa1)), max(amax3(pb0), amax3(pb1)))));
    let s = ee_separator(pa0, pa1, pb0, pb1, eps);
    if (!s.valid) { return; }
    let aa = max(max(-dot(s.n, da0), -dot(s.n, da1)), 0.0);
    let ba = max(max(dot(s.n, db0), dot(s.n, db1)), 0.0);
    let plane = division_plane(s.n, s.s, s.gap, aa, ba, eps);
    clip(a0, pa0, da0, s.n, plane, P.gamma, eps);
    clip(a1, pa1, da1, s.n, plane, P.gamma, eps);
    clip(b0, pb0, db0, -s.n, plane, P.gamma, eps);
    clip(b1, pb1, db1, -s.n, plane, P.gamma, eps);
""", vec3=("origin", "disp", "eb"), extra=_CLIP)

kernel("dat_apply", [("reference", "f"), ("origin", "f"), ("disp", "f"), ("frac", "u"), ("out", "fw"), ("flags", "ua")],
       [("n", "u32"), ("radius", "f32"), ("refresh_radius", "f32")], """
    if (i >= P.n) { return; }
    let point = ld_origin(i);
    let dir = ld_disp(i) * bitcast<f32>(frac[i]);
    let off = point - ld_reference(i);
    let a = dot(dir, dir); let b = 2.0 * dot(off, dir); let c = dot(off, off) - P.radius * P.radius;
    var budget = 1.0;
    if (length(off + dir) > P.radius && a > 0.0) {
        let disc = sqrt(max(b * b - 4.0 * a * c, 0.0));
        var root = 0.0;
        if (b >= 0.0) { root = -2.0 * c / max(b + disc, 1e-30); } else { root = (-b + disc) / max(2.0 * a, 1e-30); }
        budget = clamp(root, 0.0, 1.0);
    }
    let pos = point + dir * budget;
    st_out(i, pos);
    if (budget < 1.0 || length(pos - ld_reference(i)) >= P.refresh_radius) { atomicMax(&flags[0], 1u); }
""", vec3=("reference", "origin", "disp", "out"))

kernel("history", [("prop", "f"), ("cand", "fw"), ("lastu", "fw")], [("n", "u32")], """
    if (i >= 3u * P.n) { return; }
    lastu[i] = prop[i] - cand[i];
    cand[i] = prop[i];
""")

kernel("finish", [("cand", "f"), ("pos", "fw"), ("vel", "fw"), ("pvel", "fw")], [("n", "u32"), ("dt", "f32")], """
    if (i >= 3u * P.n) { return; }
    pvel[i] = vel[i];
    vel[i] = (cand[i] - pos[i]) / P.dt;
    pos[i] = cand[i];
""")

# ---- broad phase: primitive keys on nedo's 64^3 wrap-around grid
kernel("grid_extent", [("x", "f"), ("prims", "u"), ("ext", "ua")], [("n", "u32"), ("k", "u32"), ("slot", "u32")], """
    if (i >= P.n) { return; }
    var lo = ld_x(prims[i * P.k]); var hi = lo;
    for (var j = 1u; j < P.k; j++) { let p = ld_x(prims[i * P.k + j]); lo = min(lo, p); hi = max(hi, p); }
    atomicMax(&ext[P.slot], bitcast<u32>(vmax3(hi - lo)));
""", vec3=("x",))

kernel("grid_keys", [("x", "f"), ("prims", "u"), ("ext", "u"), ("keys", "uw"), ("cell", "fw")],
       [("n", "u32"), ("k", "u32"), ("radius", "f32"), ("pair_margin", "u32"), ("slot", "u32")], """
    let e = bitcast<f32>(ext[P.slot]);
    let bound = select(e * 0.5, e, P.pair_margin != 0u);
    let cs = (P.radius + bound) * 1.001 + 1e-6;
    if (i == 0u) { cell[0] = cs; }
    if (i >= P.n) { return; }
    var lo = ld_x(prims[i * P.k]); var hi = lo;
    for (var j = 1u; j < P.k; j++) { let p = ld_x(prims[i * P.k + j]); lo = min(lo, p); hi = max(hi, p); }
    let c = vec3i(floor((lo + hi) * 0.5 / cs)) & vec3i(63);
    keys[i] = u32(c.x + 64 * c.y + 4096 * c.z);
""", vec3=("x",))

_FILTER = """
fn filtered(row: u32, other: u32) -> bool {
    var lo = fptr[row]; var hi = fptr[row + 1u];
    while (lo < hi) {
        let mid = (lo + hi) / 2u;
        if (fidx[mid] < other) { lo = mid + 1u; } else { hi = mid; }
    }
    return lo < fptr[row + 1u] && fidx[lo] == other;
}
"""

kernel("query_vt", [("x", "f"), ("faces", "u"), ("order", "u"), ("offsets", "u"), ("cell", "f"), ("fptr", "u"),
                    ("fidx", "u"), ("out", "uw"), ("count", "ua")],
       [("n", "u32"), ("radius", "f32"), ("cap", "u32")], """
    if (i >= P.n) { return; }
    let p = ld_x(i);
    let cs = cell[0];
    let c = vec3i(floor(p / cs));
    let r2 = (P.radius + 1e-6) * (P.radius + 1e-6);
    for (var dz = -1; dz <= 1; dz++) {
    for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
        let k = (c + vec3i(dx, dy, dz)) & vec3i(63);
        let key = u32(k.x + 64 * k.y + 4096 * k.z);
        for (var j = offsets[key]; j < offsets[key + 1u]; j++) {
            let f = order[j];
            let a = faces[3u * f]; let b = faces[3u * f + 1u]; let cc = faces[3u * f + 2u];
            let pa = ld_x(a); let pb = ld_x(b); let pc = ld_x(cc);
            let g = max(max(min(pa, min(pb, pc)) - p, p - max(pa, max(pb, pc))), vec3f(0.0));
            if (dot(g, g) >= r2 || a == i || b == i || cc == i) { continue; }
            if (triangle_distance(p, pa, pb, pc) >= P.radius) { continue; }
            if (filtered(i, f)) { continue; }
            let slot = atomicAdd(&count[2], 1u);
            if (slot < P.cap) { out[2u * slot] = i; out[2u * slot + 1u] = f; }
        }
    }}}
""", vec3=("x",), extra=_FILTER)

kernel("query_ee", [("x", "f"), ("edges", "u"), ("order", "u"), ("offsets", "u"), ("cell", "f"), ("fptr", "u"),
                    ("fidx", "u"), ("out", "uw"), ("count", "ua")],
       [("n", "u32"), ("radius", "f32"), ("cap", "u32"), ("edge_eps", "f32")], """
    if (i >= P.n) { return; }
    let a = edges[2u * i]; let b = edges[2u * i + 1u];
    let p = ld_x(a); let q = ld_x(b);
    let lo0 = min(p, q); let hi0 = max(p, q);
    let cs = cell[0];
    let c = vec3i(floor((lo0 + hi0) * 0.5 / cs));
    let r2 = (P.radius + 1e-6) * (P.radius + 1e-6);
    for (var dz = -1; dz <= 1; dz++) {
    for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
        let k = (c + vec3i(dx, dy, dz)) & vec3i(63);
        let key = u32(k.x + 64 * k.y + 4096 * k.z);
        for (var j = offsets[key]; j < offsets[key + 1u]; j++) {
            let e = order[j];
            if (e <= i) { continue; }
            let cc = edges[2u * e]; let d = edges[2u * e + 1u];
            let u = ld_x(cc); let v = ld_x(d);
            let g = max(max(lo0 - max(u, v), min(u, v) - hi0), vec3f(0.0));
            if (dot(g, g) >= r2 || a == cc || a == d || b == cc || b == d) { continue; }
            if (segment_distance(p, q, u, v, P.edge_eps) >= P.radius) { continue; }
            if (filtered(i, e)) { continue; }
            let slot = atomicAdd(&count[3], 1u);
            if (slot < P.cap) { out[2u * slot] = i; out[2u * slot + 1u] = e; }
        }
    }}}
""", vec3=("x",), extra=_FILTER)

# ---- GPU counting sort of grid keys (64^3 cells = 256 scan blocks of 1024) and dispatch gating
NCELL = 64 ** 3
kernel("zero_u", [("buf", "uw")], [("n", "u32")], """
    if (i >= P.n) { return; }
    buf[i] = 0u;
""")

kernel("copy_f", [("src", "f"), ("dst", "fw")], [("n", "u32")], """
    if (i >= P.n) { return; }
    dst[i] = src[i];
""")

kernel("hist", [("keys", "u"), ("cnt", "ua")], [("n", "u32")], """
    if (i >= P.n) { return; }
    atomicAdd(&cnt[keys[i]], 1u);
""")

_SCAN = """
var<workgroup> sh: array<u32, 256>;
fn inclusive_scan(t: u32, v: u32) -> u32 {
    sh[t] = v;
    workgroupBarrier();
    for (var s = 1u; s < 256u; s <<= 1u) {
        var x = sh[t];
        if (t >= s) { x += sh[t - s]; }
        workgroupBarrier();
        sh[t] = x;
        workgroupBarrier();
    }
    return sh[t];
}
"""

kernel("scan_block", [("cnt", "u"), ("off", "uw"), ("bsum", "uw")], [("pad", "u32")], """
    let base = wid * 1024u + 4u * lid.x;
    let a = cnt[base]; let b = cnt[base + 1u]; let c = cnt[base + 2u]; let d = cnt[base + 3u];
    let tsum = a + b + c + d;
    let inc = inclusive_scan(lid.x, tsum);
    let ex = inc - tsum;
    off[base] = ex; off[base + 1u] = ex + a; off[base + 2u] = ex + a + b; off[base + 3u] = ex + a + b + c;
    if (lid.x == 255u) { bsum[wid] = inc; }
""", wg=256, extra=_SCAN)

kernel("scan_top", [("bsum", "uw"), ("off", "uw")], [("ncell", "u32")], """
    let v = bsum[lid.x];
    let inc = inclusive_scan(lid.x, v);
    bsum[lid.x] = inc - v;
    if (lid.x == 255u) { off[P.ncell] = inc; }
""", wg=256, extra=_SCAN)

kernel("scan_add", [("off", "uw"), ("bsum", "u")], [("ncell", "u32")], """
    if (i >= P.ncell) { return; }
    off[i] += bsum[i / 1024u];
""")

# hist counted up, scatter counts back down: cnt is all zero again afterwards
kernel("scatter", [("keys", "u"), ("off", "u"), ("cnt", "ua"), ("order", "uw")], [("n", "u32")], """
    if (i >= P.n) { return; }
    let k = keys[i];
    let c = atomicSub(&cnt[k], 1u);
    order[off[k] + c - 1u] = i;
""")

# Indirect-dispatch arguments for every registered slot. table row: kind (0 fixed threads, 1 VT pairs, 2 EE pairs),
# threads, workgroup size, gated (zero workgroups unless live). mode: 0 live = refresh flag, 1 live &= refresh flag,
# 2 keep live (after a detection: pair counts changed), 3 live = 1. status: max VT/EE count this step, detections.
kernel("gate", [("flags", "u"), ("live", "uw"), ("dstate", "u"), ("table", "u"), ("args", "uw"), ("status", "uw")],
       [("nslots", "u32"), ("mode", "u32"), ("cap_vt", "u32"), ("cap_ee", "u32")], """
    let f = flags[0] != 0u;
    let old = live[0] != 0u;
    var l = true;
    if (P.mode == 0u) { l = f; }
    if (P.mode == 1u) { l = old && f; }
    if (P.mode == 2u) { l = old; }
    for (var s = lid.x; s < P.nslots; s += 64u) {
        let kind = table[4u * s]; let wg = max(table[4u * s + 2u], 1u);
        var t = table[4u * s + 1u];
        if (kind == 1u) { t = min(dstate[2], P.cap_vt); }
        if (kind == 2u) { t = min(dstate[3], P.cap_ee); }
        let g = (t + wg - 1u) / wg;
        var x = min(g, 65535u);
        var y = 1u;
        if (x > 0u) { y = (g + x - 1u) / x; }
        if (table[4u * s + 3u] != 0u && !l) { x = 0u; }
        args[3u * s] = x; args[3u * s + 1u] = y; args[3u * s + 2u] = 1u;
    }
    storageBarrier();
    if (lid.x == 0u) {
        live[0] = select(0u, 1u, l);
        if (P.mode == 2u && l) { status[0] = max(status[0], dstate[2]); status[1] = max(status[1], dstate[3]); }
        if (P.mode != 2u && l) { status[3] += 1u; }
    }
""", wg=64)


# ---- collider closest point (2-level BVH: fixed groups of 32 faces per component)
kernel("body_bounds", [("bx", "f"), ("bfaces", "u"), ("groups", "u"), ("gb", "fw")], [("ng", "u32")], """
    if (i >= P.ng) { return; }
    var lo = vec3f(3.0e38); var hi = vec3f(-3.0e38);
    for (var j = 0u; j < 32u; j++) {
        let f = groups[i * 32u + j];
        if (f == 0xffffffffu) { continue; }
        for (var c = 0u; c < 3u; c++) { let p = ld_bx(bfaces[3u * f + c]); lo = min(lo, p); hi = max(hi, p); }
    }
    st_gb(3u * i, lo); st_gb(3u * i + 1u, hi);
    st_gb(3u * i + 2u, ld_bx(bfaces[3u * groups[i * 32u]]));
""", vec3=("bx", "gb"))

kernel("body_query", [("x", "f"), ("bs", "f"), ("bnext", "f"), ("bcur", "f"), ("bfaces", "u"), ("groups", "u"), ("gb", "f"),
                      ("crange", "u"), ("pts", "fw"), ("disp", "fw"), ("nrm", "fw")],
       [("n", "u32"), ("nc", "u32"), ("track", "u32")], """
    // bs: the collider the closest point is found on (bnext; bcur with track, then carried to bnext)
    if (i >= P.n * P.nc) { return; }
    let v = i / P.nc; let comp = i % P.nc;
    let g0 = crange[comp]; let g1 = crange[comp + 1u];
    let p = ld_x(v);
    var best = 3.0e38;
    for (var g = g0; g < g1; g++) { let d = p - ld_gb(3u * g + 2u); best = min(best, dot(d, d)); }
    var bf = 0u; var buv = vec2f(1.0, 0.0);
    var bestd = 3.0e38;
    for (var g = g0; g < g1; g++) {
        let gap = max(max(ld_gb(3u * g) - p, p - ld_gb(3u * g + 1u)), vec3f(0.0));
        if (dot(gap, gap) > min(best, bestd)) { continue; }
        for (var j = 0u; j < 32u; j++) {
            let f = groups[g * 32u + j];
            if (f == 0xffffffffu) { continue; }
            let pa = ld_bs(bfaces[3u * f]); let pb = ld_bs(bfaces[3u * f + 1u]); let pc = ld_bs(bfaces[3u * f + 2u]);
            let e0 = pb - pa; let e1 = pc - pa; let e2 = pc - pb;
            if (length(cross(e0, e1)) / (dot(e0, e0) + dot(e1, e1) + dot(e2, e2)) < 1e-6) { continue; }
            let uv = ericson(pa, pb, pc, p);
            let q = uv.x * pa + uv.y * pb + (1.0 - uv.x - uv.y) * pc;
            let d = dot(q - p, q - p);
            if (d < bestd) { bestd = d; bf = f; buv = uv; }
        }
    }
    // inside: a ray along cpu.RAY crosses the surface an odd number of times (Warp mesh_query_point_sign_parity,
    // nedo's body query; intersect_ray_tri_woop with kz = y, kx = z, ky = x)
    let D = vec3f(1.0297009944915771, 1.0864722728729248, 1.0346949100494385);
    let sx = D.z / D.y; let sy = D.x / D.y; let sz = 1.0 / D.y;
    var hits = 0u;
    for (var g = g0; g < g1; g++) {
        let t0 = (ld_gb(3u * g) - p) / D; let t1 = (ld_gb(3u * g + 1u) - p) / D;
        if (min(min(t1.x, t1.y), t1.z) < max(max(max(t0.x, t0.y), t0.z), 0.0)) { continue; }
        for (var j = 0u; j < 32u; j++) {
            let f = groups[g * 32u + j];
            if (f == 0xffffffffu) { continue; }
            let a = ld_bs(bfaces[3u * f]) - p; let b = ld_bs(bfaces[3u * f + 1u]) - p; let c = ld_bs(bfaces[3u * f + 2u]) - p;
            let ax = a.z - sx * a.y; let ay = a.x - sy * a.y;
            let bx = b.z - sx * b.y; let by = b.x - sy * b.y;
            let cx = c.z - sx * c.y; let cy = c.x - sy * c.y;
            let U = cx * by - cy * bx; let V = ax * cy - ay * cx; let W = bx * ay - by * ax;
            if ((U < 0.0 || V < 0.0 || W < 0.0) && (U > 0.0 || V > 0.0 || W > 0.0)) { continue; }
            let det = U + V + W;
            if (det == 0.0) { continue; }
            let T = sz * (U * a.y + V * b.y + W * c.y);
            if (T == 0.0 || (T > 0.0) == (det > 0.0)) { hits += 1u; }
        }
    }
    let sgn = select(1.0, -1.0, (hits & 1u) == 1u);
    let ia = bfaces[3u * bf]; let ib = bfaces[3u * bf + 1u]; let ic = bfaces[3u * bf + 2u];
    var pa = ld_bs(ia); var pb = ld_bs(ib); var pc = ld_bs(ic);
    let u = buv.x; let w = 1.0 - buv.x - buv.y; let vv = buv.y;
    var q = u * pa + vv * pb + w * pc;
    let rel = p - q; let ln = length(rel);
    var n = normalize(cross(pb - pa, pc - pa));
    if (ln > 1e-7) { n = sgn * (rel / ln); }
    if (P.track == 1u) {  // carry the point and normal with the face (cpu.carry)
        let t0 = normalize(pb - pa); let f0 = normalize(cross(pb - pa, pc - pa)); let s0 = cross(f0, t0);
        pa = ld_bnext(ia); pb = ld_bnext(ib); pc = ld_bnext(ic);
        let t1 = normalize(pb - pa); let f1 = normalize(cross(pb - pa, pc - pa)); let s1 = cross(f1, t1);
        n = dot(n, t0) * t1 + dot(n, s0) * s1 + dot(n, f0) * f1;
        q = u * pa + vv * pb + w * pc;
    }
    st_pts(i, q);
    st_disp(i, (pa - ld_bcur(ia)) * u + (pb - ld_bcur(ib)) * vv + (pc - ld_bcur(ic)) * w);
    st_nrm(i, n);
""", vec3=("x", "bs", "bnext", "bcur", "gb", "pts", "disp", "nrm"))


def kernel_source(name):
    k = KERNELS[name]
    lines = [PRELUDE if k["prelude"] else ""]
    fields = ", ".join(f"{p}: {t}" for p, t in k["params"]) or "pad0: u32"
    lines.append(f"struct Prm {{ {fields} }}")
    lines.append("@group(0) @binding(0) var<uniform> P: Prm;")
    types = {"f": ("read", "f32"), "fw": ("read_write", "f32"), "u": ("read", "u32"), "uw": ("read_write", "u32"),
             "fa": ("read_write", "atomic<u32>"), "ua": ("read_write", "atomic<u32>")}
    for b, (name_, kind) in enumerate(k["bindings"], 1):
        access, t = types[kind]
        lines.append(f"@group(0) @binding({b}) var<storage, {access}> {name_}: array<{t}>;")
    kinds = dict(k["bindings"])
    for v in k["vec3"]:
        if kinds[v] == "fa":
            lines.append(f"""fn st_{v}(i: u32, g: vec3f) {{
    atomicStore(&{v}[3u * i], bitcast<u32>(g.x)); atomicStore(&{v}[3u * i + 1u], bitcast<u32>(g.y));
    atomicStore(&{v}[3u * i + 2u], bitcast<u32>(g.z)); }}
fn addf_{v}(j: u32, x: f32) {{
    var old = atomicLoad(&{v}[j]);
    loop {{
        let r = atomicCompareExchangeWeak(&{v}[j], old, bitcast<u32>(bitcast<f32>(old) + x));
        if (r.exchanged) {{ break; }}
        old = r.old_value;
    }}
}}
fn add_{v}(i: u32, g: vec3f) {{ addf_{v}(3u * i, g.x); addf_{v}(3u * i + 1u, g.y); addf_{v}(3u * i + 2u, g.z); }}""")
        else:
            lines.append(f"fn ld_{v}(i: u32) -> vec3f {{ return vec3f({v}[3u * i], {v}[3u * i + 1u], {v}[3u * i + 2u]); }}")
            if kinds[v] == "fw":
                lines.append(f"fn st_{v}(i: u32, g: vec3f) {{ {v}[3u * i] = g.x; {v}[3u * i + 1u] = g.y; {v}[3u * i + 2u] = g.z; }}")
    lines.append(k["extra"])
    wg = k["wg"]
    lines.append(f"""@compute @workgroup_size({wg})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u,
        @builtin(local_invocation_id) lid3: vec3u, @builtin(workgroup_id) wid3: vec3u) {{
    let i = gid.x + gid.y * nwg.x * {wg}u;
    let wid = wid3.x + wid3.y * nwg.x;
    let lid = lid3;
{k["body"]}
}}""")
    return "\n".join(lines)
