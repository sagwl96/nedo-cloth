"""Vectorized NumPy versions of nedo's per-primitive geometry functions (Warp/Triton -> NumPy).

All functions take (..., 3) float32 arrays and work element-wise over the leading axes.
"""
import numpy as np

F32 = np.float32
SEPARATION_EPS = F32(1e-6)
FP32_EPS = F32(1.1920929e-7)
SMALL = F32(1e-9)


def dot(a, b):
    return (a * b).sum(-1)


def cross(a, b):
    return np.stack((a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
                     a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                     a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]), -1)


def length(a):
    return np.sqrt(dot(a, a))


def safe_div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return a / b


def separation_eps(scale):
    return np.maximum(SEPARATION_EPS, F32(4.0) * FP32_EPS * scale)


def absmax(*vs):
    return np.max(np.stack([np.abs(v).max(-1) for v in vs]), 0)


def triangle_closest_point(a, b, c, p):
    """nedo collision/body.py triangle_closest_point: (closest, bary(u,v,w))."""
    ab, ac = b - a, c - a
    n = cross(ab, ac)
    area = dot(n, n)
    v = safe_div(dot(cross(p - a, ac), n), area)
    w = safe_div(dot(cross(ab, p - a), n), area)
    u = 1 - v - w
    inside = (area > 0) & (np.minimum(u, np.minimum(v, w)) >= 0)
    closest = np.where(inside[..., None], a + v[..., None] * ab + w[..., None] * ac, a)
    bary = np.where(inside[..., None], np.stack((u, v, w), -1), np.array([1, 0, 0], F32))
    best = np.where(inside, -1, dot(p - a, p - a))  # inside: never replaced
    verts = (a, b, c)
    for i in range(3):
        j = (i + 1) % 3
        e = verts[j] - verts[i]
        l2 = dot(e, e)
        t = np.clip(safe_div(dot(p - verts[i], e), l2), 0, 1)
        t = np.where(l2 > 0, t, 0)
        q = verts[i] + t[..., None] * e
        d = dot(p - q, p - q)
        better = (l2 > 0) & (d < best) & ~inside
        best = np.where(better, d, best)
        closest = np.where(better[..., None], q, closest)
        nb = np.zeros_like(bary)
        nb[..., i] = 1 - t
        nb[..., j] = t
        bary = np.where(better[..., None], nb, bary)
    return closest.astype(F32), bary.astype(F32)


def closest_point_to_triangle(a, b, c, p):
    """Warp native closest_point_to_triangle (Ericson): returns (u, v) weights of a, b."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = dot(ab, ap), dot(ac, ap)
    bp = p - b
    d3, d4 = dot(ab, bp), dot(ac, bp)
    cp = p - c
    d5, d6 = dot(ab, cp), dot(ac, cp)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    denom = safe_div(F32(1), va + vb + vc)
    # default: interior
    v = vb * denom
    w = vc * denom
    # Ericson region tests, applied from the last to the first so the first match wins.
    d43, d56 = d4 - d3, d5 - d6
    r_bc = (va <= 0) & (d43 >= 0) & (d56 >= 0)
    wbc = safe_div(d43, d43 + d56)
    v = np.where(r_bc, 1 - wbc, v)
    w = np.where(r_bc, wbc, w)
    r_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    v = np.where(r_ac, 0, v)
    w = np.where(r_ac, safe_div(d2, d2 - d6), w)
    r_c = (d6 >= 0) & (d5 <= d6)
    v = np.where(r_c, 0, v)
    w = np.where(r_c, 1, w)
    r_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    v = np.where(r_ab, safe_div(d1, d1 - d3), v)
    w = np.where(r_ab, 0, w)
    r_b = (d3 >= 0) & (d4 <= d3)
    v = np.where(r_b, 1, v)
    w = np.where(r_b, 0, w)
    r_a = (d1 <= 0) & (d2 <= 0)
    v = np.where(r_a, 0, v)
    w = np.where(r_a, 0, w)
    return (1 - v - w).astype(F32), v.astype(F32)


def closest_point_edge_edge(p1, q1, p2, q2, eps):
    """Warp native closest_point_edge_edge: returns (s, t)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = dot(d1, d1), dot(d2, d2), dot(d2, r)
    c, b = dot(d1, r), dot(d1, d2)
    degen1, degen2 = a <= eps, e <= eps
    denom = a * e - b * b
    s_init = np.where(denom > 0, np.clip(safe_div(b * f - c * e, denom), 0, 1), 0)
    t_init = safe_div(b * s_init + f, e)
    s = np.where(t_init < 0, np.clip(safe_div(-c, a), 0, 1),
                 np.where(t_init > 1, np.clip(safe_div(b - c, a), 0, 1), s_init))
    t = np.where(t_init < 0, 0, np.where(t_init > 1, 1, t_init))
    s = np.where(degen2, np.clip(safe_div(-c, a), 0, 1), s)
    t = np.where(degen2, 0, t)
    s = np.where(degen1, 0, s)
    t = np.where(degen1, np.clip(safe_div(f, e), 0, 1), t)
    both = degen1 & degen2
    return np.where(both, 0, s).astype(F32), np.where(both, 0, t).astype(F32)


def segment_distance(p, q, c, d, eps):
    """Triton segment_distance used by the broad phase."""
    u, v, r = q - p, d - c, p - c
    a, e, f, cc, b = dot(u, u), dot(v, v), dot(v, r), dot(u, r), dot(u, v)
    denom = a * e - b * b
    s = np.where(denom > 0, np.clip(safe_div(b * f - cc * e, denom), 0, 1), 0)
    t = safe_div(b * s + f, e)
    s = np.where(t < 0, np.clip(safe_div(-cc, a), 0, 1), np.where(t > 1, np.clip(safe_div(b - cc, a), 0, 1), s))
    t = np.clip(t, 0, 1)
    s = np.where(e <= eps, np.clip(safe_div(-cc, a), 0, 1), s)
    s = np.where(a <= eps, 0, s)
    t = np.where(a <= eps, np.clip(safe_div(f, e), 0, 1), t)
    t = np.where(e <= eps, 0, t)
    x = t[..., None] * v - s[..., None] * u - r
    return length(x)


def point_segment_sq(p, a, b):
    d = b - a
    den = dot(d, d)
    t = np.where(den > 0, np.clip(safe_div(dot(p - a, d), den), 0, 1), 0)
    x = p - (a + t[..., None] * d)
    return dot(x, x)


def triangle_distance(p, a, b, c):
    """Triton triangle_distance used by the broad phase."""
    u, v = b - a, c - a
    n = cross(u, v)
    area = dot(n, n)
    r = p - a
    bv = safe_div(dot(cross(r, v), n), area)
    bw = safe_div(dot(cross(u, r), n), area)
    inside = (area > 0) & (bv >= 0) & (bw >= 0) & (1 - bv - bw >= 0)
    x = p - (a + bv[..., None] * u + bw[..., None] * v)
    best = np.where(inside, dot(x, x), np.inf)
    out = ~inside
    if out.any():
        edge = np.minimum(point_segment_sq(p, a, b), np.minimum(point_segment_sq(p, a, c), point_segment_sq(p, b, c)))
        best = np.where(out, np.minimum(best, edge), best)
    return np.sqrt(best)


# ---------------------------------------------------------------- energy pieces
def contact_potential(distance, radius, stiffness):
    pen = np.maximum(radius - distance, 0)
    load = stiffness * (pen / radius) * pen
    return load * pen / 3, load


def friction_work(relative, normal, load, epsilon):
    tangent = relative - dot(relative, normal)[..., None] * normal
    d = length(tangent)
    ratio = np.minimum(d / epsilon, 1)
    small = d < epsilon
    value = np.where(small, load * d * ratio * (1 - ratio / 3), load * (d - epsilon / 3))
    deriv = np.where(small, load * ratio * (2 - ratio), load)
    g = np.where((d > 0)[..., None], deriv[..., None] * safe_div(tangent, d[..., None]), 0)
    g = g - dot(g, normal)[..., None] * normal
    return value, g


def stretching(a, b, dm, area, mu, bulk, slope, values=False):
    """mu, bulk, slope: per-face (F,) arrays."""
    dm00, dm10, dm01, dm11 = dm[:, 0, 0, None], dm[:, 1, 0, None], dm[:, 0, 1, None], dm[:, 1, 1, None]
    f0, f1 = a * dm00 + b * dm10, a * dm01 + b * dm11
    cr = cross(f0, f1)
    det = dot(cr, cr)
    ratio = np.sqrt(np.maximum(det, F32(1e-20)))
    tiny = det < F32(1e-20)
    if values:
        density = 0.5 * mu * (dot(f0, f0) + dot(f1, f1) - 2 * ratio) + 0.5 * bulk * (ratio - 1) ** 2
        density = density + np.where(tiny, slope * (det - F32(1e-20)), 0)
        return area * density
    deriv = np.where(tiny, F32(slope), (bulk * (ratio - 1) - mu) / (2 * ratio))[:, None]
    p0 = area[:, None] * (mu[:, None] * f0 + 2 * deriv * cross(f1, cr))
    p1 = area[:, None] * (mu[:, None] * f1 + 2 * deriv * cross(cr, f0))
    return p0 * dm00 + p1 * dm01, p0 * dm10 + p1 * dm11


def tet_neo_hookean(x, tets, dm_inverse, volume, lame, values=False):
    """Stable Neo-Hookean tetrahedra (nedo energy/tet.py): per-tet energy, or the gradient (T,4,3).
    lame: (T,2) mu, lambda of each tet."""
    t = tets.astype(np.int64)
    xi = x[t[:, 0]]
    ds = np.stack((x[t[:, 1]] - xi, x[t[:, 2]] - xi, x[t[:, 3]] - xi), -1)  # edge vectors as columns
    f = ds @ dm_inverse
    f0, f1, f2 = f[..., 0], f[..., 1], f[..., 2]
    c0, c1, c2 = cross(f1, f2), cross(f2, f0), cross(f0, f1)
    mu, lam = lame[:, 0], lame[:, 1]
    stretch = dot(f0, c0) - 1 - mu / lam
    if values:
        invariant = dot(f0, f0) + dot(f1, f1) + dot(f2, f2)
        return volume * (0.5 * mu * (invariant - 3) + 0.5 * lam * stretch * stretch - 0.5 * mu * mu / lam)
    p = (lam * stretch)[:, None]
    stress = np.stack((mu[:, None] * f0 + p * c0, mu[:, None] * f1 + p * c1, mu[:, None] * f2 + p * c2), -1)
    h = volume[:, None, None] * stress @ np.swapaxes(dm_inverse, 1, 2)
    gj, gk, gl = h[..., 0], h[..., 1], h[..., 2]
    return np.stack((-gj - gk - gl, gj, gk, gl), 1)


def bending(x0, x1, x2, x3, weight, values=False, rest=None):
    """Dihedral bending 0.5 w (angle - rest)^2; rest None: flat (nedo)."""
    a, b, c, d = x2 - x0, x3 - x0, x3 - x1, x2 - x1
    first, second, edge = cross(a, b), cross(c, d), x3 - x2
    al, bl, el = length(first), length(second), length(edge)
    ok = (al >= 1e-6) & (bl >= 1e-6) & (el >= 1e-6)
    n1, n2, tg = safe_div(first, al[:, None]), safe_div(second, bl[:, None]), safe_div(edge, el[:, None])
    cr = cross(n1, n2)
    cosine, sine = dot(n1, n2), dot(tg, cr)
    angle = np.arctan2(sine, cosine)
    if rest is not None:  # add-on extension (plasticity): wrap the difference into [-pi, pi]
        angle = angle - rest
        angle = np.where(angle > np.pi, angle - F32(2 * np.pi), np.where(angle < -np.pi, angle + F32(2 * np.pi), angle))
    if values:
        return np.where(ok, 0.5 * weight * angle * angle, 0)
    scale = weight * angle / (cosine * cosine + sine * sine)
    dc, ds = (-sine * scale)[:, None], (cosine * scale)[:, None]

    def nd(n, ln, g):
        return (g - n * dot(n, g)[:, None]) / ln[:, None]

    g1 = nd(n1, al, dc * n2 + ds * cross(n2, tg))
    g2 = nd(n2, bl, dc * n1 + ds * cross(tg, n1))
    ge = nd(tg, el, ds * cr)
    ga, gb, gc, gd = cross(b, g1), cross(g1, a), cross(d, g2), cross(g2, c)
    out = (-ga - gb, -gc - gd, ga + gd - ge, gb + gc + ge)
    return tuple(np.where(ok[:, None], g, 0) for g in out)


def _selftest_tets():
    """tet_neo_hookean: the gradient is the derivative of the energy (finite differences), zero at rest."""
    rng = np.random.default_rng(1)
    rest = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], np.float64) * 0.1
    tets = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    dm = np.swapaxes(rest[tets][:, 1:] - rest[tets][:, :1], 1, 2)
    vol, dmi = np.linalg.det(dm) / 6, np.linalg.inv(dm)
    assert (vol > 0).all()
    lame = np.array([[3.0e4, 1.2e5], [2.0e4, 0.9e5]])
    g0 = tet_neo_hookean(rest, tets, dmi, vol, lame)
    assert np.abs(g0).max() < 1e-9 and np.abs(tet_neo_hookean(rest, tets, dmi, vol, lame, values=True)).max() < 1e-9
    x = rest + rng.normal(0, 0.01, rest.shape)
    g = np.zeros_like(x)
    np.add.at(g, tets, tet_neo_hookean(x, tets, dmi, vol, lame))
    h, num = 1e-6, np.zeros_like(x)
    for i in range(len(x)):
        for k in range(3):
            for s in (1, -1):
                y = x.copy()
                y[i, k] += s * h
                num[i, k] += s * tet_neo_hookean(y, tets, dmi, vol, lame, values=True).sum() / (2 * h)
    assert np.abs(g - num).max() < 1e-5 * np.abs(num).max(), (g, num)
    print("tet selftest ok")


if __name__ == "__main__":
    _selftest_tets()
