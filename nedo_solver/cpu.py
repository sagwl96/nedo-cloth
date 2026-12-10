"""NumPy (CPU) backend: energy, learned optimizer, contact detection, body query and DAT.

Port of nedo's Warp/Triton kernels. It is the reference the WebGPU backend is tested against,
and the fallback when no GPU adapter exists.
"""
import numpy as np

from .geometry import (
    F32, SMALL, absmax, bending, closest_point_edge_edge, closest_point_to_triangle, contact_potential,
    cross, dot, friction_work, length, safe_div, segment_distance, separation_eps, stretching, tet_neo_hookean,
    triangle_closest_point, triangle_distance,
)

TERM_NAMES = ("inertia", "stretching", "bending", "gravity", "body_contact", "body_friction",
              "cloth_contact", "cloth_friction")


def scatter(n, ids, values):
    """Sum (M,3) values into (n,3) rows given by ids (deterministic, no atomics)."""
    out = np.empty((n, 3), np.float32)
    ids = ids.ravel()
    values = values.reshape(-1, 3)
    for k in range(3):
        out[:, k] = np.bincount(ids, values[:, k], minlength=n)
    return out



# ---------------------------------------------------------------- contact pairs
class Pairs:
    def __init__(self, vt_v, vt_f, ee_a, ee_b):
        self.vt_v, self.vt_f, self.ee_a, self.ee_b = vt_v, vt_f, ee_a, ee_b

    @classmethod
    def empty(cls):
        e = np.empty(0, np.int32)
        return cls(e, e, e, e)


def _cloth_pair_geometry(x, model, pairs, eps):
    """Separation, corner ids and weights for every VT and EE pair (nedo _resolve_cloth_pair)."""
    f = model.faces[pairs.vt_f]
    ids_vt = np.concatenate((pairs.vt_v[:, None], f), 1)
    closest, bary = triangle_closest_point(x[f[:, 0]], x[f[:, 1]], x[f[:, 2]], x[pairs.vt_v])
    sep_vt = x[pairs.vt_v] - closest
    w_vt = np.concatenate((np.ones((len(f), 1), F32), -bary), 1)
    ea, eb = model.edges[pairs.ee_a], model.edges[pairs.ee_b]
    ids_ee = np.concatenate((ea, eb), 1)
    a, b, c, d = x[ea[:, 0]], x[ea[:, 1]], x[eb[:, 0]], x[eb[:, 1]]
    s, t = closest_point_edge_edge(a, b, c, d, F32(eps))
    sep_ee = (a + s[:, None] * (b - a)) - (c + t[:, None] * (d - c))
    w_ee = np.stack((1 - s, s, t - 1, -t), 1)
    return (np.concatenate((sep_vt, sep_ee)), np.concatenate((ids_vt, ids_ee)).astype(np.int64),
            np.concatenate((w_vt, w_ee)).astype(F32))


def _cloth_contact(x, current, model, pairs, radius, k, mu, eps, edge_eps):
    sep, ids, w = _cloth_pair_geometry(x, model, pairs, edge_eps)
    dist = length(sep)
    active = np.isfinite(dist) & (dist < radius)
    value, load = contact_potential(dist, radius, k)
    normal = np.where((dist > 0)[:, None], safe_div(sep, dist[:, None]), 0)
    load = np.where(dist > 0, load, 0)
    rel = (w[..., None] * (x[ids] - current[ids])).sum(1)
    work, slip = friction_work(rel, normal, mu * load, eps)
    force = -load[:, None] * normal + slip
    return active, value, work, force, ids, w


# ---------------------------------------------------------------- energy
class Energy:
    """Incremental potential and analytic gradient (nedo energy/physical.py + stitch.py)."""

    def __init__(self, model, solver_config, stitch=None):
        self.model, self.solver = model, solver_config
        self.stitch = stitch  # (indices, ratios, stiffness, attachment_ids, attachment_stiffness)
        self.targets = None
        self.force = None  # (N,3) external force (wind), constant over a step

    def _params(self, body_k, cloth_k):
        c, m = self.model.config, self.model.material
        return dict(
            body_k=c.body_contact_stiffness if body_k is None else body_k,
            cloth_k=c.cloth_contact_stiffness if cloth_k is None else cloth_k,
            cloth_mu=m.friction if m.cloth_friction is None else m.cloth_friction,
            eps=F32(c.friction_eps * c.dt),
        )

    def _body_terms(self, x, current, body, k, mu, eps):
        r = self.model.config.body_contact_radius
        energy = np.zeros(len(x), F32)
        work = np.zeros(len(x), F32)
        grad = np.zeros_like(x)
        if body is None:
            return energy, work, grad
        points, disp, normals = body
        for c in range(points.shape[1]):
            n = normals[:, c]
            gap = dot(x - points[:, c], n)
            value, load = contact_potential(gap, F32(r), F32(k))
            on = load > 0
            rel = x - current - disp[:, c]
            fv, fg = friction_work(rel, n, np.asarray(mu, F32) * load, eps)
            energy += np.where(on, value, 0)
            work += np.where(on, fv, 0)
            grad += np.where(on[:, None], -load[:, None] * n + fg, 0)
        return energy, work, grad

    def gradient(self, x, inertial, current, body, pairs, body_k=None, cloth_k=None):
        m, c = self.model, self.model.config
        p = self._params(body_k, cloth_k)
        mass = m.vertex_mass[:, None]
        g = mass * (x - inertial) / F32(c.dt * c.dt)
        g[:, 1] += F32(c.gravity) * m.vertex_mass
        g += self._body_terms(x, current, body, p["body_k"], m.vertex_friction, p["eps"])[2]
        f, fs = m.faces, m.face_stiffness
        g1, g2 = stretching(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]], m.dm_inverse, m.face_area,
                            fs[:, 0], fs[:, 1], fs[:, 2])
        n = len(x)
        g += scatter(n, f, np.stack((-g1 - g2, g1, g2), 1))
        h = m.hinges
        gh = bending(x[h[:, 0]], x[h[:, 1]], x[h[:, 2]], x[h[:, 3]], m.bending_weight, rest=m.bending_rest)
        g += scatter(n, h, np.stack(gh, 1))
        if m.tets is not None:
            g += scatter(n, m.tets, tet_neo_hookean(x, m.tets, m.tet_dm_inverse, m.tet_volume, m.tet_lame))
        if pairs is not None and p["cloth_k"] != 0.0 and len(pairs.vt_v) + len(pairs.ee_a):
            active, _, _, force, ids, w = _cloth_contact(
                x, current, m, pairs, F32(c.cloth_contact_radius), F32(p["cloth_k"]), F32(p["cloth_mu"]),
                p["eps"], self.solver.edge_eps)
            g += scatter(n, ids[active], w[active][..., None] * force[active][:, None])
        g += self._stitch(x)[1]
        if self.force is not None:
            g -= self.force
        return g.astype(F32)

    def _stitch(self, x):
        values = np.zeros(2, F32)
        grad = np.zeros_like(x)
        if self.stitch is None:
            return values, grad
        idx, ratios, k, att_ids, att_k = self.stitch
        if len(idx):
            i, j, kk = idx.T
            r = ratios[:, None]
            gap = (x[i] - x[j]) - r * (x[kk] - x[j])
            values[0] = 0.5 * k * dot(gap, gap).sum()
            force = F32(k) * gap
            grad += scatter(len(x), np.stack((i, j, kk), 1), np.stack((force, -(1 - r) * force, -r * force), 1))
        if len(att_ids):
            gap = x[att_ids] - self.targets
            values[1] = 0.5 * att_k * dot(gap, gap).sum()
            grad += scatter(len(x), att_ids, F32(att_k) * gap)
        return values, grad

    def evaluate(self, x, inertial, current, body, pairs, body_k=None, cloth_k=None):
        m, c = self.model, self.model.config
        p = self._params(body_k, cloth_k)
        d = x - inertial
        terms = dict.fromkeys(TERM_NAMES, 0.0)
        terms["inertia"] = float((m.vertex_mass * dot(d, d)).sum() / (2 * c.dt * c.dt))
        terms["gravity"] = float((c.gravity * m.vertex_mass * x[:, 1]).sum())
        be, bw, _ = self._body_terms(x, current, body, p["body_k"], m.vertex_friction, p["eps"])
        terms["body_contact"], terms["body_friction"] = float(be.sum()), float(bw.sum())
        f, fs = m.faces, m.face_stiffness
        terms["stretching"] = float(stretching(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]], m.dm_inverse,
                                               m.face_area, fs[:, 0], fs[:, 1], fs[:, 2], values=True).sum())
        h = m.hinges
        terms["bending"] = float(bending(x[h[:, 0]], x[h[:, 1]], x[h[:, 2]], x[h[:, 3]], m.bending_weight,
                                         values=True, rest=m.bending_rest).sum())
        if m.tets is not None:
            terms["tet_elasticity"] = float(tet_neo_hookean(x, m.tets, m.tet_dm_inverse, m.tet_volume, m.tet_lame,
                                                            values=True).sum())
        if pairs is not None and p["cloth_k"] != 0.0 and len(pairs.vt_v) + len(pairs.ee_a):
            active, value, work, *_ = _cloth_contact(
                x, current, m, pairs, F32(c.cloth_contact_radius), F32(p["cloth_k"]), F32(p["cloth_mu"]),
                p["eps"], self.solver.edge_eps)
            terms["cloth_contact"] = float(value[active].sum())
            terms["cloth_friction"] = float(work[active].sum())
        if self.stitch is not None:
            values, _ = self._stitch(x)
            terms["stitch"] = float(values[0])
            if len(self.stitch[3]):
                terms["attachment"] = float(values[1])
        if self.force is not None:
            terms["external"] = -float((self.force * x).sum())
        return sum(terms.values()), terms


# ---------------------------------------------------------------- learned optimizer
def _erf(x):
    # Abramowitz-Stegun 7.1.26 (|error| < 1.5e-7, below float32 resolution of GELU's output).
    s = np.sign(x)
    a = np.abs(x)
    t = 1 / (1 + 0.3275911 * a)
    y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-a * a)
    return (s * y).astype(F32)


def _ln(x, w, b, eps=1e-5):
    mean = x.mean(-1, keepdims=True)
    var = ((x - mean) ** 2).mean(-1, keepdims=True)
    return (x - mean) / np.sqrt(var + F32(eps)) * w + b


def _silu(x):
    return x / (1 + np.exp(-x))


class Network:
    """LearnedOptimizer(width=96, depth=1) forward pass in float32 (nedo nn/network.py)."""

    def __init__(self, weights, graph):
        self.w = {k: np.asarray(v, F32) for k, v in weights.items() if k != "config_json"}
        self.indptr, self.neighbors = graph
        self.degree = np.diff(self.indptr).astype(F32)

    def lin(self, x, name):
        return x @ self.w[name + ".weight"].T + self.w[name + ".bias"]

    def neighbor_mean(self, v):
        sums = np.add.reduceat(v[self.neighbors], self.indptr[:-1], axis=0)
        return sums / np.maximum(self.degree, 1)[:, None]

    def __call__(self, gradient, history, pinned):
        last_grad, last_update, log_scale = history
        mask = pinned[:, None]
        raw = np.where(mask, 0, gradient).astype(F32)
        peak = np.abs(raw).max()
        scaled = raw / (peak if peak > 0 else F32(1))
        count = max((~pinned).sum() * 3, 1)
        tiny = np.finfo(F32).tiny
        rms = max(peak * np.sqrt(max((scaled * scaled).sum() / count, tiny)), tiny)
        step = np.maximum(np.exp(log_scale), tiny)
        clip = lambda v: F32(10) * np.tanh(v / F32(10))  # noqa: E731
        feat = np.concatenate((clip(raw / F32(rms)), clip(np.where(mask, 0, last_grad) / F32(rms)),
                               clip(np.where(mask, 0, last_update) / step)), 1).astype(F32)
        w = self.w
        h = self.lin(_silu(self.lin(feat, "input_encoder.0")), "input_encoder.2")
        mean = self.neighbor_mean(_ln(h, w["blocks.0.norm1.weight"], w["blocks.0.norm1.bias"]))
        h = h + self.lin(mean, "blocks.0.projection")
        t = self.lin(_ln(h, w["blocks.0.norm2.weight"], w["blocks.0.norm2.bias"]), "blocks.0.mlp.0")
        t = 0.5 * t * (1 + _erf(t * F32(0.7071067811865476)))
        h = h + self.lin(t, "blocks.0.mlp.2")
        norm = _ln(h, w["output_norm.weight"], w["output_norm.bias"]).astype(F32)
        direction = np.tanh(self.lin(_silu(self.lin(norm, "direction_head.0")), "direction_head.2"))
        pooled = norm.mean(0, keepdims=True)
        z = self.lin(_silu(self.lin(pooled, "scale_head.0")), "scale_head.2")
        controller = 2 * np.tanh(z / 2) - 1
        new_scale = np.maximum(log_scale + controller, F32(-20)).astype(F32)
        update = (np.exp(new_scale) * direction).astype(F32)
        return update, (raw, update, new_scale)


def mesh_graph(edges, n):
    """CSR neighbor lists over cloth edges (both directions) plus self loops (nedo MeshGraph)."""
    src = np.concatenate((edges[:, 0], edges[:, 1], np.arange(n)))
    dst = np.concatenate((edges[:, 1], edges[:, 0], np.arange(n)))
    order = np.argsort(dst, kind="stable")
    indptr = np.concatenate(([0], np.cumsum(np.bincount(dst, minlength=n))))
    return indptr.astype(np.int64), src[order].astype(np.int64)


# ---------------------------------------------------------------- broad + narrow phase
def _grid_candidates(points, centers, cell, rows_from=None):
    """Pairs (point row, primitive) whose cells are neighbours on a uniform grid.

    Exact replacement of nedo's 64^3 wrap-around hash (that wrap only adds far-away candidates
    which the distance test rejects).
    """
    lo = np.minimum(points.min(0), centers.min(0))
    pk = np.floor((points - lo) / cell).astype(np.int64)
    ck = np.floor((centers - lo) / cell).astype(np.int64)
    dims = np.maximum(pk.max(0), ck.max(0)) + 3
    key = lambda k: ((k[:, 2] + 1) * dims[1] + (k[:, 1] + 1)) * dims[0] + (k[:, 0] + 1)  # noqa: E731
    ckey = key(ck)
    order = np.argsort(ckey, kind="stable")
    sorted_keys = ckey[order]
    rows, prims = [], []
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            # the three x-neighbours are one contiguous key range
            k = key(pk + [0, dy, dz])
            start = np.searchsorted(sorted_keys, k - 1, "left")
            end = np.searchsorted(sorted_keys, k + 1, "right")
            counts = end - start
            r = np.repeat(np.arange(len(points)), counts)
            idx = np.repeat(start - np.concatenate(([0], np.cumsum(counts)[:-1])), counts) + np.arange(counts.sum())
            rows.append(r)
            prims.append(order[idx])
    return np.concatenate(rows), np.concatenate(prims)


def _filtered(keys, table):
    if not len(table) or not len(keys):
        return np.zeros(len(keys), bool)
    pos = np.minimum(np.searchsorted(table, keys), len(table) - 1)
    return table[pos] == keys


def detect(x, model, radius, edge_eps, chunk=1 << 22):
    """All VT and EE pairs closer than `radius`, minus incident and filtered pairs (nedo Detector)."""
    x = np.asarray(x, F32)
    faces, edges = model.faces, model.edges
    tri = x[faces]
    lo_f, hi_f = tri.min(1), tri.max(1)
    ext = (hi_f - lo_f).max()
    cell = (radius + ext * 0.5) * 1.001 + 1e-6
    v, f = _grid_candidates(x[:model.collide_count], 0.5 * (lo_f + hi_f), cell)  # soft-body insides: no contact
    keep = []
    r2 = F32((radius + 1e-6) ** 2)
    for s in range(0, len(v), chunk):
        vv, ff = v[s:s + chunk], f[s:s + chunk]
        p = x[vv]
        gap = np.maximum(np.maximum(lo_f[ff] - p, p - hi_f[ff]), 0)
        ok = dot(gap, gap) < r2
        vv, ff = vv[ok], ff[ok]
        fv = faces[ff]
        ok = (fv != vv[:, None]).all(1)
        vv, ff, fv = vv[ok], ff[ok], fv[ok]
        ok = triangle_distance(x[vv], x[fv[:, 0]], x[fv[:, 1]], x[fv[:, 2]]) < radius
        vv, ff = vv[ok], ff[ok]
        ok = ~_filtered(vv.astype(np.int64) * len(faces) + ff, model.vt_filter)
        keep.append((vv[ok], ff[ok]))
    vt_v = np.concatenate([k[0] for k in keep]) if keep else np.empty(0, np.int64)
    vt_f = np.concatenate([k[1] for k in keep]) if keep else np.empty(0, np.int64)

    seg = x[edges]
    lo_e, hi_e = seg.min(1), seg.max(1)
    ext = (hi_e - lo_e).max()
    cell = (radius + ext) * 1.001 + 1e-6
    centers = 0.5 * (lo_e + hi_e)
    a, b = _grid_candidates(centers, centers, cell)
    keep = []
    for s in range(0, len(a), chunk):
        aa, bb = a[s:s + chunk], b[s:s + chunk]
        ok = aa < bb
        aa, bb = aa[ok], bb[ok]
        gap = np.maximum(np.maximum(lo_e[aa] - hi_e[bb], lo_e[bb] - hi_e[aa]), 0)
        ok = dot(gap, gap) < r2
        aa, bb = aa[ok], bb[ok]
        ea, eb = edges[aa], edges[bb]
        ok = (ea[:, :1] != eb).all(1) & (ea[:, 1:] != eb).all(1)
        aa, bb, ea, eb = aa[ok], bb[ok], ea[ok], eb[ok]
        ok = segment_distance(x[ea[:, 0]], x[ea[:, 1]], x[eb[:, 0]], x[eb[:, 1]], F32(edge_eps)) < radius
        aa, bb = aa[ok], bb[ok]
        ok = ~_filtered(aa.astype(np.int64) * len(edges) + bb, model.ee_filter)
        keep.append((aa[ok], bb[ok]))
    ee_a = np.concatenate([k[0] for k in keep]) if keep else np.empty(0, np.int64)
    ee_b = np.concatenate([k[1] for k in keep]) if keep else np.empty(0, np.int64)
    return Pairs(vt_v.astype(np.int32), vt_f.astype(np.int32), ee_a.astype(np.int32), ee_b.astype(np.int32))


# ---------------------------------------------------------------- body query
def components(faces, n):
    """Face index lists of each vertex-connected component (nedo trimesh connected_component_labels)."""
    parent = np.arange(n)
    for _ in range(64):  # pointer jumping on min-label propagation
        lab = parent[faces].min(1)
        new = parent.copy()
        for k in range(3):
            np.minimum.at(new, faces[:, k], lab)
        new = new[new]
        if (new == parent).all():
            break
        parent = new
    labels = parent[faces[:, 0]]
    order = []
    seen = {}
    for lab in labels:
        if lab not in seen:
            seen[lab] = len(seen)
    groups = [[] for _ in seen]
    for i, lab in enumerate(labels):
        groups[seen[lab]].append(i)
    return [np.array(g, np.int64) for g in groups]


def _first_min(rows, key):
    """Index of the smallest key in each row group (first one on ties)."""
    order = np.lexsort((key, rows))
    rs = rows[order]
    return order[np.concatenate(([True], rs[1:] != rs[:-1]))] if len(rs) else order


def carry(n, pa, pb, pc, qa, qb, qc):
    """Normal n of the face (pa, pb, pc), turned with the face as it moves to (qa, qb, qc)."""
    def frame(a, b, c):
        t = safe_div(b - a, length(b - a)[:, None])
        f = cross(b - a, c - a)
        f = safe_div(f, length(f)[:, None])
        return t, cross(f, t), f
    t0, s0, f0 = frame(pa, pb, pc)
    t1, s1, f1 = frame(qa, qb, qc)
    return dot(n, t0)[:, None] * t1 + dot(n, s0)[:, None] * s1 + dot(n, f0)[:, None] * f1


def push_out(x, body, radius):
    """Fast colliders: move each vertex out of every collider contact plane (to the contact radius), so the step
    starts outside a collider that moved a long way into the cloth (gpu kernel push_out)."""
    points, _, normals = body
    x = x.copy()
    for c in range(points.shape[1]):
        gap = dot(x - points[:, c], normals[:, c])
        x += np.maximum(F32(radius) - gap, 0)[:, None] * normals[:, c]
    return x.astype(F32)


# Warp mesh_query_point_sign_parity's ray: (1, 1, 1) plus its fixed jitter (rand_init(42), randf(-0.1, 0.1) x 3)
RAY = np.array([1.0297009944915771, 1.0864722728729248, 1.0346949100494385], F32)


class BodyQuery:
    """Closest point + inside/outside sign against each collider component (nedo BodyContactQuery).

    Faces are bucketed into fixed groups (a 2-level BVH) so the CPU cost stays near-linear.
    """

    GROUP = 32

    def __init__(self, faces, n_vertices, first_positions, track=False):
        """track (add-on extension, fast colliders): find the closest point on the collider where it is now, then
        carry it (and its normal) with the collider to where it moves, so a fast thin collider cannot pass a vertex
        within one step. Off: nedo's query on the moved collider."""
        self.track = track
        self.faces = np.asarray(faces, np.int64)
        self.parts = []
        for ids in components(self.faces, n_vertices):
            c = first_positions[self.faces[ids]].mean(1)
            q = ((c - c.min(0)) / np.maximum(np.ptp(c, 0), 1e-9) * 1023).astype(np.int64)
            code = np.zeros(len(ids), np.int64)
            for bit in range(10):
                for ax in range(3):
                    code |= ((q[:, ax] >> bit) & 1) << (3 * bit + ax)
            ids = ids[np.argsort(code, kind="stable")]
            pad = (-len(ids)) % self.GROUP
            ids = np.concatenate((ids, np.full(pad, -1)))
            self.parts.append(ids.reshape(-1, self.GROUP))

    def query(self, points, next_pos, cur_pos):
        """Returns (points, displacement, normals), each (N, C, 3)."""
        out = [self._component(points, next_pos, cur_pos, groups) for groups in self.parts]
        return tuple(np.stack(v, 1) for v in zip(*out))

    def _component(self, p, nxt, cur, groups):
        srch = cur if self.track else nxt  # the mesh the closest point is found on
        valid = groups >= 0
        fid = np.where(valid, groups, groups.max())
        tri = srch[self.faces[fid]]                      # (G,S,3,3)
        lo = np.where(valid[..., None], tri.min(2), np.inf).min(1)
        hi = np.where(valid[..., None], tri.max(2), -np.inf).max(1)
        anchor = tri[:, 0, 0]                           # a surface point of every group
        n = len(p)
        best_d = np.full(n, np.inf, F32)
        best_f = np.zeros(n, np.int64)
        best_uv = np.zeros((n, 2), F32)
        chunk = max(1, (1 << 24) // max(len(groups), 1))
        for s in range(0, n, chunk):
            pp = p[s:s + chunk]
            gap = np.maximum(np.maximum(lo[None] - pp[:, None], pp[:, None] - hi[None]), 0)
            lb = dot(gap, gap)
            ub = dot(pp[:, None] - anchor[None], pp[:, None] - anchor[None]).min(1)
            r, g = np.nonzero(lb <= ub[:, None])
            rr = np.repeat(r, self.GROUP)
            ff = groups[g].ravel()
            ok = ff >= 0
            rr, ff = rr[ok], ff[ok]
            t = srch[self.faces[ff]]
            e0, e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0], t[:, 2] - t[:, 1]
            sliver = length(cross(e0, e1)) / (dot(e0, e0) + dot(e1, e1) + dot(e2, e2)) < 1e-6
            u, v = closest_point_to_triangle(t[:, 0], t[:, 1], t[:, 2], pp[rr])
            c = u[:, None] * t[:, 0] + v[:, None] * t[:, 1] + (1 - u - v)[:, None] * t[:, 2]
            d = np.where(sliver, np.inf, dot(c - pp[rr], c - pp[rr]))
            # first minimum per point: sort by (row, distance)
            sel = _first_min(rr, d)
            rows = rr[sel] + s
            best_d[rows] = d[sel]
            best_f[rows] = ff[sel]
            best_uv[rows] = np.stack((u[sel], v[sel]), 1)
        inside = self._inside(p, srch, groups, lo, hi)
        sign = np.where(inside, F32(-1), F32(1))
        fa = self.faces[best_f]
        pa, pb, pc = srch[fa[:, 0]], srch[fa[:, 1]], srch[fa[:, 2]]
        u, v = best_uv[:, :1], best_uv[:, 1:]
        w = 1 - u - v
        closest = u * pa + v * pb + w * pc
        rel = p - closest
        ln = length(rel)
        fn = cross(pb - pa, pc - pa)
        fn = safe_div(fn, length(fn)[:, None])
        normal = np.where((ln > 1e-7)[:, None], sign[:, None] * safe_div(rel, ln[:, None]), fn)
        if self.track:
            qa, qb, qc = nxt[fa[:, 0]], nxt[fa[:, 1]], nxt[fa[:, 2]]
            normal = carry(normal, pa, pb, pc, qa, qb, qc)
            pa, pb, pc = qa, qb, qc
            closest = u * pa + v * pb + w * pc
        motion = (pa - cur[fa[:, 0]]) * u + (pb - cur[fa[:, 1]]) * v + (pc - cur[fa[:, 2]]) * w
        return closest.astype(F32), motion.astype(F32), normal.astype(F32)

    def _inside(self, p, srch, groups, lo, hi):
        """Warp mesh_query_point_sign_parity (nedo's body query): inside when a ray along RAY crosses the surface an
        odd number of times. Open colliders (a ground plane) count as solid on their back side."""
        d = RAY.astype(np.float64)
        sx, sy, sz = d[2] / d[1], d[0] / d[1], 1.0 / d[1]  # Warp intersect_ray_tri_woop: kz = y, kx = z, ky = x
        hits = np.zeros(len(p), np.int64)
        chunk = max(1, (1 << 22) // max(len(groups), 1))
        for s in range(0, len(p), chunk):
            pp = p[s:s + chunk].astype(np.float64)
            t0 = ((lo[None] - pp[:, None]) / d).max(2)  # ray-box slab test (every ray component is positive)
            t1 = ((hi[None] - pp[:, None]) / d).min(2)
            r, g = np.nonzero(t1 >= np.maximum(t0, 0))
            rr = np.repeat(r, self.GROUP)
            ff = groups[g].ravel()
            ok = ff >= 0
            rr, ff = rr[ok], ff[ok]
            t = srch[self.faces[ff]].astype(np.float64) - pp[rr][:, None]
            a, b, c = t[:, 0], t[:, 1], t[:, 2]
            ax, ay = a[:, 2] - sx * a[:, 1], a[:, 0] - sy * a[:, 1]
            bx, by = b[:, 2] - sx * b[:, 1], b[:, 0] - sy * b[:, 1]
            cx, cy = c[:, 2] - sx * c[:, 1], c[:, 0] - sy * c[:, 1]
            U, V, W = cx * by - cy * bx, ax * cy - ay * cx, bx * ay - by * ax
            det = U + V + W
            T = sz * (U * a[:, 1] + V * b[:, 1] + W * c[:, 1])
            hit = ~(((U < 0) | (V < 0) | (W < 0)) & ((U > 0) | (V > 0) | (W > 0))) & (det != 0)
            hit &= (T == 0) | ((T > 0) == (det > 0))  # t = T / det >= 0
            hits[s:s + chunk] = np.bincount(rr[hit], minlength=len(pp))
        return hits % 2 == 1


# ---------------------------------------------------------------- DAT
_MARGIN = F32(1.0 / 0.94)


def expand_box(lo, hi, motion):
    scale = np.maximum(1, np.maximum(np.abs(lo).max(-1), np.abs(hi).max(-1)))
    extent = (hi - lo).max(-1)
    pad = (motion + 24 * separation_eps(scale) + F32(0.01) * extent) * _MARGIN + F32(1e-5) * scale
    return lo - pad[..., None], hi + pad[..., None]


def _certify(raw_n, pos, neg):
    """_certify_separator for stacked pos (M,P,3) / neg (M,Q,3)."""
    ln = length(raw_n)
    ok = ln > SMALL
    n = safe_div(raw_n, ln[:, None])
    origin = neg[:, 0]
    pos_min = dot(n[:, None], pos - origin[:, None]).min(1)
    proj = dot(n[:, None], neg - origin[:, None])
    proj[:, 0] = 0
    arg = proj.argmax(1)  # first maximum, 0 when nothing is > 0
    neg_max = proj[np.arange(len(arg)), arg]
    support = neg[np.arange(len(arg)), arg]
    gap = pos_min - neg_max
    return ok & (gap > 0), n, support, np.where(ok, gap, 0)


def _certify_unoriented(axis, pos, neg):
    v1, n1, s1, g1 = _certify(axis, pos, neg)
    v2, n2, s2, g2 = _certify(-axis, pos, neg)
    pick = lambda a, b: np.where((v1 if a.ndim == 1 else v1[:, None]), a, b)  # noqa: E731
    return v1 | v2, pick(n1, n2), pick(s1, s2), pick(g1, g2)


def _feature_cross(u, v):
    u2, v2 = dot(u, u), dot(v, v)
    c = cross(u, v)
    c2 = dot(c, c)
    zero = (u2 <= SMALL * SMALL) | (v2 <= SMALL * SMALL) | (c2 <= F32(1e-8) * u2 * v2)
    return np.where(zero[:, None], 0, safe_div(c, np.sqrt(c2)[:, None]))


def _closest_on_segment(p, a, b):
    d = b - a
    d2 = dot(d, d)
    near_a = dot(p - a, p - a) <= dot(p - b, p - b)
    ta = np.clip(safe_div(dot(p - a, d), d2), 0, 1)
    tb = np.clip(safe_div(dot(p - b, -d), d2), 0, 1)
    out = np.where(near_a[:, None], a + ta[:, None] * d, b - tb[:, None] * d)
    return np.where((d2 <= SMALL * SMALL)[:, None], a, out)


def _best(start, candidates, pos, neg):
    """Keep the first strictly larger certified gap, as nedo's separator loops do."""
    valid, n, s, g, eps = start
    n, s = np.where(valid[:, None], n, 0), np.where(valid[:, None], s, neg[:, 0])
    g = np.where(valid, g, 0)
    done = valid & (g >= 2 * eps)
    for axis in candidates:
        v2, n2, s2, g2 = _certify_unoriented(axis, pos, neg)
        better = v2 & (g2 > g) & ~done
        n, s, g = np.where(better[:, None], n2, n), np.where(better[:, None], s2, s), np.where(better, g2, g)
    return n, s, g


def vt_separator(v, a, b, c, eps):
    closest, _ = triangle_closest_point(a, b, c, v)
    pos, neg = v[:, None], np.stack((a, b, c), 1)
    start = _certify_unoriented(v - closest, pos, neg) + (eps,)
    fn = _feature_cross(b - a, c - a)
    return _best(start, [fn, cross(fn, b - a), cross(fn, c - a), cross(fn, c - b)], pos, neg)


def ee_separator(a0, a1, b0, b1, eps):
    da, db = a1 - a0, b1 - b0
    s, t = closest_point_edge_edge(a0, a1, b0, b1, SMALL * SMALL)
    axis0 = a0 + s[:, None] * da - b0 - t[:, None] * db
    pos, neg = np.stack((a0, a1), 1), np.stack((b0, b1), 1)
    start = _certify_unoriented(axis0, pos, neg) + (eps,)
    da2, db2 = dot(da, da), dot(db, db)
    ax6 = np.where((da2 > SMALL * SMALL)[:, None], axis0 - safe_div(dot(axis0, da), da2)[:, None] * da, 0)
    ax7 = np.where((db2 > SMALL * SMALL)[:, None], axis0 - safe_div(dot(axis0, db), db2)[:, None] * db, 0)
    cands = [_feature_cross(db, da), a0 - _closest_on_segment(a0, b0, b1), a1 - _closest_on_segment(a1, b0, b1),
             _closest_on_segment(b0, a0, a1) - b0, _closest_on_segment(b1, a0, a1) - b1, ax6, ax7]
    return _best(start, cands, pos, neg)


def division_plane(n, support, gap, pos_app, neg_app, eps):
    total = pos_app + neg_app
    ratio = np.where(total > 0, safe_div(neg_app, total), F32(0.5))
    lo = np.maximum(F32(0.05), safe_div(eps, gap))
    ratio = np.where(gap >= 2 * eps, np.clip(ratio, lo, 1 - lo), F32(0.5))
    return support + (ratio * gap)[:, None] * n


def truncation_t(v, dv, n, d, gamma, eps):
    s0 = dot(n, v - d) - eps
    s1 = s0 + dot(n, dv)
    t = np.clip(safe_div(s0, s0 - s1) * gamma, 0, 1)
    t = np.where(s1 >= 0, 1, t)
    return np.where(s0 < 0, np.where(s1 >= s0, 1, 0), t).astype(F32)


class DAT:
    """Divide-and-truncate: scale per-vertex steps so no contact pair can cross (nedo collision/dat.py)."""

    def __init__(self, model, query_radius, gamma):
        self.model, self.gamma = model, F32(gamma)
        self.radius = F32(gamma * query_radius * 0.5)

    def project(self, reference, pairs, proposed, current):
        m = self.model
        origin = current
        disp = (proposed - origin).astype(F32)
        motion = length(disp)
        vlo, vhi = expand_box(origin, origin, motion)
        frac = np.ones(len(origin), F32)
        if len(pairs.vt_v):
            f = m.faces
            tri = origin[f]
            flo, fhi = expand_box(tri.min(1), tri.max(1), motion[f].max(1))
            v, fi = pairs.vt_v, pairs.vt_f
            sep = ((vhi[v] < flo[fi]) | (fhi[fi] < vlo[v])).any(1)
            ids = np.concatenate((v[:, None], f[fi]), 1)
            moving = (motion[ids] > 0).any(1)
            keep = ~sep & moving
            ids = ids[keep]
            P, D = origin[ids], disp[ids]
            eps = separation_eps(np.maximum(1, absmax(P[:, 0], P[:, 1], P[:, 2], P[:, 3])))
            n, sup, gap = vt_separator(P[:, 0], P[:, 1], P[:, 2], P[:, 3], eps)
            ok = gap > 0
            v_app = np.maximum(-dot(n, D[:, 0]), 0)
            t_app = np.maximum(np.max(dot(n[:, None], D[:, 1:]), 1), 0)
            plane = division_plane(n, sup, gap, v_app, t_app, eps)
            self._clip(frac, ids[ok], P[ok], D[ok], n[ok], plane[ok], eps[ok], (1, -1, -1, -1))
        if len(pairs.ee_a):
            e = m.edges
            seg = origin[e]
            elo, ehi = expand_box(seg.min(1), seg.max(1), motion[e].max(1))
            a, b = pairs.ee_a, pairs.ee_b
            sep = ((ehi[a] < elo[b]) | (ehi[b] < elo[a])).any(1)
            ids = np.concatenate((e[a], e[b]), 1)
            moving = (motion[ids] > 0).any(1)
            keep = ~sep & moving
            ids = ids[keep]
            P, D = origin[ids], disp[ids]
            eps = separation_eps(np.maximum(1, absmax(P[:, 0], P[:, 1], P[:, 2], P[:, 3])))
            n, sup, gap = ee_separator(P[:, 0], P[:, 1], P[:, 2], P[:, 3], eps)
            ok = gap > 0
            a_app = np.maximum(np.max(-dot(n[:, None], D[:, :2]), 1), 0)
            b_app = np.maximum(np.max(dot(n[:, None], D[:, 2:]), 1), 0)
            plane = division_plane(n, sup, gap, a_app, b_app, eps)
            self._clip(frac, ids[ok], P[ok], D[ok], n[ok], plane[ok], eps[ok], (1, 1, -1, -1))
        # apply with a reach budget around the snapshot reference
        direction = disp * frac[:, None]
        offset = origin - reference
        a = dot(direction, direction)
        b = 2 * dot(offset, direction)
        c = dot(offset, offset) - self.radius * self.radius
        disc = np.sqrt(np.maximum(b * b - 4 * a * c, 0))
        root = np.where(b >= 0, -2 * c / np.maximum(b + disc, F32(1e-30)), (-b + disc) / np.maximum(2 * a, F32(1e-30)))
        limit = (length(offset + direction) > self.radius) & (a > 0)
        budget = np.where(limit, np.clip(root, 0, 1), 1).astype(F32)
        pos = (origin + direction * budget[:, None]).astype(F32)
        refresh = bool(((budget < 1) | (length(pos - reference) >= self.radius * F32(1 - 1e-6))).any())
        return pos, refresh

    def _clip(self, frac, ids, P, D, n, plane, eps, signs):
        for k, sgn in enumerate(signs):
            t = truncation_t(P[:, k], D[:, k], sgn * n, plane, self.gamma, eps)
            low = t < 1
            np.minimum.at(frac, ids[low, k], t[low])
