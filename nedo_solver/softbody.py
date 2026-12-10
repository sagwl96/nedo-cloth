"""Soft bodies from a closed surface mesh (add-on extension): a tetrahedral cage and the surface embedded in it.

The cage is the grid cubes that touch the surface or are inside it, each cube split into 6 tets (Freudenthal,
mirrored by the cell's parity on each axis: neighbouring cubes share their face diagonals, so the tets match, and no
diagonal direction is preferred). Its outer vertices are then pulled onto the
surface (as far as no tet gets flat), so the cage collides close to the real shape. Each surface vertex is a fixed
barycentric mix of the 4 corners of one cage tet.
"""
import numpy as np

from .geometry import closest_point_to_triangle
from .model import surface_first, tet_surface

# 6 tets of a unit cube, corners as bit codes x + 2y + 4z: the paths 0 -> 7 along the axes in each order
_CUBE = np.array([[0, 1 << a, (1 << a) | (1 << b), 7] for a, b in
                  ((0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1))])


def _surface_points(vertices, faces, step):
    """The vertices plus points on every triangle no more than `step` apart."""
    tri = vertices[faces]
    longest = np.linalg.norm(tri - np.roll(tri, 1, 1), axis=2).max(1)
    out = [vertices]
    k = np.maximum(np.ceil(longest / step).astype(np.int64), 1)
    for n in np.unique(k):
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = i + j <= n
        u, v = i[keep] / n, j[keep] / n
        t = tri[k == n]
        out.append((t[:, None, 0] * (1 - u - v)[None, :, None] + t[:, None, 1] * u[None, :, None]
                    + t[:, None, 2] * v[None, :, None]).reshape(-1, 3))
    return np.concatenate(out)


def _solid_cells(points, origin, h, dims):
    """Cells with a surface point in them, plus the cells they enclose (not reached from the border)."""
    full = np.zeros(dims, bool)
    c = np.floor((points - origin) / h).astype(np.int64)
    full[c[:, 0], c[:, 1], c[:, 2]] = True
    outside = np.zeros(dims, bool)
    outside[[0, -1]], outside[:, [0, -1]], outside[:, :, [0, -1]] = True, True, True
    outside &= ~full
    while True:  # flood fill from the border through empty cells
        grow = outside.copy()
        for ax in range(3):
            for s in (1, -1):
                grow |= np.roll(outside, s, ax)
        grow &= ~full
        if (grow == outside).all():
            return ~outside
        outside = grow


def _closest_on_surface(points, vertices, faces, reach):
    """Closest point on the triangles to each point (np.inf where none is within `reach`)."""
    from .cpu import _grid_candidates
    tri = vertices[faces]
    lo, hi = tri.min(1), tri.max(1)
    cell = float((hi - lo).max()) + reach
    rows, prims = _grid_candidates(points, 0.5 * (lo + hi), cell)
    best = np.full(len(points), np.inf)
    out = np.full_like(points, np.inf)
    for s in range(0, len(rows), 1 << 21):
        r, p = rows[s:s + (1 << 21)], prims[s:s + (1 << 21)]
        a, b, c = (tri[p, k] for k in range(3))
        u, v = closest_point_to_triangle(a, b, c, points[r])
        q = u[:, None] * a + v[:, None] * b + (1 - u - v)[:, None] * c
        d = ((q - points[r]) ** 2).sum(1)
        order = np.lexsort((d, r))
        first = np.ones(len(order), bool)
        first[1:] = r[order][1:] != r[order][:-1]
        sel = order[first]
        better = d[sel] < best[r[sel]]
        best[r[sel][better]] = d[sel][better]
        out[r[sel][better]] = q[sel][better]
    out[best > reach * reach] = np.inf
    return out


def _volumes(x, tets):
    e = x[tets[:, 1:]] - x[tets[:, :1]]
    return np.linalg.det(e) / 6.0


def voxel_tets(vertices, faces, resolution=10, fit=True):
    """Cage of a closed surface (vertices (V,3), triangles (F,3)) with `resolution` cells along its longest side.

    Returns (cage (C,3) f32, tets (T,4) with the inside vertices last, embed (V,4) cage vertex ids, weights (V,4)):
    vertex i of the surface is sum_k weights[i, k] * cage[embed[i, k]]."""
    vertices = np.asarray(vertices, np.float64)
    faces = np.asarray(faces, np.int64)
    lo, hi = vertices.min(0), vertices.max(0)
    h = float((hi - lo).max()) / max(int(resolution), 1)
    if h <= 0:
        raise ValueError("soft body: the mesh has no size")
    origin = lo - h  # one empty cell around the mesh
    dims = np.floor((hi - origin) / h).astype(np.int64) + 2
    solid = _solid_cells(_surface_points(vertices, faces, 0.5 * h), origin, h, tuple(dims))
    cells = np.argwhere(solid)  # (K,3)
    corner = (np.arange(8)[:, None] >> np.arange(3)) & 1  # bit code -> (dx, dy, dz)
    gid = lambda c: (c[..., 0] * (dims[1] + 1) + c[..., 1]) * (dims[2] + 1) + c[..., 2]  # noqa: E731
    # reflected Freudenthal: each cube's split mirrored by its cell parity per axis, so the cage has no preferred
    # diagonal (one split everywhere made a dropped ball slip sideways); neighbours still share face diagonals
    codes = _CUBE[None] ^ ((cells & 1) * np.array([1, 2, 4])).sum(1)[:, None, None]
    tets = gid(cells[:, None, None] + corner[codes]).reshape(-1, 4)  # (K*6, 4) grid vertex ids
    used, tets = np.unique(tets, return_inverse=True)
    tets = tets.reshape(-1, 4)
    grid = np.stack(np.unravel_index(used, (dims[0] + 1, dims[1] + 1, dims[2] + 1)), 1)
    cage = origin + h * grid
    flip = _volumes(cage, tets) < 0
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]
    rest_volume = _volumes(cage, tets)
    if fit:  # pull the outer cage vertices onto the surface, less where a tet would get too flat
        outer = np.unique(tet_surface(tets)[0])
        target = _closest_on_surface(cage[outer], vertices, faces, 2 * h)
        move = np.where(np.isfinite(target), target - cage[outer], 0.0)
        share = np.ones(len(outer))
        pairs = np.unique(np.sort(tets[:, [0, 1, 0, 2, 0, 3, 1, 2, 1, 3, 2, 3]].reshape(-1, 2), 1), axis=0)
        pairs = np.concatenate((pairs, pairs[:, ::-1]))
        degree = np.bincount(pairs[:, 0], minlength=len(cage))[:, None]
        inner = np.ones(len(cage), bool)
        inner[outer] = False
        for _ in range(12):
            x = cage.copy()
            x[outer] += share[:, None] * move
            for _ in range(30):  # the inside vertices follow: each to the mean of its neighbours (at rest: no move)
                mean = np.stack([np.bincount(pairs[:, 0], x[pairs[:, 1], k], len(cage)) for k in range(3)], 1)
                x[inner] = (mean / degree)[inner]
            bad = _volumes(x, tets) < 0.1 * rest_volume
            if not bad.any():
                break
            hit = np.isin(outer, tets[bad])
            share[hit] *= 0.5
        cage = x
    # embed: of the tets in the vertex's cell and its neighbours (fit moves corners less than a cell), the one
    # that holds it best (outside the fitted cage: the nearest, extended)
    index = np.full(tuple(dims + 2), -1, np.int64)  # cell -> its row in cells; a border of -1 around
    index[tuple((cells + 1).T)] = np.arange(len(cells))
    home = np.floor((vertices - origin) / h).astype(np.int64) + 1
    step = np.stack(np.meshgrid(*([np.arange(-1, 2)] * 3), indexing="ij"), -1).reshape(-1, 3)
    embed, weights = np.empty((len(vertices), 4), np.int64), np.empty((len(vertices), 4))
    for s in range(0, len(vertices), 2048):
        near = index[tuple(np.moveaxis(home[s:s + 2048, None] + step, -1, 0))]  # (B,27)
        cand = np.where(near[..., None] >= 0, near[..., None] * 6 + np.arange(6), -1).reshape(len(near), -1)
        t = tets[np.maximum(cand, 0)]  # (B,162,4)
        a = cage[t[..., 0]]
        m = np.stack([cage[t[..., k]] - a for k in (1, 2, 3)], -1)
        w123 = np.linalg.solve(m, (vertices[s:s + 2048, None] - a)[..., None])[..., 0]
        w = np.concatenate((1 - w123.sum(-1, keepdims=True), w123), -1)
        pick = np.where(cand >= 0, w.min(-1), -np.inf).argmax(1)
        rows = np.arange(len(near))
        embed[s:s + 2048], weights[s:s + 2048] = t[rows, pick], w[rows, pick]
    order = surface_first(len(cage), tets)  # new -> old
    new = np.empty_like(order)
    new[order] = np.arange(len(order))
    return cage[order].astype(np.float32), new[tets], new[embed], weights.astype(np.float32)


def _selftest():
    from .model import Material, PhysicsConfig, build_model
    # a UV sphere (closed), radius 0.15
    n_lat, n_lon, r = 12, 24, 0.15
    th = np.linspace(0, np.pi, n_lat + 1)[1:-1]
    ph = np.linspace(0, 2 * np.pi, n_lon, endpoint=False)
    ring = np.stack([np.outer(np.sin(th), np.cos(ph)), np.outer(np.cos(th), np.ones(n_lon)),
                     np.outer(np.sin(th), np.sin(ph))], -1).reshape(-1, 3)
    verts = np.concatenate(([[0, 1, 0]], ring, [[0, -1, 0]])) * r
    f = []
    for j in range(n_lon):
        f.append((0, 1 + (j + 1) % n_lon, 1 + j))
        last = 1 + (n_lat - 2) * n_lon
        f.append((len(verts) - 1, last + j, last + (j + 1) % n_lon))
    for i in range(n_lat - 2):
        for j in range(n_lon):
            a, b = 1 + i * n_lon + j, 1 + i * n_lon + (j + 1) % n_lon
            f += [(a, b, a + n_lon), (b, b + n_lon, a + n_lon)]
    faces = np.array(f)
    for fit in (False, True):
        cage, tets, embed, w = voxel_tets(verts, faces, resolution=10, fit=fit)
        err = np.abs((cage[embed] * w[..., None]).sum(1) - verts).max()
        assert err < 1e-5, f"embedding reproduces the surface: {err}"
        assert w.min() > (-0.5 if fit else -1e-6), f"surface vertices lie in (or near) their tet: {w.min()}"
        vol = _volumes(cage.astype(np.float64), tets)
        assert (vol > 0).all()
        # conforming: the boundary is only the outer cube faces, 2 triangles each (a face diagonal that two
        # neighbouring cubes split differently would leave inner faces on it)
        lo = verts.min(0)
        h = float((verts.max(0) - lo).max()) / 10
        dims = np.floor((verts.max(0) - (lo - h)) / h).astype(np.int64) + 2
        solid = _solid_cells(_surface_points(verts, faces, 0.5 * h), lo - h, h, tuple(dims))
        exposed = sum(int(np.abs(np.diff(solid.astype(np.int8), axis=a)).sum()) for a in range(3))
        assert len(tet_surface(tets)[0]) == 2 * exposed, (len(tet_surface(tets)[0]), exposed)
        total = vol.sum() / (4 / 3 * np.pi * r ** 3)
        outer = np.unique(tet_surface(tets)[0])
        off = np.abs(np.linalg.norm(cage[outer], axis=1) - r) / (2 * r / 10)
        print(f"fit {fit}: {len(cage)} cage vertices, {len(tets)} tets, volume {total:.2f} x the sphere, outer "
              f"vertices off the surface: median {np.median(off):.2f}, most {off.max():.2f} cells; min weight {w.min():.3f}")
        if fit:  # shortcut: a cube corner can not reach the surface without a flat tet; a finer grid gets closer
            # (this sphere: 1.10x its volume at 10 cells, 1.03x at 16)
            assert 0.95 < total < 1.2 and np.median(off) < 0.25 and off.max() < 0.75, (total, off)
        m = build_model(cage, np.zeros((0, 3), np.int64), Material(), PhysicsConfig(), tets=tets,
                        tet_lame=(3e4, 1e5), tet_density=1000.0)
        assert m.n_surface == len(outer) and abs(m.vertex_mass.sum() - 1000.0 * vol.sum()) < 1e-3
    print("softbody selftest ok")


if __name__ == "__main__":
    _selftest()
