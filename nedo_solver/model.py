"""Cloth rest geometry, topology and contact filters (port of nedo/model.py + collision/topology.py).

Pure NumPy: no scipy/trimesh, so it runs inside Blender's Python.
"""
from dataclasses import dataclass

import numpy as np

from .config import Material, PhysicsConfig


@dataclass
class Model:
    rest: np.ndarray            # (N,3) f32
    faces: np.ndarray           # (F,3) i32
    edges: np.ndarray           # (E,2) i32, sorted rows, lexicographic order
    hinges: np.ndarray          # (H,4) i32: opposite0, opposite1, edge0, edge1
    bending_weight: np.ndarray  # (H,) f32
    dm_inverse: np.ndarray      # (F,2,2) f32
    face_area: np.ndarray       # (F,) f32
    vertex_mass: np.ndarray     # (N,) f32
    face_stiffness: np.ndarray  # (F,3) f32: stretch mu (tri_ke), bulk, slope of each face
    vertex_friction: np.ndarray  # (N,) f32: cloth-body friction of each vertex
    rest_edge_length: np.ndarray
    pinned: np.ndarray          # (N,) bool
    vt_filter: np.ndarray       # sorted int64 keys v * F + f
    ee_filter: np.ndarray       # sorted int64 keys a * E + b (symmetric)
    material: Material
    config: PhysicsConfig
    bending_rest: np.ndarray | None = None  # (H,) f32 rest dihedral angles (plasticity); zeros = flat (nedo)
    # soft bodies (tetrahedra; nedo TetModelBuilder). Their surface triangles follow the cloth faces, with no
    # cloth stiffness; vertices [0, n_surface) collide (cloth, then soft-body surface), the rest are inside.
    tets: np.ndarray | None = None           # (T,4) i32
    tet_dm_inverse: np.ndarray | None = None  # (T,3,3) f32
    tet_volume: np.ndarray | None = None     # (T,) f32
    tet_lame: np.ndarray | None = None       # (T,2) f32: mu, lambda
    graph_edges: np.ndarray | None = None    # (G,2) i32: the learned optimizer's graph (edges and tet edges)
    n_surface: int | None = None
    n_cloth_faces: int | None = None  # faces [0, n_cloth_faces) are cloth; the rest soft-body surface

    @property
    def collide_count(self):
        return len(self.rest) if self.n_surface is None else self.n_surface

    @property
    def network_edges(self):
        return self.edges if self.graph_edges is None else self.graph_edges

    def edge_ratios(self, x):
        a, b = self.edges.T
        return np.linalg.norm(x[b] - x[a], axis=-1) / self.rest_edge_length


def csr(rows, cols, n):
    """Rows -> sorted unique column lists as (indptr, indices)."""
    key = np.unique(rows.astype(np.int64) * (cols.max(initial=0) + 1) + cols)
    width = cols.max(initial=0) + 1
    r, c = key // width, key % width
    return np.concatenate(([0], np.cumsum(np.bincount(r, minlength=n)))).astype(np.int64), c.astype(np.int64)


def expand(indptr, indices, rows):
    """For each row id in `rows`, all its CSR entries: returns (position in rows, entry)."""
    counts = indptr[rows + 1] - indptr[rows]
    owner = np.repeat(np.arange(len(rows)), counts)
    start = np.repeat(indptr[rows] - np.concatenate(([0], np.cumsum(counts)[:-1])), counts)
    return owner, indices[start + np.arange(counts.sum())]


def mesh_topology(faces):
    f = faces.astype(np.int64)
    n = f.max() + 1
    e = np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    owner = np.repeat(np.arange(len(f)), 3)
    key = e[:, 0] * n + e[:, 1]
    order = np.argsort(key, kind="stable")
    key, owner = key[order], owner[order]
    uniq, start, counts = np.unique(key, return_index=True, return_counts=True)
    if (counts > 2).any():
        raise ValueError("cloth edges must belong to at most two triangles (non-manifold mesh)")
    edges = np.stack((uniq // n, uniq % n), 1)
    two = counts == 2
    face_pairs = np.stack((owner[start[two]], owner[start[two] + 1]), 1)
    shared = edges[two]
    return edges, face_pairs, shared


def _near_pairs(edges, n, rings):
    """CSR of vertices within rings-1 edge hops (incl. self), as nedo's sparse `near`."""
    eye = np.arange(n)
    rows, cols = eye, eye
    adj_r = np.concatenate((edges[:, 0], edges[:, 1], eye))
    adj_c = np.concatenate((edges[:, 1], edges[:, 0], eye))
    adj = csr(adj_r, adj_c, n)
    for _ in range(rings - 1):
        near = csr(rows, cols, n)
        owner, mid = expand(*near, eye)
        o2, far = expand(*adj, mid)
        rows, cols = owner[o2], far
    return csr(rows, cols, n)


def contact_filter_keys(faces, edges, n, rings):
    near = _near_pairs(edges, n, rings)
    v_faces = csr(faces.ravel(), np.repeat(np.arange(len(faces)), 3), n)
    owner, u = expand(*near, np.arange(n))
    o2, f = expand(*v_faces, u)
    vt = np.unique(owner[o2].astype(np.int64) * len(faces) + f)
    v_edges = csr(edges.ravel(), np.repeat(np.arange(len(edges)), 2), n)
    # edges e1, e2 are filtered when a vertex of e1 is near a vertex of e2
    e_ids = np.repeat(np.arange(len(edges)), 2)
    o1, w = expand(*near, edges.ravel())
    o2, e2 = expand(*v_edges, w)
    e1 = e_ids[o1[o2]]
    keep = e1 != e2
    ee = np.unique(e1[keep].astype(np.int64) * len(edges) + e2[keep])
    return vt, ee


def stitch_contact_filter_keys(faces, edges, n, rings, indices, ratios):
    """Port of nedo's stitch-aware filter: welded seam vertices act as one vertex."""
    endpoint = (ratios == 0) | (ratios == 1)
    ends = indices[endpoint]
    partners = np.where(ratios[endpoint] == 0, ends[:, 1], ends[:, 2])
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in zip(ends[:, 0], partners):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    groups = np.array([find(a) for a in range(n)])
    inserted = {}
    for (i, j, k), r in zip(indices, ratios):
        if 0 < r < 1:
            inserted.setdefault(tuple(sorted((groups[j], groups[k]))), set()).add(groups[i])
    edge_vertices, neighbors = [], [set() for _ in range(n)]
    for j, k in edges:
        gj, gk = groups[j], groups[k]
        verts = {gj, gk} | inserted.get(tuple(sorted((gj, gk))), set())
        edge_vertices.append(verts)
        for v in verts:
            neighbors[v].update(verts - {v})
    face_vertices = []
    for a, b, c in faces:
        g = (groups[a], groups[b], groups[c])
        verts = set(g)
        for p in ((g[0], g[1]), (g[1], g[2]), (g[2], g[0])):
            verts.update(inserted.get(tuple(sorted(p)), set()))
        face_vertices.append(verts)
    near = [{v} for v in range(n)]
    for _ in range(rings - 1):
        near = [s | set().union(*(neighbors[u] for u in s)) for s in near]
    v_faces = [set() for _ in range(n)]
    for f, verts in enumerate(face_vertices):
        for v in verts:
            v_faces[v].add(f)
    v_edges = [set() for _ in range(n)]
    for e, verts in enumerate(edge_vertices):
        for v in verts:
            v_edges[v].add(e)
    vt = sorted(v * len(faces) + f for v in range(n) for u in near[groups[v]] for f in v_faces[u])
    ee = set()
    for e1, verts in enumerate(edge_vertices):
        for v in verts:
            for u in near[v]:
                ee.update(e1 * len(edges) + e2 for e2 in v_edges[u] if e2 != e1)
    return np.unique(np.array(vt, np.int64)), np.unique(np.array(sorted(ee), np.int64))


def tet_surface(tets):
    """Boundary triangles of a tet mesh (in a single tet; wound outward), in nedo's order, and their tets."""
    tets = np.asarray(tets, np.int64)
    faces = tets[:, [[0, 2, 1], [0, 3, 2], [0, 1, 3], [1, 2, 3]]].reshape(-1, 3)
    _, inverse, counts = np.unique(np.sort(faces, 1), axis=0, return_inverse=True, return_counts=True)
    boundary = counts[inverse.ravel()] == 1
    return faces[boundary], np.repeat(np.arange(len(tets)), 4)[boundary]


def surface_first(n, tets):
    """A vertex order (new -> old) with every soft-body inside vertex last, as build_model needs."""
    inside = np.zeros(n, bool)
    inside[np.unique(np.asarray(tets))] = True
    inside[tet_surface(tets)[0].ravel()] = False
    return np.concatenate((np.flatnonzero(~inside), np.flatnonzero(inside)))


def build_model(rest, faces, material: Material, config: PhysicsConfig, *,
                pinned=None, stitches=None, filter_rings=2, face_material=None, vertex_friction=None,
                tets=None, tet_lame=None, tet_density=None, rest_exclusion_radius=0.0) -> Model:
    """face_material: optional per-face arrays {tri_ke, tri_ka, edge_ke, density} (default: the Material scalars);
    vertex_friction: optional per-vertex cloth-body friction (default: material.friction).
    tets: soft bodies, (T,4) vertex ids, with tet_lame (T,2 or 2: mu, lambda) and tet_density (T or scalar); the
    soft-body inside vertices must come last (surface_first). rest_exclusion_radius: soft-body surface pairs this
    close at rest never collide (nedo SurfaceDetector)."""
    rest = np.asarray(rest, np.float32)
    faces = np.asarray(faces, np.int64).reshape(-1, 3)
    n_cloth = len(faces)
    if tets is not None:
        tets = np.asarray(tets, np.int64)
        corners = rest[tets].astype(np.float64)
        dm3 = np.swapaxes(corners[:, 1:] - corners[:, :1], 1, 2)
        tet_volume = np.linalg.det(dm3) / 6.0
        if (tet_volume <= 0).any():
            raise ValueError("rest tetrahedra must have positive volume")
        boundary, _ = tet_surface(tets)
        inside = np.zeros(len(rest), bool)
        inside[np.unique(tets)] = True
        inside[boundary.ravel()] = False
        n_surface = int((~inside).sum())
        if inside[:n_surface].any():
            raise ValueError("soft-body inside vertices must come after all other vertices (surface_first)")
        faces = np.concatenate((faces, boundary))
    tri = rest[faces[:n_cloth]].astype(np.float64)
    first, second = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    cross = np.cross(first, second)
    area = 0.5 * np.linalg.norm(cross, axis=-1)
    if (area <= 1e-12).any():
        raise ValueError("rest triangles must have positive area (remove degenerate faces)")

    def normalize(v):
        return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)

    b0 = normalize(first)
    b1 = normalize(np.cross(normalize(cross), b0))
    dm_inverse = np.linalg.inv(np.stack((b0, b1), -2) @ np.stack((first, second), -1))
    fm = {k: np.broadcast_to(np.asarray((face_material or {}).get(k, getattr(material, k)), np.float64), area.shape)
          for k in ("tri_ke", "tri_ka", "edge_ke", "density")}
    vertex_mass = np.bincount(faces[:n_cloth].ravel(), np.repeat(area * fm["density"] / 3, 3),
                              minlength=len(rest)).astype(np.float64)  # (no cloth faces: an int array)
    if tets is not None:  # soft-body surface faces: no cloth stiffness or mass; the tets carry both
        extra = len(faces) - n_cloth
        area = np.concatenate((area, np.zeros(extra)))
        dm_inverse = np.concatenate((dm_inverse, np.broadcast_to(np.eye(2), (extra, 2, 2))))
        fm = {k: np.concatenate((v, np.zeros(extra))) for k, v in fm.items()}
        density = np.broadcast_to(np.asarray(1000.0 if tet_density is None else tet_density, np.float64),
                                  tet_volume.shape)
        vertex_mass += np.bincount(tets.ravel(), np.repeat(tet_volume * density / 4, 4), minlength=len(rest))
    bulk = fm["tri_ka"] + fm["tri_ke"]
    slope = (bulk * (1e-10 - 1) - fm["tri_ke"]) / 2e-10

    if n_cloth:
        edges, face_pairs, shared = mesh_topology(faces[:n_cloth])
    else:
        edges, face_pairs, shared = np.zeros((0, 2), np.int64), np.zeros((0, 2), np.int64), np.zeros((0, 2), np.int64)
    if tets is not None:  # plus the soft-body surface edges (no hinges: a tet surface may be non-manifold)
        side = np.sort(boundary[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1)
        edges = np.unique(np.concatenate((edges, side)), axis=0)  # lexicographic, as mesh_topology
    hinge_faces = faces[face_pairs]  # (H,2,3)
    mask = (hinge_faces != shared[:, None, :1]) & (hinge_faces != shared[:, None, 1:])
    opposite = hinge_faces[mask].reshape(-1, 2)
    hinges = np.concatenate((opposite, shared), 1)
    hinge_length = np.linalg.norm(rest[shared[:, 1]] - rest[shared[:, 0]], axis=-1)
    hinge_ke = fm["edge_ke"][face_pairs].mean(1) if len(face_pairs) else np.zeros(0)

    if stitches is not None and len(stitches[0]):
        vt, ee = stitch_contact_filter_keys(faces, edges, len(rest), filter_rings, *stitches)
    else:
        vt, ee = contact_filter_keys(faces, edges, len(rest), filter_rings)
    model = Model(
        rest=rest,
        faces=faces.astype(np.int32),
        edges=edges.astype(np.int32),
        hinges=hinges.astype(np.int32),
        bending_weight=(hinge_ke * hinge_length).astype(np.float32),
        dm_inverse=dm_inverse.astype(np.float32),
        face_area=area.astype(np.float32),
        vertex_mass=vertex_mass.astype(np.float32),
        face_stiffness=np.stack((fm["tri_ke"], bulk, slope), 1).astype(np.float32),
        vertex_friction=np.broadcast_to(np.asarray(material.friction if vertex_friction is None else vertex_friction,
                                                   np.float32), (len(rest),)).copy(),
        rest_edge_length=np.linalg.norm(rest[edges[:, 1]] - rest[edges[:, 0]], axis=-1).astype(np.float32),
        pinned=np.zeros(len(rest), bool) if pinned is None else np.asarray(pinned, bool).copy(),
        vt_filter=vt,
        ee_filter=ee,
        material=material,
        config=config,
        bending_rest=np.zeros(len(hinges), np.float32),
    )
    if tets is not None:
        lame = np.broadcast_to(np.asarray((1.0, 1.0) if tet_lame is None else tet_lame, np.float64), (len(tets), 2))
        if (lame <= 0).any():
            raise ValueError("soft-body Lame parameters must be positive")
        tet_edges = np.sort(tets[:, [0, 1, 0, 2, 0, 3, 1, 2, 1, 3, 2, 3]].reshape(-1, 2), 1)
        model.tets = tets.astype(np.int32)
        model.tet_dm_inverse = np.linalg.inv(dm3).astype(np.float32)
        model.tet_volume = tet_volume.astype(np.float32)
        model.tet_lame = lame.astype(np.float32)
        model.graph_edges = np.unique(np.concatenate((edges, tet_edges)), axis=0).astype(np.int32)
        model.n_surface = n_surface
        model.n_cloth_faces = n_cloth
        if rest_exclusion_radius > 0:
            _exclude_rest_pairs(model, n_cloth, rest_exclusion_radius)
    return model


def _exclude_rest_pairs(model, n_cloth, radius, edge_eps=1e-5):
    """Soft-body surface pairs closer than `radius` at rest join the contact filters (nedo SurfaceDetector)."""
    from .cpu import detect
    soft_vertex = np.zeros(len(model.rest), bool)
    soft_vertex[model.tets.ravel()] = True
    pairs = detect(model.rest, model, radius, edge_eps)
    nf, ne = len(model.faces), len(model.edges)
    vt = soft_vertex[pairs.vt_v] & (pairs.vt_f >= n_cloth)
    soft_edge = soft_vertex[model.edges[:, 0]]
    ee = soft_edge[pairs.ee_a] & soft_edge[pairs.ee_b]
    a, b = pairs.ee_a[ee].astype(np.int64), pairs.ee_b[ee].astype(np.int64)
    model.vt_filter = np.union1d(model.vt_filter, pairs.vt_v[vt].astype(np.int64) * nf + pairs.vt_f[vt])
    model.ee_filter = np.union1d(model.ee_filter, np.concatenate((a * ne + b, b * ne + a)))
