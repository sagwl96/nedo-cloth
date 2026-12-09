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


def build_model(rest, faces, material: Material, config: PhysicsConfig, *,
                pinned=None, stitches=None, filter_rings=2, face_material=None, vertex_friction=None) -> Model:
    """face_material: optional per-face arrays {tri_ke, tri_ka, edge_ke, density} (default: the Material scalars);
    vertex_friction: optional per-vertex cloth-body friction (default: material.friction)."""
    rest = np.asarray(rest, np.float32)
    faces = np.asarray(faces, np.int64)
    tri = rest[faces].astype(np.float64)
    first, second = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    cross = np.cross(first, second)
    area = 0.5 * np.linalg.norm(cross, axis=-1)
    if (area <= 1e-12).any():
        raise ValueError("rest triangles must have positive area (remove degenerate faces)")

    def normalize(v):
        return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)

    b0 = normalize(first)
    b1 = normalize(np.cross(normalize(cross), b0))
    dm = np.stack((b0, b1), -2) @ np.stack((first, second), -1)
    fm = {k: np.broadcast_to(np.asarray((face_material or {}).get(k, getattr(material, k)), np.float64), area.shape)
          for k in ("tri_ke", "tri_ka", "edge_ke", "density")}
    vertex_mass = np.bincount(faces.ravel(), np.repeat(area * fm["density"] / 3, 3), minlength=len(rest))
    bulk = fm["tri_ka"] + fm["tri_ke"]
    slope = (bulk * (1e-10 - 1) - fm["tri_ke"]) / 2e-10

    edges, face_pairs, shared = mesh_topology(faces)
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
    return Model(
        rest=rest,
        faces=faces.astype(np.int32),
        edges=edges.astype(np.int32),
        hinges=hinges.astype(np.int32),
        bending_weight=(hinge_ke * hinge_length).astype(np.float32),
        dm_inverse=np.linalg.inv(dm).astype(np.float32),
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
    )
