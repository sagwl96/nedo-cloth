"""Tearing and plasticity (add-on extension, not in nedo). Once per frame the cloth's current shape changes its
rest state, in place on the Model; the solver then uploads it (update_model).

- Tearing: a face whose largest principal stretch passes its tear ratio loses its stiffness and collapses to a
  point (so it no longer collides); bending hinges on it stop, and edges in no live face collapse too. Checked
  every step. A rip grows from its tips: of the faces next to a tear that are over the ratio, the most stretched
  ones break (the tips, where the stress gathers); with none, only the most stretched face starts a new rip
  (else a uniform stretch would shred the whole cloth at once).
- Plasticity: stretch past the yield moves the rest shape toward the current one (along the principal
  directions), and bending past the bend yield moves the rest angle, by `rate` of the excess per frame.
"""
import numpy as np

from .model import mesh_topology

F32 = np.float32


def hinge_angles(x, hinges):
    """Signed dihedral angle of each hinge (opposite0, opposite1, edge0, edge1), as geometry.bending."""
    x0, x1, x2, x3 = (x[hinges[:, i]] for i in range(4))
    n1, n2 = np.cross(x2 - x0, x3 - x0), np.cross(x3 - x1, x2 - x1)
    n1 /= np.maximum(np.linalg.norm(n1, axis=1, keepdims=True), 1e-12)
    n2 /= np.maximum(np.linalg.norm(n2, axis=1, keepdims=True), 1e-12)
    tg = x3 - x2
    tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-12)
    return np.arctan2((tg * np.cross(n1, n2)).sum(1), (n1 * n2).sum(1))


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Damage:
    def __init__(self, model, tear, stretch_yield, bend_yield, rate):
        """Per-face arrays (or scalars): tear ratio (0: never tears), stretch yield (0: no stretch plasticity),
        bend yield in radians (0: no bend plasticity), rate: fraction of the excess taken per frame."""
        self.m = m = model
        nf = len(m.faces)
        self.tear, self.stretch_yield, self.bend_yield, self.rate = (
            np.broadcast_to(np.asarray(a, np.float64), (nf,)).copy() for a in (tear, stretch_yield, bend_yield, rate))
        self.faces0, self.edges0 = m.faces.copy(), m.edges.copy()
        n = len(m.rest)
        cloth = m.faces[:m.n_cloth_faces]  # soft-body surface faces never tear (their tear ratio is 0)
        edges, face_pairs, _ = mesh_topology(cloth)  # the order build_model made the hinges in
        known = np.isin(edges[:, 0] * n + edges[:, 1], m.edges[:, 0].astype(np.int64) * n + m.edges[:, 1])
        if len(face_pairs) != len(m.hinges) or not known.all():
            raise ValueError("model topology does not match its faces")
        self.hinge_faces = face_pairs
        f = m.faces.astype(np.int64)
        side = np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        self.face_edges = np.searchsorted(edges[:, 0] * n + edges[:, 1], side[:, 0] * n + side[:, 1]).reshape(-1, 3)
        self.torn = np.zeros(nf, bool)
        self.tear_frame = np.full(nf, -1, np.int32)
        self.area0 = float(m.face_area.sum())

    def stretches(self, x):
        """Principal stretches (F,2, ascending) and directions (F,2,2) in each face's rest frame."""
        f = self.faces0
        ds = np.stack((x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]]), -1)  # (F,3,2)
        defo = ds @ self.m.dm_inverse.astype(np.float64)
        lam2, vec = np.linalg.eigh(np.swapaxes(defo, 1, 2) @ defo)
        return np.sqrt(np.maximum(lam2, 0)), vec

    @property
    def tears(self):
        return bool((self.tear > 0).any())

    def update(self, x, frame, plastic=True):
        """Tears (and with `plastic`, this frame's plastic flow); True if the model changed."""
        x = np.asarray(x, np.float64)
        lam, vec = self.stretches(x)
        changed = self._tear(lam, frame) if self.tears else False
        return (self._flow(x, lam, vec) if plastic else False) or changed

    def _tear(self, lam, frame):
        over = ~self.torn & (self.tear > 0) & (lam[:, 1] > self.tear)
        if not over.any():
            return False
        r = np.where(over, lam[:, 1] / np.where(over, self.tear, 1.0), -np.inf)
        tip = over & self.near_tear()
        if tip.any():
            new = tip & (r >= 0.98 * r[tip].max())
        else:  # start one rip, at the face most over its ratio
            new = np.zeros_like(over)
            new[np.argmax(r)] = True
        self.torn |= new
        self.tear_frame[new] = frame
        self._collapse()
        return True

    def _flow(self, x, lam, vec):
        m, changed = self.m, False
        y = self.stretch_yield
        flow = ~self.torn & (y > 0)
        if flow.any():
            lo, hi = 1 - y[flow, None], 1 + y[flow, None]
            target = np.clip(lam[flow], lo, hi)
            over = np.abs(lam[flow] - target).max(1) > 1e-7
            if over.any():
                ids = np.flatnonzero(flow)[over]
                s = (lam[ids] / target[over]) ** self.rate[ids, None]  # rest grows by s along each direction
                v = vec[ids]
                s_inv = v @ (v.transpose(0, 2, 1) / s[:, :, None])  # V diag(1/s) V^T
                m.dm_inverse[ids] = (m.dm_inverse[ids].astype(np.float64) @ s_inv).astype(F32)
                m.face_area[ids] = (m.face_area[ids] * s.prod(1)).astype(F32)
                changed = True
        hy = self.bend_yield[self.hinge_faces].mean(1)
        bend = (hy > 0) & (m.bending_weight > 0)
        if bend.any():
            d = wrap(hinge_angles(x, m.hinges.astype(np.int64))[bend] - m.bending_rest[bend])
            excess = d - np.clip(d, -hy[bend], hy[bend])
            if (np.abs(excess) > 1e-7).any():
                rate = self.rate[self.hinge_faces[bend]].mean(1)
                m.bending_rest[bend] = wrap(m.bending_rest[bend] + rate * excess).astype(F32)
                changed = True
        return changed

    def near_tear(self):
        """Faces that share a vertex with a torn face."""
        near = np.zeros(len(self.m.rest), bool)
        near[self.faces0[self.torn].ravel()] = True
        return near[self.faces0].any(1)

    def _collapse(self):
        """Torn faces: no stiffness, collapsed to their first vertex; their hinges and lone edges stop too."""
        m, t = self.m, self.torn
        m.face_stiffness[t] = 0
        m.faces[t] = self.faces0[t][:, :1]
        m.bending_weight[t[self.hinge_faces].any(1)] = 0
        live = np.bincount(self.face_edges[~t].ravel(), minlength=len(self.edges0)) > 0
        m.edges[~live] = self.edges0[~live][:, :1]

    def stats(self):
        m = self.m
        return {"torn_faces": int(self.torn.sum()), "rest_area_ratio": float(m.face_area.sum()) / self.area0,
                "mean_abs_rest_angle": float(np.abs(m.bending_rest).mean()) if len(m.bending_rest) else 0.0}


def _selftest():
    from .config import Material, PhysicsConfig
    from .model import build_model
    n = 6
    u = np.linspace(0, 0.5, n)
    rest = np.array([(a, 0, b) for a in u for b in u], F32)
    q = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    faces = np.concatenate((np.stack((q, q + n, q + n + 1), 1), np.stack((q, q + n + 1, q + 1), 1)))
    m = build_model(rest, faces, Material(), PhysicsConfig())
    d = Damage(m, tear=1.5, stretch_yield=0.0, bend_yield=0.0, rate=1.0)
    assert not d.update(rest, 0), "at rest: no change"
    x = rest.copy()
    x[rest[:, 0] > 0.25, 0] += 0.3  # the gap between columns 2 and 3 stretches 0.1 -> 0.4 m
    frame = 3
    while d.update(x, frame):  # the rip starts at one face and grows along the over-stretched band
        frame += 1
    assert d.torn.sum() == 2 * (n - 1) and frame > 4, (d.torn.sum(), frame)
    assert (d.tear_frame[d.torn] >= 3).all() and (m.face_stiffness[d.torn] == 0).all()
    assert (m.faces[d.torn] == m.faces[d.torn][:, :1]).all(), "torn faces collapse to a point"
    assert (m.bending_weight[d.torn[d.hinge_faces].any(1)] == 0).all()
    lone = (m.edges[:, 0] == m.edges[:, 1]).sum()
    assert lone == 2 * n - 1, f"{lone} edges inside the torn band collapse (diagonals and cross edges)"
    # plasticity: a uniform 30% stretch along x, yield 10%, rate 1: the rest takes the excess at once
    m = build_model(rest, faces, Material(), PhysicsConfig())
    d = Damage(m, tear=0.0, stretch_yield=0.1, bend_yield=0.0, rate=1.0)
    x = rest * np.array([1.3, 1, 1], F32)
    assert d.update(x, 1)
    lam, _ = d.stretches(x.astype(np.float64))
    assert np.allclose(lam[:, 1], 1.1, atol=1e-4) and np.allclose(lam[:, 0], 1.0, atol=1e-4), lam[:3]
    assert abs(d.stats()["rest_area_ratio"] - 1.3 / 1.1) < 1e-3, d.stats()
    # bending: fold the sheet 90 degrees along x = 0.2; bend yield 0.2 rad, rate 0.5
    m = build_model(rest, faces, Material(), PhysicsConfig())
    d = Damage(m, tear=0.0, stretch_yield=0.0, bend_yield=0.2, rate=0.5)
    x = rest.copy()
    side = rest[:, 0] > 0.2 + 1e-6
    x[side, 1] = rest[side, 0] - 0.2
    x[side, 0] = 0.2
    a = np.abs(hinge_angles(x.astype(np.float64), m.hinges.astype(np.int64)))
    fold = a > 1.0
    assert d.update(x, 1) and fold.sum() == n - 1
    want = 0.5 * (np.pi / 2 - 0.2)
    assert np.allclose(np.abs(m.bending_rest[fold]), want, atol=1e-4) and (m.bending_rest[~fold] == 0).all()
    m = build_model(rest, faces, Material(), PhysicsConfig())
    d = Damage(m, tear=1.2, stretch_yield=0.0, bend_yield=0.0, rate=1.0)
    x = rest * np.array([1.5, 1, 1], F32)
    assert d.update(x, 1) and d.torn.sum() == 1, f"a uniform stretch starts one rip: {d.torn.sum()} faces"
    first = d.torn.copy()
    assert d.update(x, 2) and d.torn.sum() > first.sum() and (d.torn[first]).all()
    grown = d.torn & ~first
    assert (d.near_tear() | d.torn)[grown].all()
    print("damage selftest ok")


if __name__ == "__main__":
    _selftest()
