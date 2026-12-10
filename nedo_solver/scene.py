"""Scenes: nedo's garment.npz/body.npz folders plus the procedural test scenes (port of nedo/scene.py)."""
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np


def place_panels(rest, initial, components):
    """Rigidly align each rest panel to its initial 3D placement via Kabsch SVD."""
    result = np.empty_like(rest)
    for component in np.unique(components):
        ids = np.flatnonzero(components == component)
        source, target = rest[ids], initial[ids]
        centered = source - source.mean(0)
        left, _, right = np.linalg.svd(centered.T @ (target - target.mean(0)))
        rotation = right.T @ left.T
        if np.linalg.det(rotation) < 0:
            right[-1] *= -1
            rotation = right.T @ left.T
        result[ids] = centered @ rotation.T + target.mean(0)
    return result


def attachment_targets(body, ids, bary, offsets):
    tri = body[ids]
    first = tri[:, 1] - tri[:, 0]
    first /= np.linalg.norm(first, axis=-1, keepdims=True)
    normal = np.cross(first, tri[:, 2] - tri[:, 0])
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    basis = np.stack((first, np.cross(normal, first), normal), -1)
    return (tri * bary[..., None]).sum(1) + (basis @ offsets[..., None])[..., 0]


@dataclass
class Scene:
    rest: np.ndarray
    faces: np.ndarray
    positions: np.ndarray
    velocity: np.ndarray
    components: np.ndarray
    body_faces: np.ndarray
    times: np.ndarray
    stitch_indices: np.ndarray = field(default_factory=lambda: np.empty((0, 3), np.int64))
    stitch_ratios: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))
    attachment_ids: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    attachment_body_ids: np.ndarray = field(default_factory=lambda: np.empty((0, 3), np.int64))
    attachment_barycentric: np.ndarray = field(default_factory=lambda: np.empty((0, 3), np.float32))
    attachment_offsets: np.ndarray = field(default_factory=lambda: np.empty((0, 3), np.float32))
    bodies: np.ndarray | None = None
    body_faces_without_hands: np.ndarray | None = None
    pin_mask: np.ndarray | None = None
    face_material: dict | None = None        # add-on extension: per-face tri_ke / tri_ka / edge_ke / density
    vertex_friction: np.ndarray | None = None  # add-on extension: per-vertex cloth-body friction
    wind_frames: np.ndarray | None = None  # add-on extension: wind velocity, one row per body timestamp
    soft_pin_ids: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))  # add-on: spring pins
    soft_pin_frames: np.ndarray | None = None  # their targets, one row per body timestamp
    damage: dict | None = None  # add-on extension: per-face tear ratio, plastic yields and rate (damage.Damage)
    tets: np.ndarray | None = None  # soft bodies: (T,4) vertex ids; their inside vertices last (model.surface_first)
    tet_lame: np.ndarray | None = None  # (T,2) mu, lambda
    tet_density: np.ndarray | None = None  # (T,)
    vertex_order: np.ndarray | None = None  # solver vertex -> input vertex, when the scene reordered them
    prescribe_before_step: bool = False
    body_fn: Callable | None = None
    pins_fn: Callable | None = None

    @classmethod
    def from_dir(cls, path):
        path = Path(path)
        with np.load(path / "garment.npz") as g, np.load(path / "body.npz") as b:
            f32 = lambda a: np.ascontiguousarray(a, np.float32)  # noqa: E731
            positions = f32(g["cloth_positions"])
            components = g["component_id"]
            stitches = g["stitch_indices"].astype(np.int64) if "stitch_indices" in g else np.empty((0, 3), np.int64)
            rest = f32(g["rest"])
            ratios = np.empty(0, np.float32)
            if stitches.size:
                rest = f32(place_panels(rest.astype(np.float64), positions.astype(np.float64), components))
                ratios = f32(g["stitch_ratio"])
            scene = cls(
                rest=rest, faces=g["triangles"].astype(np.int64), positions=positions,
                velocity=f32(g["cloth_velocities"]), components=components,
                body_faces=b["body_triangles"].astype(np.int64), times=np.array(b["timestamps"], np.float64),
                stitch_indices=stitches, stitch_ratios=ratios, bodies=f32(b["vertices"]),
                body_faces_without_hands=(b["body_triangles_without_hands"].astype(np.int64)
                                          if "body_triangles_without_hands" in b else None),
            )
            if "cloth_vertex_ids" in g:
                scene.attachment_ids = g["cloth_vertex_ids"].astype(np.int64)
                scene.attachment_body_ids = g["body_vertex_ids"].astype(np.int64)
                scene.attachment_barycentric = f32(g["barycentric"])
                scene.attachment_offsets = f32(g["local_offset"])
            if "pin_mask" in g and g["pin_mask"].any():
                # Blender add-on extension: pins hold their start position, or follow pin_positions
                # (one row per body timestamp, linear in between).
                scene.pin_mask = g["pin_mask"].astype(bool)
                if "pin_positions" in g:
                    frames = f32(g["pin_positions"])
                    scene.pins_fn = lambda t: scene.interpolate(frames, t)
                else:
                    targets = positions[scene.pin_mask].copy()
                    scene.pins_fn = lambda _t: targets
            names = {"face_tri_ke": "tri_ke", "face_tri_ka": "tri_ka", "face_edge_ke": "edge_ke", "face_density": "density"}
            if any(k in g for k in names):
                scene.face_material = {v: g[k].astype(np.float64) for k, v in names.items() if k in g}
            if "vertex_friction" in g:
                scene.vertex_friction = f32(g["vertex_friction"])
            if "soft_pin_ids" in g:
                scene.soft_pin_ids = g["soft_pin_ids"].astype(np.int64)
                scene.soft_pin_frames = f32(g["soft_pin_positions"])
            keys = {"face_tear_ratio": "tear", "face_plastic_yield": "stretch_yield",
                    "face_plastic_bend": "bend_yield", "face_plastic_rate": "rate"}
            if all(k in g for k in keys) and any(g[k].any() for k in keys if k != "face_plastic_rate"):
                scene.damage = {v: g[k].astype(np.float64) for k, v in keys.items()}
            if "wind_velocity" in g and np.abs(g["wind_velocity"]).max() > 0:
                scene.wind_frames = f32(g["wind_velocity"])
            if "tets" in g and len(g["tets"]):  # add-on soft bodies (vertices already surface first)
                scene.tets = g["tets"].astype(np.int64)
                scene.tet_lame = g["tet_lame"].astype(np.float64)
                scene.tet_density = g["tet_density"].astype(np.float64)
        return scene

    def interpolate(self, frames, time):
        """Value of per-timestamp `frames` at solver time `time` (same timing as body_at)."""
        if len(frames) == 1:
            return frames[0]
        time = self.times[0] + time
        last = min(len(self.times), len(frames)) - 2  # hold_seconds adds a time with no pin frame: hold the last
        index = min(max(int(np.searchsorted(self.times, time, side="right")) - 1, 0), last)
        span = float(self.times[index + 1] - self.times[index])
        fraction = 0.0 if span <= 0.0 else min(max(float(time - self.times[index]) / span, 0.0), 1.0)
        a, b = frames[index], frames[index + 1]
        return (a + np.float32(fraction) * (b - a)).astype(np.float32)

    def body_at(self, time):
        if self.body_fn is not None:
            return self.body_fn(time)
        return self.interpolate(self.bodies, time)

    def wind_at(self, time):
        return None if self.wind_frames is None else self.interpolate(self.wind_frames, time)

    def pins_at(self, time):
        return None if self.pins_fn is None else self.pins_fn(time)

    def attach_ids(self):
        """Vertices on attachment springs: the body attachments, then the soft pins."""
        return np.concatenate((self.attachment_ids, self.soft_pin_ids))

    def attach_targets(self, body, time):
        parts = [self.targets(body)] if len(self.attachment_ids) else []
        if len(self.soft_pin_ids):
            parts.append(self.interpolate(self.soft_pin_frames, time))
        return np.concatenate(parts).astype(np.float32)

    def targets(self, body):
        return attachment_targets(body, self.attachment_body_ids, self.attachment_barycentric,
                                  self.attachment_offsets).astype(np.float32)


def cloth_sphere_scene(s: dict) -> Scene:
    import trimesh  # test scene only: needs the exact icosphere/box vertex order of nedo

    n, side, radius = s["resolution"], s["side"], s["sphere_radius"]
    u = np.linspace(-side / 2, side / 2, n)
    x, z = np.meshgrid(u, u, indexing="ij")
    base = np.stack((x, np.full_like(x, 2 * radius + s["height"]), z), -1).reshape(-1, 3)
    layers = []
    for i in range(s["layers"]):
        a = math.radians(i * s.get("layer_rotation_step_degrees", 0.0))
        c, si = math.cos(a), math.sin(a)
        layers.append(base @ np.array([[c, 0, si], [0, 1, 0], [-si, 0, c]]).T + [0, i * s["layer_gap"], 0])
    rest = np.concatenate(layers).astype(np.float32)
    a = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    b = a + n
    tri = np.stack((np.stack((a, b + 1, b), 1), np.stack((a, a + 1, b + 1), 1)), 1).reshape(-1, 3)
    faces = np.concatenate([tri + i * n * n for i in range(s["layers"])])
    sphere = trimesh.creation.icosphere(subdivisions=s["sphere_subdivisions"], radius=radius)
    ground = trimesh.creation.box(extents=[s["ground_side"], s["ground_thickness"], s["ground_side"]])
    for _ in range(3):
        ground = ground.subdivide()
    ground.apply_translation([0, -s["ground_thickness"] / 2, 0])
    sv, gv = sphere.vertices.astype(np.float32), ground.vertices.astype(np.float32)
    body_faces = np.concatenate((sphere.faces, ground.faces + len(sv)))
    offset = np.array([0, radius, 0], np.float32)

    def body_at(t):
        fr = np.clip((t - s["settle_seconds"]) / s["rotation_seconds"], 0.0, 1.0)
        ang = 2 * math.pi * (6 * fr**5 - 15 * fr**4 + 10 * fr**3)
        c, si = math.cos(ang), math.sin(ang)
        rot = np.array([[c, 0, si], [0, 1, 0], [-si, 0, c]], np.float32)
        return np.concatenate((sv @ rot.T + offset, gv)).astype(np.float32)

    duration = s["settle_seconds"] + s["rotation_seconds"] + s["hold_seconds"]
    return Scene(rest=rest, faces=faces, positions=rest.copy(), velocity=np.zeros_like(rest),
                 components=np.repeat(np.arange(s["layers"]), n * n), body_faces=body_faces,
                 times=np.array([0.0, duration]), body_fn=body_at)


def twist_scene(plan: dict, directory: Path, dt: float) -> Scene:
    s = plan["scene"]
    cloth = Scene.from_dir(directory / plan["sequence"])
    y = cloth.rest[:, 1]
    mask = np.isclose(y, y.min()) | np.isclose(y, y.max())
    initial = cloth.rest[mask].copy()
    steps = round(2 * math.pi * s["turns_per_side"] / s["angular_velocity"] / dt) + 1

    def pins_at(t):
        elapsed = min(max(0.0, t - dt), (steps - 1) * dt)
        angle = np.sign(initial[:, 1]) * np.float32(elapsed * s["angular_velocity"])
        target = initial.copy()
        target[:, 0] = initial[:, 0] * np.cos(angle) + initial[:, 2] * np.sin(angle)
        target[:, 2] = -initial[:, 0] * np.sin(angle) + initial[:, 2] * np.cos(angle)
        return target

    cloth.times = np.array([0.0, steps * dt])
    cloth.pin_mask, cloth.pins_fn, cloth.prescribe_before_step = mask, pins_at, True
    return cloth


def squishy_ball_scene(plan: dict, directory: Path) -> Scene:
    """nedo examples/scenes.py _squishy_ball_scene: a soft tet ball dropped on a ground box."""
    import trimesh  # test scene only: needs the exact box vertex order of nedo
    from .config import TetMaterial, _known
    from .model import surface_first

    s = plan["scene"]
    with np.load((directory / plan["sequence"]).resolve()) as mesh:
        vertices = mesh["vertices"].astype(np.float64)
        tets = mesh["tets"].astype(np.int64)
    center = (vertices.min(0) + vertices.max(0)) / 2
    vertices = (vertices - center) * (s["diameter"] / np.ptp(vertices, axis=0).max())
    for axis, degrees in enumerate(s.get("tilt_degrees", [0.0, 0.0, 0.0])):
        rot = trimesh.transformations.rotation_matrix(math.radians(degrees), np.eye(3)[axis])[:3, :3]
        vertices = vertices @ rot.T
    vertices[:, 1] += s["drop_height"] - vertices[:, 1].min()
    order = surface_first(len(vertices), tets)  # new -> old
    new = np.empty_like(order)
    new[order] = np.arange(len(order))
    rest = vertices[order].astype(np.float32)
    ground = trimesh.creation.box(extents=[s["ground_side"], s["ground_thickness"], s["ground_side"]])
    ground.apply_translation([0, -s["ground_thickness"] / 2, 0])
    ground_vertices = ground.vertices.astype(np.float32)
    material = TetMaterial(**_known(TetMaterial, plan.get("material")))
    return Scene(rest=rest, faces=np.empty((0, 3), np.int64), positions=rest.copy(), velocity=np.zeros_like(rest),
                 components=np.zeros(len(rest), np.int64), body_faces=ground.faces.astype(np.int64),
                 times=np.array([0.0, s["duration"]]), body_fn=lambda _t: ground_vertices, tets=new[tets],
                 tet_lame=np.broadcast_to(material.lame, (len(tets), 2)).copy(),
                 tet_density=np.full(len(tets), material.density), vertex_order=order)


def generated_scene(plan: dict, directory: Path, dt: float) -> Scene:
    kind = plan["scene"]["type"]
    if kind == "cloth_sphere":
        return cloth_sphere_scene(plan["scene"])
    if kind == "twist":
        return twist_scene(plan, directory, dt)
    if kind == "squishy_ball":
        return squishy_ball_scene(plan, directory)
    raise ValueError(f"scene type {kind!r} is not ported (cloth_sphere, twist, squishy_ball)")
