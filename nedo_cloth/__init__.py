"""NeDO Cloth: simulate a Blender mesh as cloth with the Neural Deformable Optimizer.

The add-on writes the cloth and its colliders in nedo's own scene format
(garment.npz / body.npz / plan.yaml), runs a solver and plays the result back with a Mesh Cache
(PC2) modifier. Solvers: the bundled portable port (CUDA through Warp on NVIDIA GPUs, WebGPU on any
GPU: Vulkan / Metal / D3D12, or NumPy on the CPU), or the original CUDA nedo (locally or on an SSH host).
"""
import json
import os
import shlex
import shutil
import struct
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import bpy
import numpy as np

RUNNER = Path(__file__).with_name("nedo_run.py")
ADDON_DIR = Path(__file__).parent
CACHE_MOD = "NeDO Cache"
PORT_DEVICE = {"AUTO": "auto", "NVIDIA": "cuda", "WEBGPU": "webgpu", "CPU": "cpu"}  # add-on -> nedo_solver.infer
DEVICE_STATUS = {}  # last "Check devices" result: {"cuda" | "webgpu" | "cpu": [works, detail]}


# Blender is Z-up; nedo pulls gravity along -Y.
def to_nedo(v):
    return np.stack((v[:, 0], v[:, 2], -v[:, 1]), axis=1)


def from_nedo(v):
    return np.stack((v[..., 0], -v[..., 2], v[..., 1]), axis=-1)


class NEDO_Preferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    repo: bpy.props.StringProperty(
        name="nedo repo", default="~/nedo",
        description="Path to the cloned nedo repo (on the SSH host if one is set)")
    python: bpy.props.StringProperty(
        name="Python", default="~/nedo/.venv/bin/python",
        description="Python of the nedo environment (on the SSH host if one is set)")
    weights: bpy.props.StringProperty(
        name="Checkpoint", default="checkpoints/2026-12-05.pt",
        description="Checkpoint path, relative to the repo or absolute")
    ssh_host: bpy.props.StringProperty(
        name="SSH host", default="",
        description="CUDA device only: run nedo on this host (key login, rsync on both ends). Empty = this machine")

    def draw(self, context):
        self.layout.label(text="Used only by Device = nedo repo (CUDA). The other devices need no setup.")
        for name in ("ssh_host", "repo", "python", "weights"):
            self.layout.prop(self, name)


# Material presets: values of nedo's own example configs (the range the model was trained on).
PRESETS = {
    "DEFAULT": ("Default", "nedo's default cloth", 0.2, 10.0, 20.0, 0.001, 0.6),
    "LIGHT": ("Light and soft", "Thin, light cloth with small folds, like silk or a T-shirt", 0.2, 12.0, 20.0, 0.0003, 0.3),
    "DRESS": ("Dress", "Medium cloth that flows and grips, like a cotton dress", 0.25, 12.0, 22.0, 0.0015, 0.8),
    "HEAVY": ("Heavy", "Heavy cloth with large, round folds, like denim or a blanket", 0.4, 20.0, 40.0, 0.003, 0.6),
    "STIFF": ("Stiff", "Thick, stiff material that bends little, like leather or felt", 0.4, 50.0, 50.0, 0.005, 0.2),
}
MATERIAL_KEYS = ("density", "stretch", "shear", "bend", "friction")


def _apply_preset(self, _context):
    if self.preset in PRESETS:
        for key, value in zip(MATERIAL_KEYS, PRESETS[self.preset][2:]):
            self[key] = value  # an ID-property write: does not call _to_custom


def _to_custom(self, _context):
    self["preset"] = len(PRESETS)  # index of CUSTOM; an ID-property write does not call _apply_preset


def _float(name, default, description, **kw):
    return bpy.props.FloatProperty(name=name, default=default, description=description, update=_to_custom, **kw)


class NEDO_ObjectSettings(bpy.types.PropertyGroup):
    """Settings of one cloth object (each selected cloth object has its own)."""
    preset: bpy.props.EnumProperty(
        name="Material", update=_apply_preset, default="DEFAULT",
        description="Start from a material. Changing a value below sets this to Custom",
        items=[(k, v[0], v[1]) for k, v in PRESETS.items()] + [("CUSTOM", "Custom", "Your own values")])
    density: _float("Density", 0.2, "Mass per area in kg/m². Higher: heavier cloth that falls faster on impact and "
                    "pushes harder on colliders. Model range: 0.2 to 0.4", min=0.01, max=5.0, precision=3)
    stretch: _float("Stretch stiffness", 10.0, "Resistance to stretching and shearing. Higher: the cloth stretches "
                    "less. Lower: rubbery. Model range: 10 to 50", min=0.1, max=500.0)
    shear: _float("Area stiffness", 20.0, "Resistance to a change of surface area. Higher: the cloth keeps its "
                  "area (less sagging under its own weight). Model range: 20 to 50", min=0.0, max=500.0)
    bend: _float("Bend stiffness", 0.001, "Resistance to bending. Higher: fewer and larger folds (stiff paper, "
                 "leather). Lower: many small wrinkles (silk). Model range: 0.0003 to 0.005",
                 min=0.0, max=0.1, precision=4, step=0.01)
    friction: _float("Friction", 0.6, "Grip between this cloth and the colliders. 0: slides off; "
                     "1: grips strongly. Model range: 0.2 to 0.8", min=0.0, max=2.0)
    pin_group: bpy.props.StringProperty(
        name="Pin group", description="Vertex group: vertices with weight above 0.5 do not move with the cloth. "
        "Use it to hang a curtain or hold a flag")
    pins_follow: bpy.props.BoolProperty(
        name="Pins follow animation", default=False,
        description="On: pinned vertices follow the object's animation (move, rotate, armature, hooks, shape "
        "keys). Off: pinned vertices stay where they are on the first frame")
    attach_group: bpy.props.StringProperty(
        name="Attach group", description="Vertex group: vertices with weight above 0.5 are glued to the nearest "
        "collider surface on the first frame and then move with it (a waistband on a walking character)")
    rest_shape: bpy.props.StringProperty(
        name="Rest shape", description="Optional shape key with the cloth's natural shape (no stress), for "
        "example the flat sewing pattern. Empty: the shape on the first frame is the rest shape. "
        "A smaller rest shape makes the cloth shrink")
    use_motion: bpy.props.BoolProperty(
        name="Start with object motion", default=False,
        description="On: the cloth starts with the speed the object has on the first frame (a thrown towel). "
        "Off: the cloth starts at rest")


class NEDO_Settings(bpy.types.PropertyGroup):
    """Settings of the whole simulation (one per scene)."""
    device: bpy.props.EnumProperty(
        name="Device",
        items=[("AUTO", "Auto", "The fastest device that works here: NVIDIA CUDA, then WebGPU, then CPU"),
               ("NVIDIA", "NVIDIA CUDA", "Bundled port on NVIDIA GPUs (Linux, Windows) through Warp: fastest. "
                "The first bake compiles the CUDA kernels once (a few minutes)"),
               ("WEBGPU", "WebGPU (any GPU)", "Bundled port: Vulkan, Metal or D3D12 on NVIDIA, AMD, Intel or Apple GPUs"),
               ("CPU", "CPU", "Bundled port on the CPU with NumPy (slow, always works)"),
               ("CUDA", "nedo repo (CUDA)", "Original nedo from its repo, here or over SSH: set it up in the add-on "
                "preferences. Pins that follow animation and different materials per object need a bundled device")],
        default="AUTO")
    colliders: bpy.props.PointerProperty(
        name="Colliders", type=bpy.types.Collection,
        description="Collection of the meshes the cloth hits (a body, a table). They can move and deform, but "
        "their vertex count must stay the same. Closed meshes with outward normals work best")
    ground: bpy.props.BoolProperty(
        name="Ground at Z=0", default=True, description="Add a 10 m floor at height 0 that the cloth lands on")
    substeps: bpy.props.IntProperty(
        name="Substeps", default=10, min=1, max=100,
        description="Solver steps per frame. The model was trained at 300 steps per second: 10 at 30 fps, "
        "12 at 25 fps, 5 at 60 fps. More: slower but steadier for fast motion")
    iterations: bpy.props.IntProperty(
        name="Iterations", default=15, min=1, max=100,
        description="Learned-optimizer passes per step. More: more exact (less stretch and jitter), but slower. "
        "15 to 40 is usual")
    gravity: bpy.props.FloatProperty(
        name="Gravity", default=9.81, min=0.0, max=100.0, unit="ACCELERATION",
        description="Pull down (-Z) in m/s². 9.81 is the Earth. 0: no gravity")
    collider_thickness: bpy.props.FloatProperty(
        name="Collider distance", default=0.002, min=0.0005, max=0.05, unit="LENGTH", precision=4,
        description="Gap the cloth keeps from colliders. Increase it if the cloth goes through a thin or "
        "fast collider. Too large: the cloth floats above the surface")
    self_collision: bpy.props.BoolProperty(
        name="Self collision", default=True,
        description="Cloth hits itself and the other cloth objects. Off: faster, but layers can go through each other")
    self_thickness: bpy.props.FloatProperty(
        name="Self distance", default=0.002, min=0.0005, max=0.05, unit="LENGTH", precision=4,
        description="Gap between cloth layers (self collision)")
    contact_stiffness: bpy.props.FloatProperty(
        name="Contact stiffness", default=1000.0, min=1.0, max=100000.0,
        description="How hard contacts push back. Higher: less sinking into colliders, but less steady. "
        "Keep 1000 unless the cloth sinks in")
    cloth_friction: bpy.props.FloatProperty(
        name="Cloth friction", default=0.6, min=0.0, max=2.0,
        description="Grip between cloth layers (cloth on cloth). The grip on colliders is set per object")
    damping: bpy.props.FloatProperty(
        name="Air damping", default=0.0, min=0.0, max=10.0,
        description="Slows all motion a little each second, like air. 0: none. 1: the speed falls by about "
        "63% per second")
    stitch: bpy.props.FloatProperty(
        name="Stitch stiffness", default=100.0, min=0.0, max=100000.0,
        description="How hard stitches (loose edges in a cloth mesh) pull their two vertices together. 100 closes "
        "a 20 cm seam in a few frames. Higher pulls harder, but with long seams it can make other cloth go "
        "through colliders")
    stitch_close_frames: bpy.props.IntProperty(
        name="Seam closing time", default=0, min=0, max=10000,
        description="Frames for the stitches to pull a seam shut. The gap of each stitch gets smaller at the "
        "same rate in each frame and is closed at the end of this time. 0: the seams close as fast as they "
        "can, in the first frames. Use more frames for a slow, smooth close and for long seams")
    attach_stiffness: bpy.props.FloatProperty(
        name="Attach stiffness", default=1000.0, min=0.0, max=100000.0,
        description="How hard attached vertices are held on the collider surface")
    query_radius: bpy.props.FloatProperty(
        name="Contact search", default=0.02, min=0.005, max=0.2, unit="LENGTH", precision=3,
        description="Advanced: distance in which possible contacts are found. Must be much larger than the "
        "collision distances. Increase it only for very fast cloth")
    cache_dir: bpy.props.StringProperty(
        name="Cache folder", default="//nedo_cache", subtype="DIR_PATH",
        description="Folder for the bake (one subfolder per bake). // is the folder of the .blend file")


def mesh_world(obj, depsgraph):
    """World-space vertices and triangles of the evaluated mesh."""
    eval_obj = obj.evaluated_get(depsgraph)
    mesh = eval_obj.to_mesh()
    try:
        mesh.calc_loop_triangles()
        co = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", co)
        tris = np.empty(len(mesh.loop_triangles) * 3, np.int64)
        mesh.loop_triangles.foreach_get("vertices", tris)
    finally:
        eval_obj.to_mesh_clear()
    co = co.reshape(-1, 3)
    m = np.array(obj.matrix_world, np.float32)
    return co @ m[:3, :3].T + m[:3, 3], tris.reshape(-1, 3)


def ground_mesh(side=10.0, n=16):
    u = np.linspace(-side / 2, side / 2, n + 1)
    x, y = np.meshgrid(u, u, indexing="ij")
    verts = np.stack((x.ravel(), y.ravel(), np.zeros(x.size)), 1).astype(np.float32)
    a = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)[:-1, :-1].ravel()
    b = a + n + 1
    tris = np.concatenate((np.stack((a, b, b + 1), 1), np.stack((a, b + 1, a + 1), 1)))
    return verts, tris


def loose_edges(edges, tris):
    """Edges that are in no face: the stitches (like Blender cloth's sewing springs)."""
    n = int(max(edges.max(initial=0), tris.max(initial=0))) + 1
    key = lambda a, b: np.minimum(a, b) * n + np.maximum(a, b)  # noqa: E731
    face_keys = np.concatenate([key(tris[:, i], tris[:, (i + 1) % 3]) for i in range(3)])
    return edges[~np.isin(key(edges[:, 0], edges[:, 1]), face_keys)]


# Deform-only modifiers keep the vertex count: the cloth is read with these on (and the others off), and
# after a bake they are turned off, because the cache already has their motion.
DEFORM_TYPES = {"ARMATURE", "CAST", "CURVE", "DISPLACE", "HOOK", "LAPLACIANDEFORM", "LATTICE", "MESH_DEFORM",
                "SHRINKWRAP", "SIMPLE_DEFORM", "SMOOTH", "CORRECTIVE_SMOOTH", "LAPLACIANSMOOTH", "SURFACE_DEFORM",
                "WARP", "WAVE", "MESH_CACHE", "MESH_SEQUENCE_CACHE"}
OFF_KEY = "nedo_turned_off"  # object property: names of the modifiers the last bake turned off


@contextmanager
def deform_only(objs):
    """Evaluate cloth objects with their deform modifiers only (the NeDO cache off), so the vertex count and
    order stay the base mesh's. Modifiers that the last bake turned off count as on."""
    saved = []
    for o in objs:
        off = set(o.get(OFF_KEY, []))
        for m in o.modifiers:
            saved.append((m, m.show_viewport))
            m.show_viewport = (m.name != CACHE_MOD and m.type in DEFORM_TYPES and (m.show_viewport or m.name in off))
    try:
        yield
    finally:
        for m, v in saved:
            m.show_viewport = v


def cloth_base(obj):
    """Triangles, stitches (loose edges), local rest shape and vertex-group masks of the base mesh."""
    mesh = obj.data
    mesh.calc_loop_triangles()
    n = len(mesh.vertices)
    tris = np.empty(len(mesh.loop_triangles) * 3, np.int64)
    mesh.loop_triangles.foreach_get("vertices", tris)
    edges = np.empty(len(mesh.edges) * 2, np.int64)
    mesh.edges.foreach_get("vertices", edges)
    tris = tris.reshape(-1, 3)
    if not len(tris):
        raise ValueError(f"Cloth mesh {obj.name!r} has no faces")
    if len(np.unique(tris)) != n:
        raise ValueError(f"Cloth mesh {obj.name!r} has vertices that are in no face: delete them (Select Loose)")
    st = obj.nedo_cloth
    rest = None
    if st.rest_shape:
        keys = mesh.shape_keys.key_blocks if mesh.shape_keys else {}
        if st.rest_shape not in keys:
            raise ValueError(f"{obj.name}: shape key {st.rest_shape!r} not found")
        rest = np.empty(n * 3, np.float32)
        keys[st.rest_shape].data.foreach_get("co", rest)
        rest = rest.reshape(-1, 3)

    def group_mask(name, what):
        mask = np.zeros(n, bool)
        if not name:
            return mask
        group = obj.vertex_groups.get(name)
        if group is None:
            raise ValueError(f"{obj.name}: {what} vertex group {name!r} not found")
        for v in mesh.vertices:
            for g in v.groups:
                if g.group == group.index and g.weight > 0.5:
                    mask[v.index] = True
        return mask

    pin, attach = group_mask(st.pin_group, "pin"), group_mask(st.attach_group, "attach")
    return tris, loose_edges(edges.reshape(-1, 2), tris), rest, pin, attach


def evaluated_world(obj, depsgraph, count):
    v, _ = mesh_world(obj, depsgraph)
    if len(v) != count:
        raise ValueError(f"{obj.name}: a deform modifier changes the vertex count ({count} -> {len(v)})")
    return v


def collider_objects(s):
    return [o for o in (s.colliders.all_objects if s.colliders else []) if o.type == "MESH"]


def cloth_objects(context):
    """Selected meshes (and the active one), minus the colliders."""
    colliders = set(collider_objects(context.scene.nedo))
    objs = [o for o in context.selected_objects if o.type == "MESH"]
    if context.active_object and context.active_object.type == "MESH" and context.active_object not in objs:
        objs.insert(0, context.active_object)
    return [o for o in objs if o not in colliders]


def attachments(points, body, faces):
    """nedo attachments: each point glued to its nearest body triangle (barycentric point + offset in the
    triangle's frame, as nedo's attachment_targets reads them). All arrays in nedo coordinates."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    tree = BVHTree.FromPolygons(body.tolist(), faces.tolist(), all_triangles=True)
    near = [tree.find_nearest(Vector(p)) for p in points]
    if any(hit[2] is None for hit in near):
        raise ValueError("Attach group: no collider surface found")
    tri_index = np.array([hit[2] for hit in near], np.int64)
    tri = faces[tri_index]
    loc = np.array([hit[0] for hit in near], np.float64)
    a, b, c = (body[tri[:, i]].astype(np.float64) for i in range(3))
    v0, v1, v2 = b - a, c - a, loc - a
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    v, w = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
    bary = np.stack((1 - v - w, v, w), 1)
    first = v0 / np.linalg.norm(v0, axis=1, keepdims=True)
    normal = np.cross(first, v1)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    basis = np.stack((first, np.cross(normal, first), normal), -1)  # columns: nedo's local frame
    surface = (body[tri].astype(np.float64) * bary[..., None]).sum(1)
    offset = np.einsum("kij,ki->kj", basis, points - surface)
    return tri_index, bary.astype(np.float32), offset.astype(np.float32)


def write_job(context, objs, job: Path):
    scene = context.scene
    s = scene.nedo
    start, end = scene.frame_start, scene.frame_end
    fps = scene.render.fps / scene.render.fps_base
    if end <= start:
        raise ValueError("The scene frame range must have at least two frames")
    if s.query_radius < 4 * max(s.collider_thickness, s.self_thickness):
        raise ValueError("Contact search must be at least 4 times the collision distances")
    bases = [cloth_base(o) for o in objs]
    warnings = []
    counts = [len(o.data.vertices) for o in objs]

    colliders = collider_objects(s)  # none and no ground is fine: hanging or flying cloth

    # One pass over the frames: colliders, deformed cloth (start shape, motion, moving pins), object matrices.
    frames, faces, cloth_frames, matrices = [], None, [], []
    current = scene.frame_current
    try:
        with deform_only(objs):
            for f in range(start, end + 1):
                scene.frame_set(f)
                depsgraph = context.evaluated_depsgraph_get()
                verts_all, tris_all, offset = [], [], 0
                for o in colliders:
                    v, t = mesh_world(o, depsgraph)
                    verts_all.append(v)
                    tris_all.append(t + offset)
                    offset += len(v)
                if s.ground:
                    v, t = ground_mesh()
                    verts_all.append(v)
                    tris_all.append(t + offset)
                verts = np.concatenate(verts_all) if verts_all else np.zeros((0, 3), np.float32)
                if faces is None:
                    faces = np.concatenate(tris_all) if tris_all else np.zeros((0, 3), np.int64)
                elif len(verts) != len(frames[0]):
                    raise ValueError(f"Collider vertex count changes at frame {f}; nedo needs fixed topology")
                frames.append(to_nedo(verts))
                cloth_frames.append([evaluated_world(o, depsgraph, n) for o, n in zip(objs, counts)])
                matrices.append([np.array(o.matrix_world, np.float32) for o in objs])
    finally:
        scene.frame_set(current)

    # All cloth objects form one nedo garment: one component per object, so they hit each other.
    rest, tris, pins, attach, stitches, comps, offset = [], [], [], [], [], [], 0
    face_mat, vfric = {k: [] for k in ("tri_ke", "tri_ka", "edge_ke", "density")}, []
    for i, (o, (t, loose, rest_local, pin, att)) in enumerate(zip(objs, bases)):
        st = o.nedo_cloth
        m0 = matrices[0][i]
        rest.append(cloth_frames[0][i] if rest_local is None else rest_local @ m0[:3, :3].T + m0[:3, 3])
        tris.append(t + offset)
        stitches.append(loose + offset)
        pins.append(pin)
        attach.append(att)
        comps.append(np.full(counts[i], i, np.int64))
        for k, v in (("tri_ke", st.stretch), ("tri_ka", st.shear), ("edge_ke", st.bend), ("density", st.density)):
            face_mat[k].append(np.full(len(t), v))
        vfric.append(np.full(counts[i], st.friction, np.float32))
        offset += counts[i]
    world = [np.concatenate(fr) for fr in cloth_frames]  # per frame: all cloth vertices, Blender world
    positions = to_nedo(world[0])
    tris, pin, attach, stitches = (np.concatenate(a) for a in (tris, pins, attach, stitches))
    if (pin & attach).any():
        raise ValueError("A vertex is in both the pin and the attach group")
    velocity = np.zeros_like(positions)
    for i, o in enumerate(objs):
        if o.nedo_cloth.use_motion:
            sl = slice(sum(counts[:i]), sum(counts[:i + 1]))
            velocity[sl] = to_nedo((world[1][sl] - world[0][sl]) * fps)

    garment = dict(rest=to_nedo(np.concatenate(rest)), cloth_positions=positions, cloth_velocities=velocity,
                   triangles=tris, component_id=np.concatenate(comps), pin_mask=pin,
                   **{f"face_{k}": np.concatenate(v) for k, v in face_mat.items()},
                   vertex_friction=np.concatenate(vfric))
    if len(stitches):
        # nedo stitch row (i, j, k), ratio r: x_i is pulled to (1 - r) x_j + r x_k; r = 0 welds i to j.
        garment["stitch_indices"] = np.stack((stitches[:, 0], stitches[:, 1], stitches[:, 1]), 1)
        garment["stitch_ratio"] = np.zeros(len(stitches), np.float32)
        longest = float(np.linalg.norm(positions[stitches[:, 0]] - positions[stitches[:, 1]], axis=1).max())
        if longest > 0.05 and s.stitch > 100:
            # NeDO's learned optimizer uses one step size for all vertices: strong pulls over long seams make
            # its steps large everywhere, and other cloth can then jump through colliders (also in nedo itself).
            warnings.append(f"Longest stitch is {longest * 100:.0f} cm with Stitch stiffness {s.stitch:g}: other "
                            "cloth can go through colliders. Use 100 or less, or start the seams closer")
    follow = np.concatenate([np.full(n, o.nedo_cloth.pins_follow) for o, n in zip(objs, counts)])
    if (pin & follow).any():
        garment["pin_positions"] = np.stack([to_nedo(w[pin]) for w in world]).astype(np.float32)
        still = ~follow[pin]  # pins of objects without "follow" hold their first-frame position
        garment["pin_positions"][:, still] = garment["pin_positions"][0, still]
    if attach.any():
        if not len(faces):
            raise ValueError("Attach group: add a collider (or the ground) to attach to")
        ids = np.flatnonzero(attach)
        tri, bary, local = attachments(positions[ids].astype(np.float64), frames[0], faces)
        garment.update(cloth_vertex_ids=ids, body_vertex_ids=faces[tri], barycentric=bary, local_offset=local)

    uniform = (all(len(np.unique(np.concatenate(v))) == 1 for v in face_mat.values())
               and len(np.unique(garment["vertex_friction"])) == 1)
    if s.device == "CUDA" and (not uniform or "pin_positions" in garment):
        raise ValueError("nedo repo (CUDA) device: use one material for all cloth objects and no 'Pins follow "
                         "animation', or pick a bundled device")

    job.mkdir(parents=True, exist_ok=True)
    np.savez(job / "garment.npz", **garment)
    np.savez(job / "body.npz", vertices=np.stack(frames).astype(np.float32), body_triangles=faces,
             timestamps=np.arange(len(frames)) / fps)
    np.save(job / "matrices.npy", np.array(matrices, np.float32))  # (frames, objects, 4, 4) for the cache
    k = s.substeps
    first = objs[0].nedo_cloth
    # plan.yaml is a subset of nedo's YAML; json-style values keep it free of a yaml dependency.
    plan = {
        "base_config": "__REPO__/config.yaml",
        "sequence": ".",
        "material": {"density": first.density, "tri_ke": first.stretch, "tri_ka": first.shear,
                     "edge_ke": first.bend, "friction": first.friction, "cloth_friction": s.cloth_friction},
        "physics": {"dt": 1.0 / (fps * k), "gravity": s.gravity, "damping_rate": s.damping,
                    "body_contact_radius": s.collider_thickness, "body_contact_stiffness": s.contact_stiffness,
                    "cloth_contact_radius": s.self_thickness,
                    "cloth_contact_stiffness": s.contact_stiffness if s.self_collision else 0.0},
        "solver": {"iterations": s.iterations, "query_radius": s.query_radius},
        "steps": (end - start) * k,
        "save_stride": k,
        "check_stride": k * 10,
        "stitch_stiffness": s.stitch,
        "stitch_close_steps": s.stitch_close_frames * k,
        "attachment_stiffness": s.attach_stiffness if attach.any() else 0.0,
    }
    (job / "plan.yaml").write_text(json.dumps(plan, indent=2))
    return start, warnings


def write_pc2(path: Path, frames: np.ndarray, start: float, rate=1.0):
    with open(path, "wb") as fh:
        fh.write(struct.pack("<12siiffi", b"POINTCACHE2\0", 1, frames.shape[1], start, rate, frames.shape[0]))
        fh.write(np.ascontiguousarray(frames, "<f4").tobytes())


def apply_result(objs, job: Path, start: int):
    """One PC2 cache per object, in its local space of each frame (so animated transforms play right). The
    deform modifiers are turned off: the cache has their motion. Returns (frames, turned-off modifier count)."""
    with np.load(job / "out" / "rollout.npz") as r:
        world = from_nedo(r["positions"]).astype(np.float32)
    mats = np.load(job / "matrices.npy")
    if len(mats) != len(world):
        raise ValueError(f"{len(world)} frames solved, {len(mats)} expected")
    inv = np.linalg.inv(mats.astype(np.float64)).astype(np.float32)  # (frames, objects, 4, 4)
    offset, turned_off = 0, 0
    for i, obj in enumerate(objs):
        n = len(obj.data.vertices)
        w = world[:, offset:offset + n]
        local = np.einsum("fij,fvj->fvi", inv[:, i, :3, :3], w) + inv[:, i, None, :3, 3]
        offset += n
        pc2 = job / f"{bpy.path.clean_name(obj.name)}.pc2"
        write_pc2(pc2, local, float(start))

        mod = obj.modifiers.get(CACHE_MOD) or obj.modifiers.new(CACHE_MOD, "MESH_CACHE")
        mod.cache_format = "PC2"
        mod.filepath = str(pc2)
        mod.frame_start = start
        mod.show_viewport = mod.show_render = True
        obj.modifiers.move(list(obj.modifiers).index(mod), 0)
        off = set(obj.get(OFF_KEY, []))
        for m in obj.modifiers:
            if m.name != CACHE_MOD and m.type in DEFORM_TYPES and m.show_viewport:  # (bpy wrappers fail `is`)
                m.show_viewport = m.show_render = False
                off.add(m.name)
                turned_off += 1
        obj[OFF_KEY] = sorted(off)
    return len(world), turned_off


def remove_bake(obj):
    mod = obj.modifiers.get(CACHE_MOD)
    if mod is not None:
        obj.modifiers.remove(mod)
    for name in obj.get(OFF_KEY, []):
        m = obj.modifiers.get(name)
        if m is not None:
            m.show_viewport = m.show_render = True
    if OFF_KEY in obj:
        del obj[OFF_KEY]


def port_env():
    """Blender's own Python + its extension site-packages (warp, wgpu wheels) run the bundled port."""
    return dict(os.environ, PYTHONPATH=os.pathsep.join([str(ADDON_DIR)] + [p for p in sys.path if p]))


def build_command(prefs, job: Path, device: str) -> tuple[list[str], dict | None]:
    if device in PORT_DEVICE:
        shutil.rmtree(job / "out", ignore_errors=True)
        return [sys.executable, "-m", "nedo_solver.infer", "--config", str(job / "plan.yaml"),
                "--output", str(job / "out"), "--device", PORT_DEVICE[device]], port_env()
    return _cuda_command(prefs, job), None


def _cuda_command(prefs, job: Path) -> list[str]:
    repo = prefs.repo.rstrip("/")
    weights = prefs.weights if prefs.weights.startswith(("/", "~")) else f"{repo}/{prefs.weights}"
    if not prefs.ssh_host:
        repo, weights = os.path.expanduser(repo), os.path.expanduser(weights)
        py = os.path.expanduser(prefs.python)
        plan = job / "plan.yaml"
        plan.write_text(plan.read_text().replace("__REPO__", repo))
        return [py, str(RUNNER), repo, str(job), weights]

    host = prefs.ssh_host
    rjob = f"/tmp/nedo_jobs/{job.name}"
    # Remote: copy job + runner up, fill in the repo path there, run, copy the rollout back.
    script = " && ".join([
        f"ssh {shlex.quote(host)} mkdir -p {rjob}",
        f"rsync -a {shlex.quote(str(job))}/ {shlex.quote(str(RUNNER))} {shlex.quote(host)}:{rjob}/",
        f"ssh {shlex.quote(host)} " + shlex.quote(
            f"cd {rjob} && sed -i \"s#__REPO__#$(cd {repo} && pwd)#\" plan.yaml && "
            f"{prefs.python} nedo_run.py {repo} {rjob} {weights}"),
        f"mkdir -p {shlex.quote(str(job / 'out'))}",
        f"rsync -a {shlex.quote(host)}:{rjob}/out/ {shlex.quote(str(job / 'out'))}/",
    ])
    return ["bash", "-c", script]


class NEDO_OT_simulate(bpy.types.Operator):
    bl_idname = "nedo.simulate"
    bl_label = "Bake with NeDO"
    bl_description = ("Simulate the selected meshes as cloth over the scene frame range and play the result "
                      "with a Mesh Cache modifier. Push Esc to stop")

    _proc = None
    _timer = None

    @classmethod
    def poll(cls, context):
        return context.active_object is not None and context.active_object.type == "MESH"

    def execute(self, context):
        objs = cloth_objects(context)
        s = context.scene.nedo
        if not objs:
            self.report({"ERROR"}, "Select the cloth meshes (not the colliders)")
            return {"CANCELLED"}
        prefs = context.preferences.addons[__package__].preferences
        base = Path(bpy.path.abspath(s.cache_dir) if bpy.data.filepath or not s.cache_dir.startswith("//")
                    else bpy.app.tempdir + "nedo_cache")
        self.job = (base / bpy.path.clean_name(objs[0].name)).resolve()
        self.obj_names = [o.name for o in objs]
        self.steps = (context.scene.frame_end - context.scene.frame_start) * s.substeps
        try:
            self.start, warnings = write_job(context, objs, self.job)
            cmd, env = build_command(prefs, self.job, s.device)
        except (ValueError, OSError) as err:
            self.report({"ERROR"}, str(err))
            return {"CANCELLED"}

        for w in warnings:
            self.report({"WARNING"}, w)
        self.log = open(self.job / "nedo.log", "w")
        self._proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, env=env)
        self._timer = context.window_manager.event_timer_add(1.0, window=context.window)
        context.window_manager.modal_handler_add(self)
        self.report({"INFO"}, f"NeDO running, log: {self.job / 'nedo.log'}")
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type == "ESC":
            self._proc.terminate()
        if event.type != "TIMER" or self._proc.poll() is None:
            if event.type == "TIMER":
                context.workspace.status_text_set(f"NeDO: {self._progress()}  (Esc to stop)")
            return {"PASS_THROUGH"}

        context.window_manager.event_timer_remove(self._timer)
        context.workspace.status_text_set(None)
        self.log.close()
        if self._proc.returncode != 0:
            self.report({"ERROR"}, f"NeDO failed: {self._last_line()} (see {self.job / 'nedo.log'})")
            return {"CANCELLED"}
        try:
            frames, off = apply_result([bpy.data.objects[n] for n in self.obj_names], self.job, self.start)
        except (ValueError, OSError, KeyError) as err:
            self.report({"ERROR"}, f"NeDO result not applied: {err}")
            return {"CANCELLED"}
        note = f"; {off} deform modifier(s) turned off (the cache has their motion)" if off else ""
        self.report({"INFO"}, f"NeDO done: {frames} frames on {len(self.obj_names)} object(s){note}")
        return {"FINISHED"}

    def _last_line(self):
        lines = (self.job / "nedo.log").read_text(errors="replace").strip().splitlines()
        return lines[-1][:200] if lines else "starting"

    def _progress(self):
        line = self._last_line()
        try:
            step = json.loads(line).get("step")
        except ValueError:
            step = None
        return f"{100 * step // max(self.steps, 1)}% (step {step} of {self.steps})" if step else line


class NEDO_OT_remove_bake(bpy.types.Operator):
    bl_idname = "nedo.remove_bake"
    bl_label = "Remove bake"
    bl_description = ("Remove the NeDO cache from the selected objects and turn their deform modifiers "
                      "back on. The cache files stay on disk")

    def execute(self, context):
        objs = [o for o in context.selected_objects if o.type == "MESH" and CACHE_MOD in o.modifiers]
        for o in objs:
            remove_bake(o)
        self.report({"INFO"}, f"Bake removed from {len(objs)} object(s)")
        return {"FINISHED"}


class NEDO_OT_check_devices(bpy.types.Operator):
    bl_idname = "nedo.check_devices"
    bl_label = "Check devices"
    bl_description = "Test which devices of the bundled solver work on this computer"

    def execute(self, context):
        try:
            out = subprocess.run([sys.executable, "-m", "nedo_solver.devices"], env=port_env(), capture_output=True,
                                 text=True, timeout=120)
            found = json.loads(out.stdout.strip().splitlines()[-1])
        except (subprocess.SubprocessError, OSError, ValueError, IndexError) as err:
            self.report({"ERROR"}, f"Device check failed: {err}")
            return {"CANCELLED"}
        DEVICE_STATUS.clear()
        DEVICE_STATUS.update(found)
        self.report({"INFO"}, "Working devices: " + ", ".join(k for k, (ok, _) in found.items() if ok))
        return {"FINISHED"}


def _cloth_ok(context):
    o = context.active_object
    return o is not None and o.type == "MESH"


class NEDO_PT_panel(bpy.types.Panel):
    bl_label = "NeDO Cloth"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "physics"

    @classmethod
    def poll(cls, context):
        return _cloth_ok(context)

    def draw(self, context):
        s = context.scene.nedo
        col = self.layout.column()
        cloths = cloth_objects(context)
        box = col.box()
        box.label(text="Cloth: " + (", ".join(o.name for o in cloths) or "select the cloth meshes"), icon="MOD_CLOTH")
        box.label(text=f"Frames {context.scene.frame_start} to {context.scene.frame_end} (scene range)", icon="TIME")
        row = col.row(align=True)
        row.prop(s, "device")
        row.operator(NEDO_OT_check_devices.bl_idname, text="", icon="VIEWZOOM")
        for key, label in (("cuda", "NVIDIA CUDA"), ("webgpu", "WebGPU"), ("cpu", "CPU")):
            if key in DEVICE_STATUS:
                ok, detail = DEVICE_STATUS[key]
                col.label(text=f"{label}: {detail}", icon="CHECKMARK" if ok else "X")
        col.prop(s, "colliders")
        col.prop(s, "ground")
        col.separator()
        row = col.row(align=True)
        row.scale_y = 1.4
        row.operator(NEDO_OT_simulate.bl_idname, icon="PLAY")
        row.operator(NEDO_OT_remove_bake.bl_idname, text="", icon="TRASH")


class _Sub:
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "physics"
    bl_parent_id = "NEDO_PT_panel"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return _cloth_ok(context)


class NEDO_PT_material(_Sub, bpy.types.Panel):
    bl_label = "Material (this object)"
    bl_options = set()

    def draw(self, context):
        st = context.active_object.nedo_cloth
        col = self.layout.column()
        col.use_property_split = True
        col.prop(st, "preset")
        for name in MATERIAL_KEYS:
            col.prop(st, name)


class NEDO_PT_shape(_Sub, bpy.types.Panel):
    bl_label = "Pins, Attach and Shape (this object)"

    def draw(self, context):
        o = context.active_object
        st = o.nedo_cloth
        col = self.layout.column()
        col.use_property_split = True
        col.prop_search(st, "pin_group", o, "vertex_groups")
        sub = col.column()
        sub.active = bool(st.pin_group)
        sub.prop(st, "pins_follow")
        col.prop_search(st, "attach_group", o, "vertex_groups")
        if o.data.shape_keys:
            col.prop_search(st, "rest_shape", o.data.shape_keys, "key_blocks")
        else:
            col.label(text="Rest shape: add shape keys to use one", icon="INFO")
        col.prop(st, "use_motion")


class NEDO_PT_quality(_Sub, bpy.types.Panel):
    bl_label = "Quality"

    def draw(self, context):
        col = self.layout.column()
        col.use_property_split = True
        col.prop(context.scene.nedo, "substeps")
        col.prop(context.scene.nedo, "iterations")


class NEDO_PT_contacts(_Sub, bpy.types.Panel):
    bl_label = "Forces and Contacts"

    def draw(self, context):
        s = context.scene.nedo
        col = self.layout.column()
        col.use_property_split = True
        col.prop(s, "gravity")
        col.prop(s, "damping")
        col.separator()
        col.prop(s, "collider_thickness")
        col.prop(s, "contact_stiffness")
        col.prop(s, "self_collision")
        sub = col.column()
        sub.active = s.self_collision
        sub.prop(s, "self_thickness")
        sub.prop(s, "cloth_friction")
        col.separator()
        col.prop(s, "stitch")
        col.prop(s, "stitch_close_frames")
        col.prop(s, "attach_stiffness")


class NEDO_PT_advanced(_Sub, bpy.types.Panel):
    bl_label = "Advanced"

    def draw(self, context):
        col = self.layout.column()
        col.use_property_split = True
        col.prop(context.scene.nedo, "query_radius")
        col.prop(context.scene.nedo, "cache_dir")


classes = (NEDO_Preferences, NEDO_ObjectSettings, NEDO_Settings, NEDO_OT_simulate, NEDO_OT_remove_bake,
           NEDO_OT_check_devices, NEDO_PT_panel, NEDO_PT_material, NEDO_PT_shape, NEDO_PT_quality,
           NEDO_PT_contacts, NEDO_PT_advanced)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.nedo = bpy.props.PointerProperty(type=NEDO_Settings)
    bpy.types.Object.nedo_cloth = bpy.props.PointerProperty(type=NEDO_ObjectSettings)


def unregister():
    del bpy.types.Object.nedo_cloth
    del bpy.types.Scene.nedo
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
