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
from pathlib import Path

import bpy
import numpy as np

RUNNER = Path(__file__).with_name("nedo_run.py")
ADDON_DIR = Path(__file__).parent
CACHE_MOD = "NeDO Cache"
PORT_DEVICE = {"AUTO": "auto", "NVIDIA": "cuda", "WEBGPU": "webgpu", "CPU": "cpu"}  # add-on -> nedo_wgpu.infer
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


class NEDO_Settings(bpy.types.PropertyGroup):
    device: bpy.props.EnumProperty(
        name="Device",
        items=[("AUTO", "Auto", "The fastest device that works here: NVIDIA CUDA, then WebGPU, then CPU"),
               ("NVIDIA", "NVIDIA CUDA", "Bundled port on NVIDIA GPUs (Linux, Windows) through Warp: fastest. "
                "The first bake compiles the CUDA kernels once (a few minutes)"),
               ("WEBGPU", "WebGPU (any GPU)", "Bundled port: Vulkan, Metal or D3D12 on NVIDIA, AMD, Intel or Apple GPUs"),
               ("CPU", "CPU", "Bundled port on the CPU with NumPy (slow, always works)"),
               ("CUDA", "nedo repo (CUDA)", "Original nedo from its repo, here or over SSH: set it up in the add-on preferences")],
        default="AUTO")
    colliders: bpy.props.PointerProperty(
        name="Colliders", type=bpy.types.Collection,
        description="Meshes the cloth hits (may be animated; topology must not change)")
    pin_group: bpy.props.StringProperty(
        name="Pin group", description="Vertex group (same name on each cloth object): vertices with weight > 0.5 stay fixed")
    ground: bpy.props.BoolProperty(name="Ground at Z=0", default=True)
    substeps: bpy.props.IntProperty(
        name="Substeps", default=10, min=1, max=100,
        description="Solver steps per frame. The checkpoint was trained at 300 steps per second")
    iterations: bpy.props.IntProperty(name="Iterations", default=15, min=1, max=100)
    density: bpy.props.FloatProperty(name="Density (kg/m²)", default=0.2, min=0.001)
    stretch: bpy.props.FloatProperty(name="Stretch stiffness", default=10.0, min=0.0)
    shear: bpy.props.FloatProperty(name="Area stiffness", default=20.0, min=0.0)
    bend: bpy.props.FloatProperty(name="Bend stiffness", default=0.001, min=0.0, precision=4)
    friction: bpy.props.FloatProperty(name="Friction", default=0.6, min=0.0, max=2.0)
    stitch: bpy.props.FloatProperty(
        name="Stitch stiffness", default=1000.0, min=0.0,
        description="Loose edges of the cloth mesh are stitches: this pulls their two ends together")
    cache_dir: bpy.props.StringProperty(name="Cache folder", default="//nedo_cache", subtype="DIR_PATH")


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


def cloth_data(obj, settings):
    """Base mesh (no modifiers) so vertex order matches the Mesh Cache modifier."""
    mesh = obj.data
    mesh.calc_loop_triangles()
    co = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", co)
    tris = np.empty(len(mesh.loop_triangles) * 3, np.int64)
    mesh.loop_triangles.foreach_get("vertices", tris)
    edges = np.empty(len(mesh.edges) * 2, np.int64)
    mesh.edges.foreach_get("vertices", edges)
    co, tris = co.reshape(-1, 3), tris.reshape(-1, 3)
    if not len(tris):
        raise ValueError(f"Cloth mesh {obj.name!r} has no faces")
    if len(np.unique(tris)) != len(co):
        raise ValueError(f"Cloth mesh {obj.name!r} has vertices that are in no face: delete them (Select Loose)")
    m = np.array(obj.matrix_world, np.float32)
    world = co @ m[:3, :3].T + m[:3, 3]

    pin = np.zeros(len(co), bool)
    group = obj.vertex_groups.get(settings.pin_group) if settings.pin_group else None
    if group is not None:
        for v in mesh.vertices:
            for g in v.groups:
                if g.group == group.index and g.weight > 0.5:
                    pin[v.index] = True
    return world, tris, pin, loose_edges(edges.reshape(-1, 2), tris)


def collider_objects(s):
    return [o for o in (s.colliders.all_objects if s.colliders else []) if o.type == "MESH"]


def cloth_objects(context):
    """Selected meshes (and the active one), minus the colliders."""
    colliders = set(collider_objects(context.scene.nedo))
    objs = [o for o in context.selected_objects if o.type == "MESH"]
    if context.active_object and context.active_object.type == "MESH" and context.active_object not in objs:
        objs.insert(0, context.active_object)
    return [o for o in objs if o not in colliders]


def write_job(context, objs, job: Path):
    scene = context.scene
    s = scene.nedo
    start, end = scene.frame_start, scene.frame_end
    fps = scene.render.fps / scene.render.fps_base

    # All cloth objects are one nedo garment: one component per object, so they hit each other.
    worlds, tris, pins, stitches, comps, offset = [], [], [], [], [], 0
    for i, obj in enumerate(objs):
        world, t, pin, loose = cloth_data(obj, s)
        worlds.append(world)
        tris.append(t + offset)
        pins.append(pin)
        stitches.append(loose + offset)
        comps.append(np.full(len(world), i, np.int64))
        offset += len(world)
    cloth = to_nedo(np.concatenate(worlds))
    tris, pin, stitches = np.concatenate(tris), np.concatenate(pins), np.concatenate(stitches)
    # nedo stitch row (i, j, k), ratio r: x_i is pulled to (1 - r) x_j + r x_k; r = 0 welds i to j.
    stitch_rows = np.stack((stitches[:, 0], stitches[:, 1], stitches[:, 1]), 1)

    colliders = collider_objects(s)
    if not colliders and not s.ground:
        raise ValueError("Add a collider collection or enable the ground")

    frames, faces = [], None
    current = scene.frame_current
    try:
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
            verts = np.concatenate(verts_all)
            if faces is None:
                faces = np.concatenate(tris_all)
            elif len(verts) != len(frames[0]):
                raise ValueError(f"Collider vertex count changes at frame {f}; nedo needs fixed topology")
            frames.append(to_nedo(verts))
    finally:
        scene.frame_set(current)

    job.mkdir(parents=True, exist_ok=True)
    np.savez(
        job / "garment.npz",
        rest=cloth, cloth_positions=cloth, cloth_velocities=np.zeros_like(cloth),
        triangles=tris, component_id=np.concatenate(comps), pin_mask=pin,
        **({"stitch_indices": stitch_rows, "stitch_ratio": np.zeros(len(stitch_rows), np.float32)}
           if len(stitch_rows) else {}),
    )
    np.savez(
        job / "body.npz",
        vertices=np.stack(frames).astype(np.float32), body_triangles=faces,
        timestamps=np.arange(len(frames)) / fps,
    )
    k = s.substeps
    # plan.yaml is a subset of nedo's YAML; json-style values keep it free of a yaml dependency.
    plan = {
        "base_config": "__REPO__/config.yaml",
        "sequence": ".",
        "material": {"density": s.density, "tri_ke": s.stretch, "tri_ka": s.shear,
                     "edge_ke": s.bend, "friction": s.friction},
        "physics": {"dt": 1.0 / (fps * k)},
        "solver": {"iterations": s.iterations},
        "steps": (end - start) * k,
        "save_stride": k,
        "check_stride": k * 10,
        "stitch_stiffness": s.stitch,
    }
    (job / "plan.yaml").write_text(json.dumps(plan, indent=2))
    return start


def write_pc2(path: Path, frames: np.ndarray, start: float, rate=1.0):
    with open(path, "wb") as fh:
        fh.write(struct.pack("<12siiffi", b"POINTCACHE2\0", 1, frames.shape[1], start, rate, frames.shape[0]))
        fh.write(np.ascontiguousarray(frames, "<f4").tobytes())


def apply_result(objs, job: Path, start: int):
    with np.load(job / "out" / "rollout.npz") as r:
        positions = r["positions"]
    world = from_nedo(positions).astype(np.float32)
    offset = 0
    for obj in objs:
        n = len(obj.data.vertices)
        inv = np.array(obj.matrix_world.inverted(), np.float32)
        local = world[:, offset:offset + n] @ inv[:3, :3].T + inv[:3, 3]
        offset += n
        pc2 = job / f"{bpy.path.clean_name(obj.name)}.pc2"
        write_pc2(pc2, local, float(start))

        mod = obj.modifiers.get(CACHE_MOD) or obj.modifiers.new(CACHE_MOD, "MESH_CACHE")
        mod.cache_format = "PC2"
        mod.filepath = str(pc2)
        mod.frame_start = start
        obj.modifiers.move(list(obj.modifiers).index(mod), 0)
    return len(world)


def port_env():
    """Blender's own Python + its extension site-packages (warp, wgpu wheels) run the bundled port."""
    return dict(os.environ, PYTHONPATH=os.pathsep.join([str(ADDON_DIR)] + [p for p in sys.path if p]))


def build_command(prefs, job: Path, device: str) -> tuple[list[str], dict | None]:
    if device in PORT_DEVICE:
        shutil.rmtree(job / "out", ignore_errors=True)
        return [sys.executable, "-m", "nedo_wgpu.infer", "--config", str(job / "plan.yaml"),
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
    bl_label = "Simulate with NeDO"
    bl_description = ("Bake the selected meshes as cloth with nedo over the scene frame range. "
                      "Loose edges are stitches")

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
        obj = objs[0]
        prefs = context.preferences.addons[__package__].preferences
        base = Path(bpy.path.abspath(s.cache_dir) if bpy.data.filepath or not s.cache_dir.startswith("//")
                    else bpy.app.tempdir + "nedo_cache")
        self.job = (base / bpy.path.clean_name(obj.name)).resolve()
        self.obj_names = [o.name for o in objs]
        try:
            self.start = write_job(context, objs, self.job)
            cmd, env = build_command(prefs, self.job, s.device)
        except (ValueError, OSError) as err:
            self.report({"ERROR"}, str(err))
            return {"CANCELLED"}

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
                context.workspace.status_text_set(f"NeDO: {self._last_line()}")
            return {"PASS_THROUGH"}

        context.window_manager.event_timer_remove(self._timer)
        context.workspace.status_text_set(None)
        self.log.close()
        if self._proc.returncode != 0:
            self.report({"ERROR"}, f"NeDO failed: {self._last_line()} (see {self.job / 'nedo.log'})")
            return {"CANCELLED"}
        count = apply_result([bpy.data.objects[n] for n in self.obj_names], self.job, self.start)
        self.report({"INFO"}, f"NeDO done: {count} frames cached on {len(self.obj_names)} object(s)")
        return {"FINISHED"}

    def _last_line(self):
        lines = (self.job / "nedo.log").read_text(errors="replace").strip().splitlines()
        return lines[-1][:200] if lines else "starting"


class NEDO_OT_check_devices(bpy.types.Operator):
    bl_idname = "nedo.check_devices"
    bl_label = "Check devices"
    bl_description = "Test which devices of the bundled solver work on this computer"

    def execute(self, context):
        try:
            out = subprocess.run([sys.executable, "-m", "nedo_wgpu.devices"], env=port_env(), capture_output=True,
                                 text=True, timeout=120)
            found = json.loads(out.stdout.strip().splitlines()[-1])
        except (subprocess.SubprocessError, OSError, ValueError, IndexError) as err:
            self.report({"ERROR"}, f"Device check failed: {err}")
            return {"CANCELLED"}
        DEVICE_STATUS.clear()
        DEVICE_STATUS.update(found)
        self.report({"INFO"}, "Working devices: " + ", ".join(k for k, (ok, _) in found.items() if ok))
        return {"FINISHED"}


class NEDO_PT_panel(bpy.types.Panel):
    bl_label = "NeDO Cloth"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "physics"

    @classmethod
    def poll(cls, context):
        return context.active_object is not None and context.active_object.type == "MESH"

    def draw(self, context):
        s = context.scene.nedo
        col = self.layout.column()
        row = col.row(align=True)
        row.prop(s, "device")
        row.operator(NEDO_OT_check_devices.bl_idname, text="", icon="VIEWZOOM")
        for key, label in (("cuda", "NVIDIA CUDA"), ("webgpu", "WebGPU"), ("cpu", "CPU")):
            if key in DEVICE_STATUS:
                ok, detail = DEVICE_STATUS[key]
                col.label(text=f"{label}: {detail}", icon="CHECKMARK" if ok else "X")
        cloths = cloth_objects(context)
        col.label(text="Cloth: " + (", ".join(o.name for o in cloths) or "select the cloth meshes"), icon="MOD_CLOTH")
        col.prop(s, "colliders")
        col.prop_search(s, "pin_group", context.active_object, "vertex_groups")
        col.prop(s, "ground")
        col.separator()
        for name in ("substeps", "iterations", "density", "stretch", "shear", "bend", "friction", "stitch"):
            col.prop(s, name)
        col.prop(s, "cache_dir")
        col.operator(NEDO_OT_simulate.bl_idname, icon="MOD_CLOTH")


classes = (NEDO_Preferences, NEDO_Settings, NEDO_OT_simulate, NEDO_OT_check_devices, NEDO_PT_panel)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.nedo = bpy.props.PointerProperty(type=NEDO_Settings)


def unregister():
    del bpy.types.Scene.nedo
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
