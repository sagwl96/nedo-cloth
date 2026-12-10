"""Headless bakes through the installed NeDO Cloth extension: one scenario per add-on feature.

blender -b --factory-startup -P tests/blender_features.py -- <work_dir> <device> [scenario ...]
Each scenario builds a small scene, runs the add-on's own job writer + solver command + cache import
(the modal operator needs a window, so its steps are called directly) and checks the result.
"""
import subprocess
import sys
import time
import traceback
from pathlib import Path

import addon_utils
import bpy
import numpy as np

args = sys.argv[sys.argv.index("--") + 1:]
work, device = Path(args[0]), args[1]
only = set(args[2:])
mod = next(m for m in addon_utils.modules() if m.__name__.endswith("nedo_cloth"))
addon_utils.enable(mod.__name__, default_set=True)
nc = sys.modules[mod.__name__]
prefs = bpy.context.preferences.addons[mod.__name__].preferences


def new_scene(frames=21):
    bpy.ops.wm.read_homefile(use_empty=True)
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end, sc.render.fps = 1, frames, 30
    sc.nedo.device = device
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
    return sc


def grid(name, size=1.0, n=20, loc=(0, 0, 0.8)):
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=n, y_subdivisions=n, size=size, location=loc)
    o = bpy.context.active_object
    o.name = o.data.name = name
    return o


def colliders(*objs):
    col = bpy.data.collections.new("Colliders")
    bpy.context.scene.collection.children.link(col)
    for o in objs:
        for c in o.users_collection:
            c.objects.unlink(o)
        col.objects.link(o)
    bpy.context.scene.nedo.colliders = col


def group(obj, name, ids):
    g = obj.vertex_groups.new(name=name)
    g.add([int(i) for i in ids], 1.0, "REPLACE")
    return name


def select(*objs):
    for o in bpy.context.view_layer.objects:
        o.select_set(o in objs)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.context.view_layer.update()


def bake(name):
    ctx = bpy.context
    objs = nc.cloth_objects(ctx)
    job = work / name
    start, warnings = nc.write_job(ctx, objs, job)
    for w in warnings:
        print(f"  warning: {w}")
    cmd, env = nc.build_command(prefs, job, ctx.scene.nedo.device)
    t = time.time()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode:
        print(proc.stdout[-3000:], proc.stderr[-3000:])
        raise RuntimeError(f"solver exit {proc.returncode}")
    frames, off = nc.apply_result(objs, job, start)
    print(f"  solver {time.time() - t:.1f} s, {frames} frames, {off} modifier(s) turned off")
    return job


def world_at(obj, frame):
    bpy.context.scene.frame_set(frame)
    dg = bpy.context.evaluated_depsgraph_get()
    me = obj.evaluated_get(dg).to_mesh()
    co = np.array([v.co for v in me.vertices], np.float64)
    m = np.array(obj.matrix_world, np.float64)
    obj.evaluated_get(dg).to_mesh_clear()
    return co @ m[:3, :3].T + m[:3, 3]


def snapshot(name, frames, target=(0, 0, 0.8), dist=2.2, top=False):
    """NEDO_RENDER=1: Workbench renders of `frames` into <work>/<name>_<frame>.png, to look at."""
    import os
    if not os.environ.get("NEDO_RENDER"):
        return
    sc = bpy.context.scene
    if sc.camera is None:
        cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
        sc.collection.objects.link(cam)
        sc.camera = cam
    from mathutils import Vector
    t = Vector(target)
    sc.camera.location = t + (Vector((0.0, -0.35 * dist, dist)) if top else Vector((0.0, -dist, 0.35 * dist)))
    sc.camera.rotation_euler = (t - sc.camera.location).to_track_quat("-Z", "Y").to_euler()
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.render.resolution_x, sc.render.resolution_y = 640, 400
    sc.display.shading.light = "STUDIO"
    sc.display.shading.show_backface_culling = False
    for f in frames:
        sc.frame_set(f)
        sc.render.filepath = str(work / f"{name}_{f:03d}.png")
        bpy.ops.render.render(write_still=True)


def check(cond, msg):
    print(f"  {'ok  ' if cond else 'FAIL'} {msg}")
    if not cond:
        raise AssertionError(msg)


# ---------------------------------------------------------------- scenarios
def drape_and_sew():
    """Two cloth objects at once: a plane on a sphere, and two panels sewn by loose edges."""
    sc = new_scene(31)
    cloth = grid("Cloth", n=48)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=0.3, location=(0, 0, 0.35))
    sphere = bpy.context.active_object
    colliders(sphere)
    n = 9
    u = np.linspace(0, 0.4, n)
    g = np.array([(x, y, 0.0) for x in u for y in u])
    quads = [(i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1) for i in range(n - 1) for j in range(n - 1)]
    seam = [((n - 1) * n + j, n * n + j) for j in range(n)]
    me = bpy.data.meshes.new("Sewn")
    me.from_pydata(np.concatenate((g - [0.5, 0.2, 0], g + [0.1, -0.2, 0])).tolist(), seam,
                   quads + [tuple(v + n * n for v in q) for q in quads])
    sewn = bpy.data.objects.new("Sewn", me)
    sewn.location = (0.9, 0, 0.5)  # beside the sphere: falls on the ground while the 0.2 m seam closes
    sc.collection.objects.link(sewn)
    select(cloth, sewn, sphere)
    check([o.name for o in nc.cloth_objects(bpy.context)] == ["Cloth", "Sewn"], "colliders are not cloth")
    job = bake("drape_and_sew")
    with np.load(job / "garment.npz") as gz:
        check(len(gz["stitch_indices"]) == n and set(np.unique(gz["component_id"])) == {0, 1}, "stitches and components")
    co = world_at(cloth, sc.frame_end)
    d = np.linalg.norm(co - np.array(sphere.location), axis=1)
    check(np.isfinite(co).all() and co[:, 2].max() < 0.79 and 0.29 < d.min() < 0.31,
          f"plane lies on the sphere, not through it (min dist to centre {d.min():.4f}, radius 0.3)")
    co2 = world_at(sewn, sc.frame_end)
    gap = max(np.linalg.norm(co2[a] - co2[b]) for a, b in seam)
    check(gap < 0.01, f"seam closed: gap {gap * 1000:.1f} mm (start 200 mm)")


def attach_to_moving_body():
    """Attach group: one edge glued to a box that slides 0.4 m in +X."""
    sc = new_scene(31)
    sc.nedo.ground = False
    bpy.ops.mesh.primitive_cube_add(size=0.2, location=(0, 0, 1.0))
    box = bpy.context.active_object
    box.keyframe_insert("location", frame=1)
    box.location.x = 0.4
    box.keyframe_insert("location", frame=31)
    colliders(box)
    strip = grid("Strip", size=0.4, n=10, loc=(0, -0.3, 1.1))  # 0.1 m above the box top, off its side
    co = np.array([v.co for v in strip.data.vertices]) + np.array(strip.location)
    ids = np.flatnonzero(co[:, 1] > -0.13)  # the edge over the box
    strip.nedo_cloth.attach_group = group(strip, "Attach", ids)
    select(strip)
    job = bake("attach")
    with np.load(job / "garment.npz") as gz:
        check(len(gz["cloth_vertex_ids"]) == len(ids), f"{len(ids)} vertices attached")
    a0, a1 = world_at(strip, 1)[ids], world_at(strip, sc.frame_end)[ids]
    move = (a1 - a0).mean(0)
    check(abs(move[0] - 0.4) < 0.01 and np.abs(move[1:]).max() < 0.01,
          f"attached vertices follow the box: moved {np.round(move, 4)} (box moved [0.4 0 0])")


def pins_follow_animation():
    """Pins follow the object's animation (location keys + a Displace deform modifier); also checks that
    the cache plays right with an animated object transform, and that Remove bake restores the modifier."""
    sc = new_scene(21)
    sc.nedo.ground = False
    flag = grid("Flag", size=0.6, n=12, loc=(0, 0, 1.0))
    disp = flag.modifiers.new("Lift", "DISPLACE")
    disp.strength, disp.mid_level = 0.05, 0.0  # moves every vertex 5 cm along its normal (+Z)
    co = np.array([v.co for v in flag.data.vertices])
    ids = np.flatnonzero(co[:, 0] < -0.29)
    flag.nedo_cloth.pin_group = group(flag, "Pin", ids)
    flag.nedo_cloth.pins_follow = True
    flag.keyframe_insert("location", frame=1)
    flag.location.z, flag.location.x = 1.3, 0.2
    flag.keyframe_insert("location", frame=21)
    expect = world_at(flag, 21)[ids]  # with the displace on, before the bake
    select(flag)
    bake("pins_follow")
    check(not disp.show_viewport, "deform modifier turned off after the bake")
    got = world_at(flag, 21)[ids]
    err = np.abs(got - expect).max()
    check(err < 1e-4, f"pins at the animated position on the last frame (max err {err:.2e} m)")
    mid = world_at(flag, 11)[ids]
    check(np.abs(mid[:, 2] - (1.15 + 0.05)).max() < 0.02, "pins at the right place mid-animation")
    select(flag)
    bpy.ops.nedo.remove_bake()
    check(disp.show_viewport and nc.CACHE_MOD not in flag.modifiers, "Remove bake restores the modifier")


def start_motion():
    """Start with object motion: the object moves +X at 3 m/s on its first frames."""
    sc = new_scene(11)
    sc.nedo.ground = False
    towel = grid("Towel", size=0.4, n=8, loc=(0, 0, 1.0))
    towel.keyframe_insert("location", frame=1)
    towel.location.x = 0.1
    towel.keyframe_insert("location", frame=2)
    towel.nedo_cloth.use_motion = True
    select(towel)
    job = bake("motion")
    with np.load(job / "garment.npz") as gz:
        v = gz["cloth_velocities"]
    check(np.allclose(v[:, 0], 3.0, atol=1e-3), f"start velocity {v[:, 0].mean():.3f} m/s in x (expect 3)")
    # the cache plays in local space of each frame; the object stops at x = 0.1 after frame 2
    c = world_at(towel, sc.frame_end).mean(0)
    check(c[0] > 0.9, f"towel flew to x = {c[0]:.2f} m in 10 frames (3 m/s -> ~1.0)")


def rest_shape_shrink():
    """Rest shape key 20% smaller: with no gravity the cloth shrinks to it."""
    sc = new_scene(31)
    sc.nedo.ground, sc.nedo.gravity = True, 0.0
    cl = grid("Shrink", size=0.5, n=10, loc=(0, 0, 0.5))
    cl.shape_key_add(name="Basis")
    small = cl.shape_key_add(name="Small", from_mix=False)
    for p in small.data:
        p.co *= 0.8
    small.value = 0.0  # a new key starts at 1.0 in Blender 5: the start shape must stay the full size
    cl.nedo_cloth.rest_shape = "Small"
    select(cl)
    job = bake("rest_shape")
    with np.load(job / "garment.npz") as gz:
        widths = np.ptp(gz["cloth_positions"][:, 0]), np.ptp(gz["rest"][:, 0])
    check(abs(widths[0] - 0.5) < 1e-4 and abs(widths[1] - 0.4) < 1e-4, f"start 0.5 m, rest 0.4 m: {np.round(widths, 4)}")
    e = np.array([ed.vertices[:] for ed in cl.data.edges])
    length = lambda co: np.linalg.norm(co[e[:, 0]] - co[e[:, 1]], axis=1).mean()  # noqa: E731
    ratio = length(world_at(cl, sc.frame_end)) / length(world_at(cl, 1))
    check(abs(ratio - 0.8) < 0.04, f"edges shrank to {ratio:.3f} of their start length (rest shape: 0.8)")


def per_object_material():
    """Two hanging cloths, pinned on one edge: the soft one stretches more than the stiff one."""
    sc = new_scene(31)
    sc.nedo.ground = False
    out = {}
    objs = []
    for name, x, preset in (("Soft", -0.4, "LIGHT"), ("Stiff", 0.4, "STIFF")):
        o = grid(name, size=0.5, n=10, loc=(x, 0, 1.0))
        o.rotation_euler.x = np.pi / 2  # hanging: the grid is now in the XZ plane
        co = np.array([v.co for v in o.data.vertices])
        o.nedo_cloth.pin_group = group(o, "Top", np.flatnonzero(co[:, 1] > 0.24))
        o.nedo_cloth.preset = preset
        objs.append(o)
    objs[0].nedo_cloth.density = 0.4  # heavier and softer
    objs[0].nedo_cloth.stretch = 2.0
    check(objs[0].nedo_cloth.preset == "CUSTOM", "editing a value sets the preset to Custom")
    check(abs(objs[1].nedo_cloth.stretch - 50.0) < 1e-6, "preset sets the values")
    select(*objs)
    bake("material")
    for o in objs:
        co = world_at(o, sc.frame_end)
        out[o.name] = co[:, 2].max() - co[:, 2].min()
    check(out["Soft"] > out["Stiff"] + 0.005, f"soft cloth hangs longer: {out['Soft']:.3f} m vs {out['Stiff']:.3f} m")


def material_maps():
    """Vertex-group maps: a hanging cloth with a stiff, heavy left half and a stiff-bending bottom band."""
    sc = new_scene(31)
    sc.nedo.ground = False
    o = grid("Mapped", size=0.5, n=10, loc=(0, 0, 1.0))
    o.rotation_euler.x = np.pi / 2  # hanging in the XZ plane; local y is world z
    co = np.array([v.co for v in o.data.vertices])
    st = o.nedo_cloth
    st.pin_group = group(o, "Top", np.flatnonzero(co[:, 1] > 0.24))
    st.stretch, st.shear = 2.0, 4.0  # soft base: the stiff half must stretch visibly less
    st.stiffness_group, st.stiffness_factor = group(o, "Left", np.flatnonzero(co[:, 0] < -0.01)), 10.0
    st.bend_group, st.bend_factor = group(o, "Hem", np.flatnonzero(co[:, 1] < -0.18)), 5.0
    st.density_group, st.density_factor = "Left", 0.5
    check(st.preset == "CUSTOM", "material values set the preset to Custom")
    select(o)
    job = bake("maps")
    tris = np.array([t.vertices[:] for t in o.data.loop_triangles])
    left = (co[tris][:, :, 0] < -0.01).all(1)  # faces whose 3 vertices all have weight 1
    right = (co[tris][:, :, 0] > -0.01).all(1)
    hem = (co[tris][:, :, 1] < -0.18).all(1)
    with np.load(job / "garment.npz") as gz:
        ke, ka, eb, rho = (gz[f"face_{k}"] for k in ("tri_ke", "tri_ka", "edge_ke", "density"))
    check(np.allclose(ke[left], 20.0) and np.allclose(ke[right], 2.0) and np.allclose(ka[left], 40.0),
          f"stretch x10 on the left: {ke[left].min():.2f}-{ke[left].max():.2f}, right {ke[right].max():.2f}")
    mixed = ~left & ~right
    check(mixed.any() and ((ke[mixed] > 2.0) & (ke[mixed] < 20.0)).all(), "faces on the border get the mean")
    check(np.allclose(eb[hem], 0.005) and np.allclose(eb[~hem & right & (co[tris][:, :, 1] > -0.15).all(1)], 0.001),
          "bend x5 in the hem only")
    check(np.allclose(rho[left], 0.1) and np.allclose(rho[right], 0.2), "density x0.5 on the left")
    end = world_at(o, sc.frame_end)
    bottom = co[:, 1] < -0.24
    lz = end[bottom & (co[:, 0] < -0.2), 2].mean()
    rz = end[bottom & (co[:, 0] > 0.2), 2].mean()
    check(rz < lz - 0.01, f"the soft right half hangs lower: right {rz:.3f} m, left {lz:.3f} m")


def wind_flag():
    """Wind: a flag pinned on its left edge; a steady wind across it blows it out, gusts make it move."""
    sc = new_scene(41)
    sc.nedo.ground = False
    flag = grid("Flag", size=0.6, n=16, loc=(0, 0, 1.0))
    flag.rotation_euler.x = np.pi / 2  # hanging in the XZ plane, normal along Y
    co = np.array([v.co for v in flag.data.vertices])
    flag.nedo_cloth.pin_group = group(flag, "Pole", np.flatnonzero(co[:, 0] < -0.29))
    sc.nedo.wind_speed, sc.nedo.wind_direction, sc.nedo.wind_turbulence = 4.0, (0.3, 1.0, 0.0), 0.0
    select(flag)
    job = bake("wind")
    with np.load(job / "garment.npz") as gz:
        w = gz["wind_velocity"]
    d = np.array([0.3, 1.0, 0.0]) / np.linalg.norm([0.3, 1.0, 0.0]) * 4.0
    check(w.shape == (41, 3) and np.allclose(w[0], [d[0], d[2], -d[1]], atol=1e-5), "wind per frame, nedo axes")
    end = world_at(flag, sc.frame_end)
    free = co[:, 0] > 0.2
    dy = end[free, 1].mean()
    check(np.isfinite(end).all() and dy > 0.1, f"steady wind blows the flag out along +Y: {dy:.3f} m")
    sc.nedo.wind_turbulence = 1.0
    sc.nedo.wind_direction = (1.0, 0.0, 0.0)  # along the flag: only the gusts push it
    bake("wind_gusts")
    ys = np.array([world_at(flag, f)[free, 1].mean() for f in range(21, 42, 4)])
    check(np.isfinite(ys).all() and np.ptp(ys) > 0.01, f"gusts move the flag: y over time {np.round(ys, 3)}")
    sc.nedo.wind_speed = 0.0
    job = bake("no_wind")
    with np.load(job / "garment.npz") as gz:
        check("wind_velocity" not in gz.files, "no wind: no wind data")


def soft_pins():
    """Soft pins: two hanging cloths moved up 0.3 m by their animation; the hard pins follow exactly, the soft
    pins follow on springs (they give a little under the cloth's weight)."""
    sc = new_scene(61)
    sc.nedo.ground, sc.nedo.attach_stiffness, sc.nedo.damping = False, 5.0, 3.0  # damped: settles by frame 61
    objs, ids = [], None
    for name, x, soft in (("Hard", -0.4, False), ("Soft", 0.4, True)):
        o = grid(name, size=0.5, n=10, loc=(x, 0, 1.0))
        o.rotation_euler.x = np.pi / 2
        co = np.array([v.co for v in o.data.vertices])
        ids = np.flatnonzero(co[:, 1] > 0.24)
        o.nedo_cloth.pin_group = group(o, "Top", ids)
        o.nedo_cloth.pins_follow, o.nedo_cloth.pin_soft = True, soft
        o.keyframe_insert("location", frame=1)
        o.location.z = 1.3
        o.keyframe_insert("location", frame=31)
        objs.append(o)
    expect = {o.name: world_at(o, 61)[ids] for o in objs}
    select(*objs)
    job = bake("soft_pins")
    with np.load(job / "garment.npz") as gz:
        check(gz["pin_mask"].sum() == len(ids) and len(gz["soft_pin_ids"]) == len(ids)
              and gz["soft_pin_positions"].shape == (61, len(ids), 3), "one hard and one soft pin set")
    hard = np.abs(world_at(objs[0], 61)[ids] - expect["Hard"]).max()
    check(hard < 1e-4, f"hard pins exact: max err {hard:.2e} m")
    sag = (expect["Soft"] - world_at(objs[1], 61)[ids])[:, 2].mean()
    weight = 0.5 * 0.5 * 0.2 * 9.81  # cloth area * density * g: all of it hangs on the pin springs
    want = weight / len(ids) / sc.nedo.attach_stiffness
    check(0.7 * want < sag < 1.4 * want, f"soft pins sag {sag * 1000:.2f} mm under the cloth's weight "
          f"(springs: {want * 1000:.2f} mm)")


def live_preview():
    """Live preview: while the solver runs, its frames go into the caches; the end result is the same."""
    sc = new_scene(121)
    cl = grid("Live", size=0.6, n=24, loc=(0, 0, 0.5))
    select(cl)
    job = work / "live"
    start, _ = nc.write_job(bpy.context, nc.cloth_objects(bpy.context), job)
    cmd, env = nc.build_command(prefs, job, sc.nedo.device)
    preview = nc.LivePreview([cl.name], job, start)
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    seen = []
    while proc.poll() is None:
        seen.append(preview.update())
        time.sleep(0.1)
    check(proc.returncode == 0, "solver finished")
    final = preview.update()
    partial = sorted(set(f for f in seen if 0 < f < 121))
    check(len(partial) >= 3, f"frames appear while it runs: {partial[:4]}...{partial[-2:]} of 121")
    check(final == 121 and nc.CACHE_MOD in cl.modifiers, "all frames at the end")
    pc2 = job / "Live.pc2"
    live_bytes = pc2.read_bytes()
    mid = world_at(cl, 60)
    nc.apply_result([cl], job, start)
    check(pc2.read_bytes() == live_bytes, "live cache == final cache, byte for byte")
    check(np.allclose(world_at(cl, 60), mid), "same shape on a middle frame")


def stretch_strip(name, frames=31, wide_until=21):
    """A 0.6 x 0.2 m strip hanging between two pinned ends; a shape key pulls the right end 0.5 m further out
    by frame `wide_until`, and back by `frames` if that is later (pins follow animation)."""
    sc = new_scene(frames)
    sc.nedo.ground = False
    me = bpy.data.meshes.new(name)
    nx, ny = 30, 10
    u, v = np.linspace(-0.3, 0.3, nx + 1), np.linspace(-0.1, 0.1, ny + 1)
    co = np.array([(x, y, 1.0) for x in u for y in v])
    q = np.array([i * (ny + 1) + j for i in range(nx) for j in range(ny)])
    me.from_pydata(co.tolist(), [], np.stack((q, q + ny + 1, q + ny + 2, q + 1), 1).tolist())
    o = bpy.data.objects.new(name, me)
    sc.collection.objects.link(o)
    o.shape_key_add(name="Basis")
    wide = o.shape_key_add(name="Wide", from_mix=False)
    right = co[:, 0] > 0.29
    for i in np.flatnonzero(right):
        wide.data[int(i)].co.x += 0.5
    for f, val in ((1, 0.0), (wide_until, 1.0)) + (((frames, 0.0),) if frames > wide_until + 1 else ()):
        wide.value = val
        wide.keyframe_insert("value", frame=f)
    st = o.nedo_cloth
    st.pin_group = group(o, "Ends", np.flatnonzero((co[:, 0] < -0.29) | right))
    st.pins_follow = True
    select(o)
    return sc, o


def tearing():
    """Tearing: a strip pulled to 1.8x its length tears; the torn faces disappear from their tear frame on."""
    sc, o = stretch_strip("Tear")
    o.nedo_cloth.tear, o.nedo_cloth.tear_ratio = True, 1.5
    job = bake("tear")
    import json
    dmg = json.loads((job / "out" / "result.json").read_text())["damage"]
    check(dmg["torn_faces"] > 0, f"{dmg['torn_faces']} faces tore")
    check(nc.TEAR_MOD in o.modifiers and nc.TEAR_ATTR in o.data.attributes, "tear modifier and attribute")
    frames = np.array([a.value for a in o.data.attributes[nc.TEAR_ATTR].data])
    first = int(frames.min())
    count = lambda f: (sc.frame_set(f), len(o.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.polygons))[1]  # noqa: E731
    total = len(o.data.polygons)
    check(count(1) == total and count(first - 1) == total and count(first) < total and count(31) < total,
          f"faces: {count(1)} at frame 1, {count(first)} at the first tear (frame {first}), {count(31)} at the end")
    end = world_at(o, 31)
    check(np.isfinite(end).all(), "positions finite")
    snapshot("tear", (1, first, first + 1, first + 2, first + 4, 21, 31), target=(0.25, 0, 0.8), dist=1.6, top=True)
    sc.frame_set(1)
    o.nedo_cloth.tear = False
    job = bake("no_tear")
    with np.load(job / "garment.npz") as gz:
        check("face_tear_ratio" not in gz.files, "tearing off: no damage data")
    check(nc.TEAR_MOD not in o.modifiers and nc.TEAR_ATTR not in o.data.attributes, "tear modifier removed")


def plasticity():
    """Plasticity: a strip stretched 1.8x and let back stays longer (it sags more than an elastic one); a cloth
    draped on a sphere keeps creases."""
    sags = {}
    for plastic in (False, True):
        sc, o = stretch_strip("Plastic", frames=61, wide_until=21)
        sc.nedo.damping = 2.0
        o.nedo_cloth.plastic, o.nedo_cloth.plastic_yield = plastic, 0.05
        job = bake(f"plastic_{plastic}")
        end = world_at(o, 61)
        sags[plastic] = 1.0 - end[:, 2].min()
        if plastic:
            import json
            dmg = json.loads((job / "out" / "result.json").read_text())["damage"]
            check(dmg["rest_area_ratio"] > 1.1, f"rest area grew x{dmg['rest_area_ratio']:.3f}")
    check(sags[True] > sags[False] + 0.02, f"the stretched strip stays longer: sag {sags[True]:.3f} m vs "
          f"{sags[False]:.3f} m elastic")
    sc = new_scene(31)
    cloth = grid("Crease", n=30, size=0.8, loc=(0, 0, 0.7))
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.25, location=(0, 0, 0.3))
    colliders(bpy.context.active_object)
    cloth.nedo_cloth.plastic, cloth.nedo_cloth.plastic_bend = True, 0.1
    select(cloth)
    job = bake("crease")
    import json
    dmg = json.loads((job / "out" / "result.json").read_text())["damage"]
    check(dmg["mean_abs_rest_angle"] > 0.01, f"creases kept: mean rest angle {dmg['mean_abs_rest_angle']:.3f} rad")


def shape_keys():
    """Bake to shape keys: one key per frame, the same shapes as the cache, the cache modifier removed."""
    sc = new_scene(21)
    cl = grid("Keys", size=0.5, n=12, loc=(0, 0, 0.6))
    select(cl)
    bake("keys")
    want = [world_at(cl, f) for f in (1, 8, 21)]
    check(bpy.ops.nedo.to_shape_keys() == {"FINISHED"}, "operator ran")
    keys = cl.data.shape_keys.key_blocks
    check(len(keys) == 22 and nc.CACHE_MOD not in cl.modifiers, f"{len(keys) - 1} frame keys + Basis, cache removed")
    err = max(np.abs(world_at(cl, f) - w).max() for f, w in zip((1, 8, 21), want))
    check(err < 1e-5, f"same shapes as the cache: max err {err:.1e} m")


def paddle_run(speed, fast=True, thick=0.02, frames=11):
    """A free cloth floating in the XZ plane at y = 0 (no gravity, no pins); a thin paddle moves +Y at a steady
    `speed` m/s and reaches y = 0.2 on the last frame. Returns (cloth vertices behind the paddle's middle in its
    footprint at the start, total in it): with no tunneling the paddle carries the cloth in front of it."""
    sc = new_scene(frames)
    sc.nedo.ground, sc.nedo.gravity, sc.nedo.fast_colliders = False, 0.0, fast
    cl = grid("Float", size=0.6, n=24, loc=(0, 0, 0.9))
    cl.rotation_euler.x = np.pi / 2
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0.2 - speed * (frames - 2) / 30, 0.9))
    pad = bpy.context.active_object
    pad.scale = (0.3, thick, 0.3)
    edit = bpy.context.preferences.edit
    edit.keyframe_new_interpolation_type = "LINEAR"  # a steady speed
    pad.keyframe_insert("location", frame=2)
    pad.location.y = 0.2
    pad.keyframe_insert("location", frame=frames)
    edit.keyframe_new_interpolation_type = "BEZIER"
    colliders(pad)
    select(cl)
    bake(f"paddle_{speed}_{fast:d}")
    end, first = world_at(cl, frames), world_at(cl, 1)
    foot = (np.abs(first[:, 0]) < 0.1) & (np.abs(first[:, 2] - 0.9) < 0.1)  # hit by the paddle face (the edges fold back)
    print(f"    footprint y: min {end[foot, 1].min():.3f} median {np.median(end[foot, 1]):.3f} max {end[foot, 1].max():.3f}")
    snapshot(f"paddle_{speed}_{fast:d}", (2, (frames + 2) // 2, frames), target=(0, 0.1, 0.9), dist=1.4)
    return int((foot & (end[:, 1] < 0.2)).sum()), int(foot.sum())


def fast_collider():
    """Fast colliders: a thin (2 cm) paddle hitting a floating cloth at up to 24 m/s carries it along."""
    behind, total = paddle_run(6.0, fast=False)  # the NeDO paper's query: a thin fast paddle passes the cloth
    print(f"  fast colliders off, 6 m/s: {behind} of {total} footprint vertices behind the paddle")
    for speed in (1.0, 3.0, 6.0, 12.0, 24.0):
        behind, total = paddle_run(speed)
        check(behind == 0 and total > 0, f"speed {speed:4.1f} m/s ({speed / 300 * 100:.1f} cm per step): {behind} "
              f"of {total} vertices in the paddle's footprint are behind it")


def mesh_volume(obj, x):
    obj.data.calc_loop_triangles()
    t = np.array([lt.vertices[:] for lt in obj.data.loop_triangles])
    a, b, c = x[t[:, 0]], x[t[:, 1]], x[t[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


def soft_body():
    """Soft bodies: a rubber ball dropped on the ground squashes, bounces lower each time, keeps its volume."""
    sc = new_scene(46)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.15, location=(0, 0, 0.45), segments=24, ring_count=12)
    ball = bpy.context.active_object
    ball.nedo_cloth.soft_body, ball.nedo_cloth.soft_resolution = True, 10
    select(ball)
    bake("ball")
    xs = [world_at(ball, f) for f in range(1, 47)]
    bottom = np.array([x[:, 2].min() for x in xs])
    height = np.array([np.ptp(x[:, 2]) for x in xs])
    vol = np.array([mesh_volume(ball, x) for x in xs])
    print("    bottom (cm):", " ".join(f"{b * 100:.1f}" for b in bottom[::3]))
    print("    height (cm):", " ".join(f"{h * 100:.1f}" for h in height[::3]))
    check(np.isfinite(np.stack(xs)).all(), "the solve stays finite")
    check(bottom[6] < bottom[0] - 0.15, f"the ball falls: bottom {bottom[0]:.3f} -> {bottom[6]:.3f} m by frame 7")
    check(bottom.min() > -0.01, f"it never sinks more than 1 cm into the ground: lowest {bottom.min() * 100:.2f} cm")
    check(height.min() < 0.97 * height[0], f"it squashes on impact: height {height.min() / height[0]:.1%} of 30 cm")
    peak = [bottom[i] for i in range(8, len(bottom) - 1) if bottom[i - 1] < bottom[i] >= bottom[i + 1]]
    check(len(peak) >= 2 and all(b < a for a, b in zip(peak, peak[1:])) and peak[0] < 0.6 * bottom[0],
          f"it bounces lower each time: rebound tops {', '.join(f'{p * 100:.1f}' for p in peak)} cm")
    check(-0.01 < bottom[-1] < 0.03, f"it ends on the ground: bottom {bottom[-1] * 100:.2f} cm")
    check(abs(vol / vol[0] - 1).max() < 0.15, f"volume kept within {abs(vol / vol[0] - 1).max():.1%}")
    drift = np.linalg.norm(np.array([x[:, :2].mean(0) for x in xs]) - xs[0][:, :2].mean(0), axis=1).max()
    check(drift < 0.02, f"it bounces straight up: sideways drift {drift * 100:.1f} cm")
    snapshot("ball", (1, 12, 16, 46), target=(0, 0, 0.2), dist=1.4)


def soft_and_cloth():
    """Soft bodies with cloth: a cloth falls on a soft cushion; it drapes over it and does not go into it."""
    sc = new_scene(41)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.1))
    cushion = bpy.context.active_object
    cushion.scale = (0.4, 0.4, 0.2)
    bpy.ops.object.transform_apply(scale=True)
    st = cushion.nedo_cloth
    st.soft_body, st.soft_stiffness, st.soft_resolution, st.soft_density = True, 20000.0, 10, 200.0
    cl = grid("Throw", size=0.7, n=28, loc=(0, 0, 0.35))
    select(cl, cushion)
    bake("cushion")
    end_cloth, end_cushion = world_at(cl, 41), world_at(cushion, 41)
    top = end_cushion[:, 2].max()
    over = (np.abs(end_cloth[:, 0]) < 0.15) & (np.abs(end_cloth[:, 1]) < 0.15)
    print(f"    cushion top {top:.3f} m (rest 0.200), cloth over it: min z {end_cloth[over, 2].min():.3f}")
    check(np.isfinite(end_cloth).all() and np.isfinite(end_cushion).all(), "the solve stays finite")
    check(end_cloth[over, 2].min() > top - 0.005, "the cloth lies on the cushion, not in it")
    check(0.17 < top < 0.205 and end_cushion[:, 2].min() > -0.01, f"the cushion rests on the ground: top {top:.3f}")
    hang = (np.abs(end_cloth[:, 0]) > 0.3) | (np.abs(end_cloth[:, 1]) > 0.3)
    check(end_cloth[hang, 2].mean() < 0.15, f"the cloth edges hang down: mean z {end_cloth[hang, 2].mean():.3f}")
    snapshot("cushion", (1, 15, 41), target=(0, 0, 0.15), dist=1.6)


def zero_gravity_no_self():
    """Gravity 0 and self collision off: a cloth at rest stays where it is."""
    sc = new_scene(21)
    sc.nedo.gravity, sc.nedo.self_collision, sc.nedo.damping = 0.0, False, 1.0
    cl = grid("Still", size=0.5, n=10, loc=(0, 0, 0.8))
    select(cl)
    bake("still")
    d = np.abs(world_at(cl, sc.frame_end) - world_at(cl, 1)).max()
    check(d < 1e-3, f"cloth stays still: max move {d * 1000:.3f} mm")


def errors_are_clear():
    """Bad input gives a clear error before any solver runs."""
    sc = new_scene(5)
    cl = grid("Bad", size=0.5, n=4)
    cl.nedo_cloth.pin_group = "Missing"
    select(cl)
    for setup, words in ((lambda: None, "vertex group 'Missing' not found"),
                         (lambda: setattr(sc.nedo, "query_radius", 0.005), "Contact search")):
        setup()
        try:
            nc.write_job(bpy.context, nc.cloth_objects(bpy.context), work / "bad")
            check(False, f"error for: {words}")
        except ValueError as err:
            check(words in str(err), f"clear error: {err}")
        cl.nedo_cloth.pin_group = ""


SCENARIOS = [drape_and_sew, attach_to_moving_body, pins_follow_animation, start_motion, rest_shape_shrink,
             per_object_material, material_maps, wind_flag, soft_pins, live_preview, tearing,
             plasticity, shape_keys, fast_collider, soft_body, soft_and_cloth, zero_gravity_no_self, errors_are_clear]
failed = []
for fn in SCENARIOS:
    if only and fn.__name__ not in only:
        continue
    print(f"== {fn.__name__} [{device}]: {fn.__doc__.splitlines()[0]}")
    try:
        fn()
    except Exception:  # noqa: BLE001 -- report every scenario, then fail at the end
        traceback.print_exc()
        failed.append(fn.__name__)
print("FEATURES FAILED: " + ", ".join(failed) if failed else "FEATURES ALL OK")
sys.exit(1 if failed else 0)
