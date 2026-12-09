"""Headless bakes through the installed NeDO Cloth extension: one scenario per add-on feature.

blender -b --factory-startup -P tests/blender_features.py -- <work_dir> <device> [--gif] [scenario ...]
Each scenario builds a small scene, runs the add-on's own job writer + solver command + cache import
(the modal operator needs a window, so its steps are called directly) and checks the result.
--gif also renders each passing scenario to <work_dir>/<scenario>.gif (Workbench + ffmpeg): the README GIFs.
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
gif = "--gif" in args
only = set(args[2:]) - {"--gif"}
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


def render_gif(name, seconds_per_frame=1 / 30):
    """Workbench render of the scene range from a camera that frames every mesh, then a looping GIF."""
    import shutil
    sc = bpy.context.scene
    meshes = [o for o in sc.objects if o.type == "MESH"]
    sc.frame_set(sc.frame_start)
    pts = np.concatenate([np.array([o.matrix_world @ v.co for v in o.data.vertices]) for o in meshes])
    sc.frame_set(sc.frame_end)
    pts = np.concatenate([pts] + [world_at(o, sc.frame_end) for o in meshes if nc.CACHE_MOD in o.modifiers])
    if sc.nedo.ground:
        bpy.ops.mesh.primitive_plane_add(size=3, location=(pts[:, 0].mean(), pts[:, 1].mean(), 0))
        floor = bpy.context.active_object
        floor.color = (0.55, 0.55, 0.58, 1)
    cloth = {o.name for o in meshes if nc.CACHE_MOD in o.modifiers}
    for o in meshes:
        o.data.shade_smooth()
        o.color = (0.93, 0.45, 0.2, 1) if o.name in cloth else (0.35, 0.55, 0.85, 1)
    lo, hi = pts.min(0), pts.max(0)
    centre, size = (lo + hi) / 2, float(np.linalg.norm(hi - lo))
    cam_data = bpy.data.cameras.new("Cam")
    cam_data.type, cam_data.ortho_scale = "ORTHO", size * 1.05
    cam = bpy.data.objects.new("Cam", cam_data)
    sc.collection.objects.link(cam)
    direction = np.array([1.0, -1.6, 0.9]) / np.linalg.norm([1.0, -1.6, 0.9])
    cam.location = centre + direction * size * 3
    track = cam.constraints.new("TRACK_TO")
    target = bpy.data.objects.new("Target", None)
    sc.collection.objects.link(target)
    target.location = centre
    track.target, track.track_axis, track.up_axis = target, "TRACK_NEGATIVE_Z", "UP_Y"
    sc.camera = cam
    sc.render.engine = "BLENDER_WORKBENCH"
    sh = sc.display.shading
    sh.light, sh.color_type, sh.show_cavity, sh.show_shadows = "STUDIO", "OBJECT", True, True
    sh.cavity_type = "WORLD"
    sc.display.shading.show_object_outline = True
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 560, 400, 100
    sc.render.film_transparent = False
    frames = work / f"{name}_frames"
    shutil.rmtree(frames, ignore_errors=True)
    sc.render.filepath = str(frames / "f_")
    sc.render.image_settings.file_format = "PNG"
    bpy.ops.render.render(animation=True)
    fps = round(1 / seconds_per_frame)
    out = work / f"{name}.gif"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(fps), "-i", str(frames / "f_%04d.png"),
                    "-vf", "split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer",
                    "-loop", "0", str(out)], check=True)
    shutil.rmtree(frames, ignore_errors=True)
    print(f"  gif {out} ({out.stat().st_size // 1024} KB)")


SCENARIOS = [drape_and_sew, attach_to_moving_body, pins_follow_animation, start_motion, rest_shape_shrink,
             per_object_material, zero_gravity_no_self, errors_are_clear]
failed = []
for fn in SCENARIOS:
    if only and fn.__name__ not in only:
        continue
    print(f"== {fn.__name__} [{device}]: {fn.__doc__.splitlines()[0]}")
    try:
        fn()
        if gif and fn is not errors_are_clear:
            render_gif(fn.__name__)
    except Exception:  # noqa: BLE001 -- report every scenario, then fail at the end
        traceback.print_exc()
        failed.append(fn.__name__)
print("FEATURES FAILED: " + ", ".join(failed) if failed else "FEATURES ALL OK")
sys.exit(1 if failed else 0)
