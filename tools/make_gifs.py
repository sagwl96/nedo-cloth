"""Make the README GIFs: one designed scene per feature, baked through the installed add-on, Workbench render.

blender -b --factory-startup -P tools/make_gifs.py -- <out_dir> <NVIDIA|WEBGPU|CPU> [scene ...]
Writes <out_dir>/<scene>.gif (and the bake jobs in <out_dir>/jobs). Needs ffmpeg on PATH.
"""
import shutil
import subprocess
import sys
import time
from pathlib import Path

import addon_utils
import bpy
import numpy as np
from mathutils import Vector

args = sys.argv[sys.argv.index("--") + 1:]
OUT, DEVICE, ONLY = Path(args[0]), args[1], set(args[2:])
_mod = next(m for m in addon_utils.modules() if m.__name__.endswith("nedo_cloth"))
addon_utils.enable(_mod.__name__, default_set=True)
nc = sys.modules[_mod.__name__]
PREFS = bpy.context.preferences.addons[_mod.__name__].preferences
RES = (640, 400)

COLORS = {"cloth": (0.92, 0.42, 0.18), "teal": (0.12, 0.62, 0.62), "collider": (0.42, 0.52, 0.68),
          "floor": (1.0, 1.0, 1.0), "text": (0.12, 0.12, 0.14), "pole": (0.35, 0.35, 0.38),
          "pink": (0.93, 0.50, 0.62), "blue": (0.20, 0.36, 0.72), "brown": (0.50, 0.30, 0.16),
          "cream": (0.95, 0.88, 0.74), "red": (0.80, 0.15, 0.20),
          "yellow": (0.98, 0.76, 0.18), "bar": (1.0, 1.0, 1.0), "thread": (0.08, 0.08, 0.10)}


# ---------------------------------------------------------------- scene helpers
def new_scene(frames, ground=True, interpolation="LINEAR"):
    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.context.preferences.edit.keyframe_new_interpolation_type = interpolation
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end, sc.render.fps = 1, frames, 30
    s = sc.nedo
    s.device, s.ground, s.iterations, s.collider_thickness = DEVICE, ground, 30, 0.004
    sc.world = bpy.data.worlds.new("World")
    sc.world.color = (0.94, 0.94, 0.96)
    if ground:
        floor = mesh("Floor", *grid_mesh(2, 2, 8.0, 8.0), color="floor")
        floor.data.shade_flat()
        floor.hide_render = True  # still in the bake (ground); Workbench lights it grey, the plain world reads better
    return sc


def material(color):
    m = bpy.data.materials.get(color) or bpy.data.materials.new(color)
    m.diffuse_color = (*COLORS[color], 1.0)
    return m


def mesh(name, verts, faces, edges=(), color="cloth", face_colors=None, smooth=True):
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(verts, float).tolist(), [tuple(map(int, e)) for e in edges],
                   [tuple(map(int, f)) for f in faces])
    me.update()
    if face_colors is None:
        me.materials.append(material(color))
    else:
        names = sorted(set(face_colors))
        for n in names:
            me.materials.append(material(n))
        me.polygons.foreach_set("material_index", [names.index(c) for c in face_colors])
    if smooth:
        me.shade_smooth()
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    return o


def grid_mesh(nx, ny, sx, sy):
    """(nx+1) x (ny+1) vertices in the XY plane, centred; index of (i, j) is i * (ny + 1) + j."""
    x, y = np.meshgrid(np.linspace(-sx / 2, sx / 2, nx + 1), np.linspace(-sy / 2, sy / 2, ny + 1), indexing="ij")
    verts = np.stack((x.ravel(), y.ravel(), np.zeros(x.size)), 1)
    k = lambda i, j: i * (ny + 1) + j  # noqa: E731
    faces = [(k(i, j), k(i + 1, j), k(i + 1, j + 1), k(i, j + 1)) for i in range(nx) for j in range(ny)]
    return verts, faces


def collider(op, color="collider", **kw):
    op(**kw)
    o = bpy.context.active_object
    o.data.shade_smooth()
    for p in o.data.polygons:  # flat caps on cylinders
        p.use_smooth = len(p.vertices) <= 4
    o.data.materials.append(material(color))
    col = bpy.data.collections.get("Colliders") or bpy.data.collections.new("Colliders")
    if col.name not in bpy.context.scene.collection.children:
        bpy.context.scene.collection.children.link(col)
    for c in o.users_collection:
        c.objects.unlink(o)
    col.objects.link(o)
    bpy.context.scene.nedo.colliders = col
    return o


def sphere(r, loc):
    return collider(bpy.ops.mesh.primitive_uv_sphere_add, segments=96, ring_count=48, radius=r, location=loc)


def cylinder(r, depth, loc, **kw):
    return collider(bpy.ops.mesh.primitive_cylinder_add, vertices=96, radius=r, depth=depth, location=loc, **kw)


def group(obj, name, ids):
    obj.vertex_groups.new(name=name).add([int(i) for i in ids], 1.0, "REPLACE")
    return name


def bake(name, cloths):
    for o in bpy.context.view_layer.objects:
        o.select_set(o in cloths)
    bpy.context.view_layer.objects.active = cloths[0]
    bpy.context.view_layer.update()
    job = OUT / "jobs" / name
    start, warnings = nc.write_job(bpy.context, cloths, job)
    for w in warnings:
        print(f"  warning: {w}")
    cmd, env = nc.build_command(PREFS, job, bpy.context.scene.nedo.device)
    t = time.time()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(proc.stdout[-3000:] + proc.stderr[-3000:])
    frames, _ = nc.apply_result(cloths, job, start)
    for o in cloths:  # display only: smooth the low-resolution bake (after the cache, as a user would)
        o.modifiers.new("Smooth", "SUBSURF").levels = 1
        o.modifiers.new("Thickness", "SOLIDIFY").thickness = 0.003  # both sides lit in Workbench
    print(f"  {name}: solver {time.time() - t:.1f} s, {frames} frames, "
          f"{sum(len(o.data.vertices) for o in cloths)} cloth vertices")


def threads(obj, radius=0.0025):
    """Display only: draw the loose edges (the stitches) as dark threads, right after the bake cache."""
    ng = bpy.data.node_groups.new("Threads", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    nodes, link = ng.nodes, ng.links.new
    gin, gout = nodes.new("NodeGroupInput"), nodes.new("NodeGroupOutput")
    faces = nodes.new("GeometryNodeInputMeshEdgeNeighbors")
    loose = nodes.new("FunctionNodeCompare")
    loose.data_type, loose.operation = "INT", "EQUAL"
    link(faces.outputs["Face Count"], next(s for s in loose.inputs if s.name == "A" and s.type == "INT"))
    curve = nodes.new("GeometryNodeMeshToCurve")
    link(gin.outputs[0], curve.inputs["Mesh"])
    link(loose.outputs["Result"], curve.inputs["Selection"])
    circle = nodes.new("GeometryNodeCurvePrimitiveCircle")
    circle.inputs["Resolution"].default_value, circle.inputs["Radius"].default_value = 8, radius
    tube = nodes.new("GeometryNodeCurveToMesh")
    link(curve.outputs[0], tube.inputs["Curve"])
    link(circle.outputs["Curve"], tube.inputs["Profile Curve"])
    paint = nodes.new("GeometryNodeSetMaterial")
    paint.inputs["Material"].default_value = material("thread")
    link(tube.outputs[0], paint.inputs["Geometry"])
    join = nodes.new("GeometryNodeJoinGeometry")
    link(paint.outputs[0], join.inputs[0])
    link(gin.outputs[0], join.inputs[0])
    link(join.outputs[0], gout.inputs[0])
    mods = obj.modifiers
    mods.new("Threads", "NODES").node_group = ng
    cache = next(i for i, m in enumerate(mods) if m.name not in ("Smooth", "Thickness", "Threads"))
    mods.move(len(mods) - 1, cache + 1)


def camera(centre, direction, width, caption, labels=()):
    """Orthographic camera looking at `centre` from `direction`, `width` metres wide, with a caption and
    optional (text, world point) labels in screen space."""
    sc = bpy.context.scene
    cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    sc.collection.objects.link(cam)
    cam.data.type, cam.data.ortho_scale, cam.data.clip_end = "ORTHO", width, 100
    d = Vector(direction).normalized()
    cam.location = Vector(centre) + d * 20
    cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
    sc.camera = cam
    height, band = width * RES[1] / RES[0], width * 0.09
    cam.location += cam.matrix_world.to_quaternion() @ Vector((0, band / 2, 0))  # centre under the caption bar
    bpy.context.view_layer.update()

    def text(body, x, y, size, align="LEFT"):
        cu = bpy.data.curves.new("Text", "FONT")
        cu.body, cu.size, cu.align_x = body, size, align
        cu.materials.append(material("text"))
        t = bpy.data.objects.new("Text", cu)
        sc.collection.objects.link(t)
        t.parent = cam
        t.location = (x, y, -1.0)

    bar = mesh("CaptionBar", [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [(0, 1, 2, 3)], color="bar")
    bar.parent, bar.location, bar.scale = cam, (0, height / 2 - band / 2, -1.01), (width / 2, band / 2, 1)
    text(caption, -width * 0.47, height / 2 - band * 0.68, width * 0.042)
    inv = cam.matrix_world.inverted()
    for body, point in labels:
        local = inv @ Vector(point)
        text(body, local.x, local.y, width * 0.032, "CENTER")


def render(name, last=True):
    """Render the scene range and append it to the GIF's frames; `last` encodes the GIF."""
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_WORKBENCH"
    sh = sc.display.shading
    sh.light, sh.color_type = "STUDIO", "MATERIAL"
    sh.show_shadows, sh.show_cavity, sh.show_specular_highlight, sh.show_object_outline = True, True, True, False
    sh.cavity_type, sh.shadow_intensity = "BOTH", 0.35
    sc.display.light_direction = (0.35, -0.45, 0.82)
    sc.display.render_aa = "16"
    sc.view_settings.view_transform = "Standard"  # true colours: AgX/Filmic turn the white floor grey
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = *RES, 100
    frames, tmp = OUT / f"{name}_frames", OUT / f"{name}_frames" / "tmp"
    sc.render.filepath = str(tmp / "f_")
    sc.render.image_settings.file_format = "PNG"
    bpy.ops.render.render(animation=True)
    done = len(list(frames.glob("*.png")))  # an earlier part of the same GIF (see pillow)
    for k, png in enumerate(sorted(tmp.glob("*.png")), done):
        png.rename(frames / f"{k:05d}.png")
    tmp.rmdir()
    if not last:
        return
    gif = OUT / f"{name}.gif"
    hold = "tpad=start_mode=clone:start_duration=1:stop_mode=clone:stop_duration=0.8,"  # still first and last frames
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "30", "-i", str(frames / "%05d.png"),
                    "-vf", hold + "split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];"
                    "[b][p]paletteuse=dither=sierra2_4a:diff_mode=rectangle", "-loop", "0", str(gif)], check=True)
    shutil.rmtree(frames)
    print(f"  {gif} {gif.stat().st_size // 1024} KB")


# ---------------------------------------------------------------- scenes
def drape():
    """A cloth falls on a sphere."""
    new_scene(60)
    sphere(0.3, (0, 0, 0.3))
    cloth = mesh("Cloth", *grid_mesh(64, 64, 1.2, 1.2))
    cloth.location.z = 0.72
    bake("drape", [cloth])
    camera((0, 0, 0.3), (1.0, -1.5, 0.95), 2.2, "A cloth drapes over a sphere")


def sewing():
    """A sleeve pattern: two panels placed around an arm (as garment tools place patterns), sewn along both
    side seams by loose edges."""
    sc = new_scene(60)
    sc.render.fps = 60  # 2x slow motion (the GIF plays at 30 fps): the seams close in a fraction of a second
    sc.nedo.substeps = 5  # 300 solver steps per second, as the model was trained
    sc.nedo.gravity, sc.nedo.stitch = 0.0, 15.0  # no gravity: the sleeve stays put; soft stitches
    cylinder(0.15, 0.9, (0, 0, 0.45))
    r, span, h, nu, nv = 0.19, np.radians(150), 0.36, 40, 26  # each panel wraps 150 deg: 30 deg open seams
    v, f = grid_mesh(nu, nv, 1.0, h)
    n = len(v)
    a = -np.pi / 2 + v[:, 0] * span  # front panel centred on -Y (towards the camera)
    front = np.stack((r * np.cos(a), r * np.sin(a), v[:, 1] + 0.62), 1)
    back = front * [1, -1, 1]
    faces = list(f) + [tuple(reversed([i + n for i in q])) for q in f]  # both normals point outward
    side = [(i, j) for i in (0, nu) for j in range(nv + 1)]
    k = lambda i, j: i * (nv + 1) + j  # noqa: E731
    seam = [(k(i, j), k(i, j) + n) for i, j in side]  # front edge vertex sewn to the back one: a loose edge
    sleeve = mesh("Sleeve", np.concatenate((front, back)), faces, seam,
                  face_colors=["teal"] * len(f) + ["cloth"] * len(f))
    bake("sewing", [sleeve])
    threads(sleeve)
    camera((0, 0, 0.55), (1.0, -0.7, 0.5), 1.5, "Sewing: loose edges sew two panels into a sleeve")


def attach():
    """A skirt whose waistband is attached to swaying hips."""
    new_scene(90, ground=False, interpolation="BEZIER")
    hips = cylinder(0.16, 0.5, (0, 0, 1.0))
    for f, x, rz in ((1, 0.0, 0.0), (20, 0.2, 0.5), (50, -0.2, -0.5), (80, 0.2, 0.5), (90, 0.12, 0.3)):
        hips.location.x, hips.rotation_euler.z = x, rz
        hips.keyframe_insert("location", index=0, frame=f)
        hips.keyframe_insert("rotation_euler", index=2, frame=f)
    seg, rings = 72, 26
    t = np.linspace(0, 1, rings + 1)  # 0 = waist, 1 = hem
    verts = [((0.18 + 0.16 * ti) * np.cos(a), (0.18 + 0.16 * ti) * np.sin(a), 1.15 - 0.42 * ti)
             for a in np.linspace(0, 2 * np.pi, seg, endpoint=False) for ti in t]
    k = lambda i, j: (i % seg) * (rings + 1) + j  # noqa: E731
    faces = [(k(i, j), k(i, j + 1), k(i + 1, j + 1), k(i + 1, j)) for i in range(seg) for j in range(rings)]
    skirt = mesh("Skirt", verts, faces, color="red")
    skirt.nedo_cloth.attach_group = group(skirt, "Waistband", [k(i, 0) for i in range(seg)])
    bake("attach", [skirt])
    camera((0, 0, 0.9), (0.15, -1.0, 0.35), 1.65, "Attach group: the waistband moves with the hips")


def pins():
    """A flag carried in a circle: its pinned edge follows the animation of a parent empty."""
    new_scene(90)
    carrier = bpy.data.objects.new("Carrier", None)
    bpy.context.scene.collection.objects.link(carrier)
    for f, rz in ((1, 0.0), (61, 2 * np.pi), (121, 4 * np.pi)):
        carrier.rotation_euler.z = rz
        carrier.keyframe_insert("rotation_euler", index=2, frame=f)
    v, faces = grid_mesh(48, 32, 0.6, 0.4)
    v = np.stack((np.zeros(len(v)), v[:, 0] - 0.3, v[:, 1] - 0.2), 1)  # YZ plane, pole edge at y = 0
    flag = mesh("Flag", v, faces, color="yellow")
    ring = mesh("Path", *ring_mesh(0.45, 0.012), color="pole")  # the circle the pole walks on
    ring.location.z = 0.002
    flag.parent, flag.location = carrier, (0.45, 0, 1.25)
    flag.nedo_cloth.pin_group = group(flag, "Pole", np.flatnonzero(v[:, 1] > -1e-6))
    flag.nedo_cloth.pins_follow = True
    pole = mesh("Pole", *cylinder_mesh(0.012, 1.45), color="pole")
    pole.parent, pole.location = flag, (0, 0, -0.52)
    bake("pins", [flag])
    camera((0, 0, 0.95), (0.5, -0.9, 1.0), 3.6, "Pins follow animation: a flag carried in a circle")


def ring_mesh(r, w, n=128):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    verts = [(rr * np.cos(t), rr * np.sin(t), 0) for t in a for rr in (r - w, r + w)]
    faces = [(2 * i, 2 * ((i + 1) % n), 2 * ((i + 1) % n) + 1, 2 * i + 1) for i in range(n)]
    return verts, faces


def cylinder_mesh(r, depth, n=24):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    verts = [(r * np.cos(t), r * np.sin(t), z) for z in (-depth / 2, depth / 2) for t in a]
    faces = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    return verts, faces


def motion():
    """A towel thrown with a spin onto a table: Start with object motion."""
    new_scene(60)
    cylinder(0.36, 0.45, (0.6, 0, 0.225))
    towel = mesh("Towel", *grid_mesh(48, 48, 0.85, 0.85), color="cream")
    for f, loc, ry in ((1, (-0.8, 0, 0.55), 0.0), (2, (-0.715, 0, 0.64), -0.05)):
        towel.location, towel.rotation_euler.y = loc, ry
        towel.keyframe_insert("location", frame=f)
        towel.keyframe_insert("rotation_euler", index=1, frame=f)
    towel.nedo_cloth.use_motion = True
    bake("motion", [towel])
    camera((-0.1, 0, 0.4), (0.25, -1.0, 0.45), 2.6, "Start with object motion: a towel thrown onto a table")


def pillow():
    """Two squares are sewn together all round, then a domed rest shape key puffs them up into a pillow.

    Two bakes, as a user would do it: the rest shape acts from the first frame, so with one bake the squares
    would start to puff up while the seam is still open."""
    n, size, h, gap = 30, 0.5, 0.12, 0.1
    v, f = grid_mesh(n, n, size, size)
    nv = len(v)
    bump = np.c_[0 * v[:, :2], np.cos(np.pi * v[:, 0] / size) * np.cos(np.pi * v[:, 1] / size)]
    faces = [tuple(reversed(q)) for q in f] + [tuple(i + nv for i in q) for q in f]
    ij = np.array([(i, j) for i in range(n + 1) for j in range(n + 1)])
    border = np.flatnonzero((ij == 0).any(1) | (ij == n).any(1))
    seam = [(b + nv, b) for b in border]  # each top border vertex sewn to the one below it
    seam_ids = list(border) + [b + nv for b in border]
    colors = ["pink"] * len(f) + ["cream"] * len(f)
    caption = "Sewing, then rest shape: two squares become a pillow"

    def cloth(co, pinned):
        sc = bpy.context.scene
        sc.nedo.gravity, sc.nedo.damping, sc.nedo.iterations = 0.0, 3.0, 40
        o = mesh("Pillow", co, faces, seam, face_colors=colors)
        st = o.nedo_cloth  # a tight weave: keeps its (domed) size; some bending smooths the wrinkles
        st.stretch, st.shear, st.bend = 50.0, 50.0, 0.002
        if pinned:
            st.pin_group = group(o, "Seam", seam_ids)
        return o

    # 1. Sew with the stitches (loose edges), as in the sleeve GIF: soft stitches, 2x slow motion.
    #    Rest shape: the start shape.
    sc = new_scene(50, ground=False)
    sc.render.fps, sc.nedo.substeps = 60, 5  # 2x slow motion (the GIF plays at 30 fps); 300 solver steps a second
    # 20 % of the dome at the start sets the bulge direction (the border has none: cos = 0 there)
    start = np.concatenate((v + [0, 0, 0.5 - gap / 2] - 0.2 * h * bump, v + [0, 0, 0.5 + gap / 2] + 0.2 * h * bump))
    pil = cloth(start, pinned=False)
    sc.nedo.stitch = 15.0
    bake("pillow_sew", [pil])
    threads(pil)
    camera((0, 0, 0.5), (1.0, -1.3, 0.55), 1.0, caption)
    render("pillow", last=False)
    sc = bpy.context.scene
    sc.frame_set(sc.frame_end)
    for m in pil.modifiers:  # the baked cloth itself, not its display modifiers
        m.show_viewport = m.name not in ("Smooth", "Thickness", "Threads")
    me = pil.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    sewn = np.array([pil.matrix_world @ p.co for p in me.vertices])
    pil.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh_clear()

    # 2. Puff up. Start from the sewn cloth; the rest shape is a dome on each square. The seam stays pinned
    #    (else the rim twists to a saddle).
    new_scene(60, ground=False)
    pil = cloth(sewn, pinned=True)
    pil.shape_key_add(name="Basis")
    key = pil.shape_key_add(name="Pillow", from_mix=False)
    key.data.foreach_set("co", np.concatenate((v + [0, 0, 0.5] - h * bump, v + [0, 0, 0.5] + h * bump)).ravel())
    key.value = 0.0  # the rest shape is the dome; the start is the sewn cloth
    pil.nedo_cloth.rest_shape = "Pillow"
    bake("pillow_puff", [pil])
    threads(pil)
    camera((0, 0, 0.5), (1.0, -1.3, 0.55), 1.0, caption)


def materials():
    """The same square on three tables with three presets."""
    new_scene(60)
    cloths = []
    for x, preset, color in ((-0.75, "LIGHT", "pink"), (0.0, "HEAVY", "blue"), (0.75, "STIFF", "brown")):
        cylinder(0.13, 0.5, (x, 0, 0.25))
        o = mesh(preset.title(), *grid_mesh(50, 50, 0.66, 0.66), color=color)
        o.location = (x, 0, 0.75)
        o.nedo_cloth.preset = preset
        cloths.append(o)
    bake("materials", cloths)
    labels = [(nc.PRESETS[p][0], (x, -0.45, 0.0)) for x, p in ((-0.75, "LIGHT"), (0.0, "HEAVY"), (0.75, "STIFF"))]
    camera((0, 0, 0.35), (0.0, -1.0, 0.5), 2.5, "Material presets on the same square", labels)


SCENES = [drape, sewing, attach, pins, motion, pillow, materials]
OUT.mkdir(parents=True, exist_ok=True)
failed = []
for fn in SCENES:
    if ONLY and fn.__name__ not in ONLY:
        continue
    print(f"== {fn.__name__}: {fn.__doc__}")
    try:
        shutil.rmtree(OUT / f"{fn.__name__}_frames", ignore_errors=True)
        fn()
        render(fn.__name__)
    except Exception as err:  # noqa: BLE001 -- make the other GIFs, then fail
        import traceback
        traceback.print_exc()
        failed.append(f"{fn.__name__}: {err}")
print("GIFS FAILED: " + "; ".join(failed) if failed else "GIFS OK")
sys.exit(1 if failed else 0)
