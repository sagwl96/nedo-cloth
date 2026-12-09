"""Speed and quality: Blender's own cloth vs NeDO, on the same scenes from simple to complex.

blender -b --factory-startup -P tools/bench_vs_blender.py -- <out_dir> [METHOD,...] [scene ...]
Methods: BLENDER (Blender cloth, default settings), BLENDER_HQ (quality 15, collision quality 5, 5 mm
distances), NVIDIA, WEBGPU, CPU (NeDO through the installed add-on, default settings).
Writes <out_dir>/results.json, <out_dir>/results.md and <out_dir>/<scene>.png (last frame of each method).

Quality is measured on every 5th frame: how deep cloth vertices go into colliders and the ground, how many
cloth triangles cross each other (self-intersection), and how much the edges stretch.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import addon_utils
import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

args = sys.argv[sys.argv.index("--") + 1:]
OUT = Path(args[0])
METHODS = args[1].split(",") if len(args) > 1 else ["BLENDER", "BLENDER_HQ", "NVIDIA", "WEBGPU"]
ONLY = set(args[2:])
_mod = next(m for m in addon_utils.modules() if m.__name__.endswith("nedo_cloth"))
addon_utils.enable(_mod.__name__, default_set=True)
nc = sys.modules[_mod.__name__]
PREFS = bpy.context.preferences.addons[_mod.__name__].preferences
FRAMES = 60  # 2 s at 30 fps
COLORS = {"BLENDER": (0.85, 0.35, 0.2), "BLENDER_HQ": (0.85, 0.55, 0.2), "NVIDIA": (0.2, 0.55, 0.3),
          "WEBGPU": (0.2, 0.45, 0.75), "CPU": (0.5, 0.4, 0.7)}


# ---------------------------------------------------------------- scene building
def grid(name, n, size, z, xy=(0, 0)):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=n, y_segments=n, size=size / 2)
    bm.to_mesh(me)
    bm.free()
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    o.location = (*xy, z)
    return o


def collider(op, **kw):
    op(**kw)
    o = bpy.context.active_object
    o.data.shade_smooth()
    col = bpy.data.collections.get("Colliders") or bpy.data.collections.new("Colliders")
    if col.name not in bpy.context.scene.collection.children:
        bpy.context.scene.collection.children.link(col)
    for c in o.users_collection:
        c.objects.unlink(o)
    col.objects.link(o)
    return o


def drape_small():
    """1 cloth, 41x41 vertices, falls on a sphere."""
    collider(bpy.ops.mesh.primitive_uv_sphere_add, segments=64, ring_count=32, radius=0.3, location=(0, 0, 0.3))
    return [grid("Cloth", 40, 1.0, 0.75)]


def drape_large():
    """1 cloth, 129x129 vertices (16.6k), falls on a sphere."""
    collider(bpy.ops.mesh.primitive_uv_sphere_add, segments=64, ring_count=32, radius=0.3, location=(0, 0, 0.3))
    return [grid("Cloth", 128, 1.0, 0.75)]


def table():
    """1 cloth, 65x65, 1.4 m, falls on a round table and over its edge (folds, ground contact)."""
    collider(bpy.ops.mesh.primitive_cylinder_add, vertices=64, radius=0.4, depth=0.6, location=(0, 0, 0.3))
    return [grid("Cloth", 64, 1.4, 0.8)]


def two_layers():
    """2 cloths, 65x65 each, 4 cm apart, fall on a sphere (cloth on cloth contact)."""
    collider(bpy.ops.mesh.primitive_uv_sphere_add, segments=64, ring_count=32, radius=0.3, location=(0, 0, 0.3))
    return [grid("Lower", 64, 1.0, 0.72), grid("Upper", 64, 1.0, 0.76)]


def pile():
    """1 cloth, 97x97, 1.6 m, falls on a box, a sphere, a cone and a torus (many contacts, self contact)."""
    collider(bpy.ops.mesh.primitive_cube_add, size=0.35, location=(-0.3, -0.25, 0.175))
    collider(bpy.ops.mesh.primitive_uv_sphere_add, segments=48, ring_count=24, radius=0.2, location=(0.3, -0.2, 0.2))
    collider(bpy.ops.mesh.primitive_cone_add, vertices=48, radius1=0.2, depth=0.45, location=(0.25, 0.3, 0.225))
    collider(bpy.ops.mesh.primitive_torus_add, major_radius=0.2, minor_radius=0.06, location=(-0.3, 0.3, 0.06))
    return [grid("Cloth", 96, 1.6, 0.7)]


SCENES = [drape_small, drape_large, table, two_layers, pile]


def new_scene(build):
    bpy.ops.wm.read_homefile(use_empty=True)
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end, sc.render.fps = 1, FRAMES, 30
    floor = grid("Floor", 1, 10.0, 0.0)
    cloths = build()
    return sc, floor, cloths, list(bpy.data.collections["Colliders"].objects)


# ---------------------------------------------------------------- the two solvers
def run_blender(sc, floor, cloths, colliders, hq):
    # Blender's defaults (Cotton), with the collision distances below the edge length of these cloths (8-25 mm):
    # Blender's default self distance (15 mm) pushes neighbour vertices apart and crumples a fine cloth.
    # The mass stays Blender's default (0.3 kg per vertex): its stiffness and air damping are tuned for it
    # (a real 0.1 g per vertex floats down under the default air damping).
    for o in colliders + [floor]:
        o.modifiers.new("Collision", "COLLISION").settings.thickness_outer = 0.005
    for o in cloths:
        m = o.modifiers.new("Cloth", "CLOTH")
        m.point_cache.frame_start, m.point_cache.frame_end = 1, FRAMES
        cs, cc = m.settings, m.collision_settings
        cc.use_self_collision = True
        cc.distance_min, cc.self_distance_min = 0.005, 0.003
        if hq:  # more steps and stiffer springs: less stretch, steadier contacts
            cs.quality, cc.collision_quality = 15, 5
            cs.tension_stiffness = cs.compression_stiffness = cs.shear_stiffness = 80.0
    t = time.time()
    for f in range(1, FRAMES + 1):
        sc.frame_set(f)
    return time.time() - t


def run_nedo(sc, cloths, device):
    s = sc.nedo
    s.device, s.ground, s.colliders = device, True, bpy.data.collections["Colliders"]
    for o in bpy.context.view_layer.objects:
        o.select_set(o in cloths)
    bpy.context.view_layer.objects.active = cloths[0]
    bpy.context.view_layer.update()
    job = OUT / "jobs" / f"{sc['bench']}_{device}"
    start, _ = nc.write_job(bpy.context, cloths, job)
    cmd, env = nc.build_command(PREFS, job, device)
    t = time.time()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    seconds = time.time() - t
    if proc.returncode:
        raise RuntimeError(proc.stdout[-2000:] + proc.stderr[-2000:])
    nc.apply_result(cloths, job, start)
    return seconds


# ---------------------------------------------------------------- quality
def world_mesh(o):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = o.evaluated_get(dg)
    me = ev.to_mesh()
    co = np.array([o.matrix_world @ v.co for v in me.vertices])
    edges = np.array([e.vertices[:] for e in me.edges])
    me.calc_loop_triangles()
    tris = np.array([t.vertices[:] for t in me.loop_triangles])
    ev.to_mesh_clear()
    return co, edges, tris


def collider_trees():
    trees = []
    for o in bpy.data.collections["Colliders"].objects:
        co, _, tris = world_mesh(o)
        trees.append(BVHTree.FromPolygons([Vector(p) for p in co], tris.tolist()))
    return trees


def depth_inside(trees, co):
    """Depth of each vertex inside the colliders (0 when outside), and below the ground."""
    depth = np.maximum(-co[:, 2], 0.0)
    for tree in trees:
        for i, p in enumerate(co):
            hit = tree.find_nearest(Vector(p), 0.1)
            if hit[0] is not None:
                d = (Vector(p) - hit[0]).dot(hit[1])
                if d < 0:
                    depth[i] = max(depth[i], -d)
    return depth


def self_crossings(co, tris):
    """Pairs of triangles that cross each other (pairs that share a vertex do not count)."""
    tree = BVHTree.FromPolygons([Vector(p) for p in co], tris.tolist(), epsilon=0.0)
    pairs = tree.overlap(tree)
    sets = [set(t) for t in tris]
    return sum(1 for a, b in pairs if a < b and not sets[a] & sets[b])


def measure(cloths, rest):
    trees = collider_trees()
    worst = {"inside_max_mm": 0.0, "inside_verts": 0, "crossings": 0, "stretch_p99": 0.0, "stretch_max": 0.0}
    last = {}
    for f in sorted(set(range(1, FRAMES + 1, 5)) | {FRAMES}):
        bpy.context.scene.frame_set(f)
        meshes = [world_mesh(o) for o in cloths]
        co = np.concatenate([m[0] for m in meshes])
        off = np.cumsum([0] + [len(m[0]) for m in meshes])
        tris = np.concatenate([m[2] + off[k] for k, m in enumerate(meshes)])
        depth = depth_inside(trees, co)
        strain = np.concatenate([np.linalg.norm(m[0][m[1][:, 0]] - m[0][m[1][:, 1]], axis=1) / rest[k]
                                 for k, m in enumerate(meshes)])
        now = {"inside_max_mm": float(depth.max() * 1000), "inside_verts": int((depth > 0.001).sum()),
               "crossings": self_crossings(co, tris), "stretch_p99": float(np.percentile(strain, 99)),
               "stretch_max": float(strain.max())}
        if not np.isfinite(co).all():
            now["exploded"] = True
        worst = {k: max(worst.get(k, 0), v) for k, v in now.items()}
        last = now
    return worst, last


# ---------------------------------------------------------------- render
def render_last(path, label, cloths, color):
    sc = bpy.context.scene
    sc.frame_set(FRAMES)
    for o in cloths:
        o.color = (*color, 1)
        o.data.shade_smooth()
    for o in bpy.data.collections["Colliders"].objects:
        o.color = (0.55, 0.6, 0.7, 1)
    bpy.data.objects["Floor"].hide_render = True
    cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
    sc.collection.objects.link(cam)
    cam.data.type, cam.data.ortho_scale = "ORTHO", 2.4
    d = Vector((1.0, -1.4, 1.0)).normalized()
    cam.location = Vector((0, 0, 0.3)) + d * 20
    cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
    sc.camera = cam
    cu = bpy.data.curves.new("Label", "FONT")
    cu.body, cu.size = label, 0.09
    t = bpy.data.objects.new("Label", cu)
    sc.collection.objects.link(t)
    t.parent, t.location, t.color = cam, (-1.12, 0.62, -1.0), (0.1, 0.1, 0.1, 1)
    sc.render.engine = "BLENDER_WORKBENCH"
    sh = sc.display.shading
    sh.light, sh.color_type, sh.show_shadows, sh.show_cavity = "STUDIO", "OBJECT", True, True
    sc.world = bpy.data.worlds.new("W")
    sc.world.color = (0.96, 0.96, 0.97)
    sc.view_settings.view_transform = "Standard"
    sc.render.resolution_x, sc.render.resolution_y = 520, 420
    sc.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


# ---------------------------------------------------------------- main
OUT.mkdir(parents=True, exist_ok=True)
results = json.loads((OUT / "results.json").read_text()) if (OUT / "results.json").exists() else {}
for build in SCENES:
    name = build.__name__
    if ONLY and name not in ONLY:
        continue
    pngs = []
    for method in METHODS:
        print(f"== {name} [{method}]: {build.__doc__}", flush=True)
        sc, floor, cloths, colliders = new_scene(build)
        sc["bench"] = name
        rest = []
        for o in cloths:
            co = np.array([o.matrix_world @ v.co for v in o.data.vertices])
            ed = np.array([e.vertices[:] for e in o.data.edges])
            rest.append(np.linalg.norm(co[ed[:, 0]] - co[ed[:, 1]], axis=1))
        try:
            if method.startswith("BLENDER"):
                seconds = run_blender(sc, floor, cloths, colliders, method == "BLENDER_HQ")
            else:
                seconds = run_nedo(sc, cloths, method)
            worst, last = measure(cloths, rest)
            r = {"seconds": round(seconds, 2), "ms_per_frame": round(seconds / FRAMES * 1000, 1),
                 "vertices": sum(len(o.data.vertices) for o in cloths), "worst": worst, "last": last}
            png = OUT / f"{name}_{method}.png"
            render_last(png, method.replace("_", " "), cloths, COLORS[method])
            pngs.append(png)
        except Exception as err:  # noqa: BLE001 -- record it, go on with the other runs
            import traceback
            traceback.print_exc()
            r = {"error": str(err)[-500:]}
        print("  ", json.dumps(r), flush=True)
        results.setdefault(name, {})[method] = r
        (OUT / "results.json").write_text(json.dumps(results, indent=1))
    if pngs:
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *sum([["-i", str(p)] for p in pngs], []),
                        "-filter_complex", f"hstack=inputs={len(pngs)}" if len(pngs) > 1 else "null",
                        str(OUT / f"{name}.png")], check=True)

rows = ["| Scene | Method | Verts | Time (s) | ms/frame | Max depth in colliders (mm) | Verts >1 mm inside "
        "| Self crossings (worst) | Stretch p99 / max |", "|" + "---|" * 9]
for name, per in results.items():
    for method, r in per.items():
        if "error" in r:
            rows.append(f"| {name} | {method} | | error | | | | | |")
            continue
        w = r["worst"]
        rows.append(f"| {name} | {method} | {r['vertices']} | {r['seconds']} | {r['ms_per_frame']} | "
                    f"{w['inside_max_mm']:.1f} | {w['inside_verts']} | {w['crossings']} | "
                    f"{w['stretch_p99']:.3f} / {w['stretch_max']:.3f} |")
(OUT / "results.md").write_text("\n".join(rows) + "\n")
print("\n".join(rows))
print("BENCH DONE")
