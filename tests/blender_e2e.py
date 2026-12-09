"""Headless end-to-end bake through the installed NeDO Cloth extension.

blender -b --factory-startup -P tests/blender_e2e.py -- <job_dir> <device>
Builds a 1 m plane over a sphere plus a second cloth object (two panels sewn by loose edges), runs the add-on's own job writer + solver command + PC2 import
(the modal operator needs a window, so its three steps are called directly), checks the result.
"""
import subprocess
import sys
import time
from pathlib import Path

import addon_utils
import bpy
import numpy as np

job, device = Path(sys.argv[sys.argv.index("--") + 1]), sys.argv[sys.argv.index("--") + 2]
mod = next(m for m in addon_utils.modules() if m.__name__.endswith("nedo_cloth"))
addon_utils.enable(mod.__name__, default_set=True)
nc = sys.modules[mod.__name__]

bpy.ops.wm.read_homefile(use_empty=True)
sc = bpy.context.scene
sc.frame_start, sc.frame_end, sc.render.fps = 1, 31, 30
bpy.ops.mesh.primitive_grid_add(x_subdivisions=24, y_subdivisions=24, size=1.0, location=(0, 0, 0.8))
cloth = bpy.context.active_object
cloth.name = "Cloth"
col = bpy.data.collections.new("Colliders")
sc.collection.children.link(col)
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.3, location=(0, 0, 0.35))
sphere = bpy.context.active_object
for c in sphere.users_collection:
    c.objects.unlink(sphere)
col.objects.link(sphere)

# Second cloth object: two 0.4 m panels 0.1 m apart in x, sewn along their facing borders by loose edges.
n = 9
u = np.linspace(0, 0.4, n)
grid = np.array([(x, y, 0.0) for x in u for y in u])
quads = [(i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1) for i in range(n - 1) for j in range(n - 1)]
verts = np.concatenate((grid - [0.45, 0.2, 0], grid + [0.05, -0.2, 0]))
faces = quads + [tuple(v + n * n for v in q) for q in quads]
seam = [((n - 1) * n + j, n * n + j) for j in range(n)]  # right border of panel A -> left border of panel B
me2 = bpy.data.meshes.new("Sewn")
me2.from_pydata(verts.tolist(), seam, faces)
sewn = bpy.data.objects.new("Sewn", me2)
sewn.location = (0, 0, 1.0)
sc.collection.objects.link(sewn)
for o in (cloth, sewn, sphere):
    o.select_set(o is not sphere)
bpy.context.view_layer.objects.active = cloth
bpy.context.view_layer.update()

s = sc.nedo
s.colliders, s.device, s.substeps = col, device, 10
prefs = bpy.context.preferences.addons[mod.__name__].preferences
objs = nc.cloth_objects(bpy.context)
assert [o.name for o in objs] == ["Cloth", "Sewn"], [o.name for o in objs]
start = nc.write_job(bpy.context, objs, job)
with np.load(job / "garment.npz") as g:
    assert len(g["stitch_indices"]) == n and set(np.unique(g["component_id"])) == {0, 1}
cmd, env = nc.build_command(prefs, job, device)
t = time.time()
proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
print(proc.stdout[-2000:], proc.stderr[-2000:])
assert proc.returncode == 0, proc.returncode
print(f"solver wall {time.time() - t:.1f} s")
frames = nc.apply_result(objs, job, start)

sc.frame_set(sc.frame_end)
dg = bpy.context.evaluated_depsgraph_get()
me = cloth.evaluated_get(dg).to_mesh()
co = np.array([cloth.matrix_world @ v.co for v in me.vertices])
d = np.linalg.norm(co - np.array(sphere.location), axis=1)
me2 = sewn.evaluated_get(dg).to_mesh()
co2 = np.array([sewn.matrix_world @ v.co for v in me2.vertices])
gap = max(np.linalg.norm(co2[a] - co2[b]) for a, b in seam)
print(f"seam gap at end {gap:.4f} m (start 0.1)")
assert np.isfinite(co2).all() and gap < 0.01
print(f"E2E OK: {frames} frames, {len(co)} verts, z {co[:, 2].min():.3f}..{co[:, 2].max():.3f}, "
      f"min dist to sphere centre {d.min():.4f} (radius 0.3), finite {np.isfinite(co).all()}")
assert np.isfinite(co).all() and co[:, 2].max() < 0.79 and d.min() > 0.29
