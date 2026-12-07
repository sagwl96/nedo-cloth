"""Headless end-to-end bake through the installed NeDO Cloth extension.

blender -b --factory-startup -P tests/blender_e2e.py -- <job_dir> <device>
Builds a 1 m plane over a sphere, runs the add-on's own job writer + solver command + PC2 import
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
bpy.context.view_layer.objects.active = cloth

s = sc.nedo
s.colliders, s.device, s.substeps = col, device, 10
prefs = bpy.context.preferences.addons[mod.__name__].preferences
start = nc.write_job(bpy.context, cloth, job)
cmd, env = nc.build_command(prefs, job, device)
t = time.time()
proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
print(proc.stdout[-2000:], proc.stderr[-2000:])
assert proc.returncode == 0, proc.returncode
print(f"solver wall {time.time() - t:.1f} s")
n = nc.apply_result(cloth, job, start)

sc.frame_set(sc.frame_end)
dg = bpy.context.evaluated_depsgraph_get()
me = cloth.evaluated_get(dg).to_mesh()
co = np.array([cloth.matrix_world @ v.co for v in me.vertices])
d = np.linalg.norm(co - np.array(sphere.location), axis=1)
print(f"E2E OK: {n} frames, {len(co)} verts, z {co[:, 2].min():.3f}..{co[:, 2].max():.3f}, "
      f"min dist to sphere centre {d.min():.4f} (radius 0.3), finite {np.isfinite(co).all()}")
assert np.isfinite(co).all() and co[:, 2].max() < 0.79 and d.min() > 0.29
