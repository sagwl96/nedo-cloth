"""GUI test of the installed add-on in a real Blender window (not -b): the buttons' operators run as a click runs them
(INVOKE in the Properties editor), Esc is a real key event, and every step leaves a screenshot.

Run (Linux, a display or Xvfb; the add-on installed from its zip):
  blender --enable-event-simulate -P tests/blender_gui.py -- <out dir> <add-on zip> [WEBGPU|NVIDIA]
(use an empty profile, BLENDER_USER_RESOURCES=<empty dir>: the test installs the zip as Install from Disk does)
Writes <out>/report.txt and <out>/*.png (<out>/bake_*/ for the frames of each bake); exits 1 on a failure.
"""
import os
import sys
import time
import traceback
from pathlib import Path

import bpy
import numpy as np

args = sys.argv[sys.argv.index("--") + 1:]
OUT, ZIP, DEVICE = Path(args[0]), Path(args[1]), (args[2] if len(args) > 2 else "WEBGPU")
OUT.mkdir(parents=True, exist_ok=True)
lines, failed, errors = [], [], []
MODULE = "bl_ext.user_default.nedo_cloth"


def log(msg):
    print(msg, flush=True)
    lines.append(msg)


def check(ok, msg):
    log(("  ok   " if ok else "  FAIL ") + msg)
    if not ok:
        failed.append(msg)


def win():
    return bpy.context.window_manager.windows[0]


def area(kind):
    return next(a for a in win().screen.areas if a.type == kind)


def override(kind="PROPERTIES"):
    a = area(kind)
    return bpy.context.temp_override(window=win(), area=a, region=next(r for r in a.regions if r.type == "WINDOW"))


def v3d(op, **kw):
    """An operator run in the 3D viewport (adding objects, selecting)."""
    with override("VIEW_3D"):
        return op(**kw)


def active():
    return bpy.context.view_layer.objects.active


def shot(name):
    if active() is not None:  # frame the active object in the viewport
        v3d(bpy.ops.view3d.view_selected)
        for _ in range(4):  # some room around it
            v3d(bpy.ops.view3d.zoom, delta=-1)
    with bpy.context.temp_override(window=win()):
        bpy.ops.screen.screenshot(filepath=str(OUT / f"{name}.png"))


def press(op, **kw):
    """A button click: the operator, invoked in the Properties editor."""
    with override():
        try:
            return op("INVOKE_DEFAULT", True, **kw)  # True: an undo step, as a click makes
        except RuntimeError as err:  # an operator's error report (from Python it raises; a click shows it)
            log(f"  error report: {err}")
            errors.append(str(err))
            return {"CANCELLED"}


def reports():
    """The Info editor's reports, newest last."""
    with override("INFO"):
        bpy.ops.info.select_all(action="SELECT")
        bpy.ops.info.report_copy()
        bpy.ops.info.select_all(action="DESELECT")
    return bpy.context.window_manager.clipboard


def layout():
    """Info editor in place of the outliner, Properties on the physics tab, the timeline kept."""
    w = win()
    for a in w.screen.areas:
        if a.type == "OUTLINER":
            a.type = "INFO"
            sp = a.spaces.active
            for k in ("show_report_debug", "show_report_info", "show_report_operator", "show_report_warning",
                      "show_report_error"):
                setattr(sp, k, True)
    props = area("PROPERTIES")
    props.spaces.active.context = "PHYSICS"


def new_scene(frames):
    with bpy.context.temp_override(window=win()):
        bpy.ops.wm.read_homefile(use_empty=False)  # the General startup file: cube, camera, light
    layout()
    for o in list(bpy.data.objects):
        if o.type == "MESH":
            bpy.data.objects.remove(o)
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end, sc.render.fps = 1, frames, 30
    sc.nedo.device = DEVICE
    return sc


def grid(name, size, n, z):
    v3d(bpy.ops.mesh.primitive_grid_add, x_subdivisions=n, y_subdivisions=n, size=size, location=(0, 0, z))
    o = active()
    o.name = name
    return o


def select(*objs):
    v3d(bpy.ops.object.select_all, action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]


def evaluated(obj, frame):
    bpy.context.scene.frame_set(frame)
    dg = bpy.context.evaluated_depsgraph_get()
    me = obj.evaluated_get(dg).to_mesh()
    x = np.array([v.co for v in me.vertices])
    obj.evaluated_get(dg).to_mesh_clear()
    return x @ np.array(obj.matrix_world)[:3, :3].T + np.array(obj.matrix_world)[:3, 3]


def bake(name, objs, cancel_after=None, limit=600.0):
    """Press Bake with NeDO; screenshot every second; optionally Esc after cancel_after s. Yields waits, then
    returns (seconds, frames seen on the timeline while it ran)."""
    frames_dir = OUT / f"bake_{name}"
    frames_dir.mkdir(exist_ok=True)
    before = len(reports().splitlines())
    res = press(bpy.ops.nedo.simulate)
    check(res == {"RUNNING_MODAL"}, f"{name}: Bake with NeDO starts ({res})")
    t0, seen, k = time.time(), [], 0
    while True:
        yield 1.0
        k += 1
        with bpy.context.temp_override(window=win()):
            bpy.ops.screen.screenshot(filepath=str(frames_dir / f"{k:04d}.png"))
        seen.append(bpy.context.scene.frame_current)
        new = reports().splitlines()[before:]
        if any("NeDO done" in r or "NeDO stopped" in r or "not applied" in r for r in new):
            break
        if cancel_after is not None and time.time() - t0 > cancel_after:
            win().event_simulate(type="ESC", value="PRESS")
            win().event_simulate(type="ESC", value="RELEASE")
            cancel_after = None
        if time.time() - t0 > limit:
            check(False, f"{name}: finished within {limit} s")
            break
    yield 1.0  # let the redraw settle
    new = reports().splitlines()[before:]
    log(f"  reports: {new[-3:]}")
    return time.time() - t0, seen, new


def solve_seconds(name):
    """The solver's own time for the last bake of object `name` (its out/result.json)."""
    import json
    for base in (OUT / "nedo_cache", Path(bpy.app.tempdir) / "nedo_cache"):
        f = base / name / "out" / "result.json"
        if f.exists():
            return json.loads(f.read_text())["seconds"]
    return None


def live_ok(seen, name):
    """Live preview: the timeline showed a frame of the running bake, unless the solve was quicker than the 0.5 s
    preview timer (the CUDA device solves these small scenes in about a second)."""
    mid = sorted(set(f for f in seen if f > 1))
    secs = solve_seconds(name)
    return len(mid) >= 2 or (len(mid) >= 1 and secs < 3) or secs < 1.0, f"frames seen {mid[:8]}, solve {secs:.1f} s"


def run(gen):
    """Drive a generator from a timer: each yielded number is the wait before the next step."""
    def tick():
        try:
            return next(gen)
        except StopIteration:
            pass
        except Exception:  # noqa: BLE001 -- record, then finish
            log(traceback.format_exc())
            failed.append("exception")
        (OUT / "report.txt").write_text("\n".join(lines + [f"GUI FAILED: {failed}" if failed else "GUI ALL OK"]))
        print("GUI FAILED" if failed else "GUI ALL OK", flush=True)
        os._exit(1 if failed else 0)
    bpy.app.timers.register(tick, first_interval=2.0, persistent=True)  # persistent: it lives on after a file load


def steps():
    # -- install / enable, as the Preferences checkbox does
    log("== Install from Disk (Preferences > Add-ons), enabled on install")
    check(MODULE not in bpy.context.preferences.addons, "a clean profile: the add-on is not installed yet")
    with bpy.context.temp_override(window=win()):
        res = bpy.ops.extensions.package_install_files(filepath=str(ZIP), repo="user_default", enable_on_install=True)
    yield 2.0
    check(res == {"FINISHED"} and MODULE in bpy.context.preferences.addons, f"installed and enabled ({res})")
    nc = sys.modules[MODULE]
    check(hasattr(bpy.types.Scene, "nedo"), "settings registered")
    import importlib.util
    check(importlib.util.find_spec("wgpu") is not None, "the bundled wheels are installed (wgpu imports)")
    with bpy.context.temp_override(window=win()):
        bpy.ops.preferences.addon_expand(module=MODULE)  # the arrow on its entry: the add-on's preferences draw
    bpy.context.preferences.active_section = "ADDONS"
    with bpy.context.temp_override(window=win()):
        bpy.ops.screen.userpref_show()
    yield 2.0
    prefs_win = bpy.context.window_manager.windows[-1]
    bpy.context.window_manager.addon_search = "NeDO"
    with bpy.context.temp_override(window=prefs_win):
        bpy.ops.screen.screenshot(filepath=str(OUT / "01_preferences.png"))
        bpy.ops.wm.window_close()
    yield 1.0
    # the sub-panels start closed; open them all for the screenshots (their draw code is unchanged)
    for cls in (nc.NEDO_PT_material, nc.NEDO_PT_shape, nc.NEDO_PT_damage, nc.NEDO_PT_quality, nc.NEDO_PT_contacts,
                nc.NEDO_PT_advanced):
        bpy.utils.unregister_class(cls)
        cls.bl_options = set()
        bpy.utils.register_class(cls)

    # -- drape: cloth on a sphere, live preview
    log(f"== drape on a sphere [{DEVICE}]")
    sc = new_scene(40)
    v3d(bpy.ops.mesh.primitive_uv_sphere_add, radius=0.3, location=(0, 0, 0.5))
    ball = active()
    coll = bpy.data.collections.new("Colliders")
    sc.collection.children.link(coll)
    for c in list(ball.users_collection):
        c.objects.unlink(ball)
    coll.objects.link(ball)
    sc.nedo.colliders = coll
    cloth = grid("Cloth", 1.2, 30, 1.0)
    select(cloth)
    check(sc.nedo.live_preview, "live preview is on by default")
    yield 1.0
    shot("02_panels_cloth")
    res = press(bpy.ops.nedo.check_devices)
    check(res == {"FINISHED"}, f"Check devices runs ({res})")
    found = dict(nc.DEVICE_STATUS)
    log(f"  devices: {found}")
    want = {"NVIDIA": "cuda", "WEBGPU": "webgpu"}.get(DEVICE, "cpu")
    check(found.get(want, [False])[0] and found.get("cpu", [False])[0], f"{want} and cpu work")
    yield 1.0
    shot("03_devices_checked")
    secs, seen, rep = yield from bake("drape", [cloth])
    check(any("NeDO done: 40 frames" in r for r in rep), "report: NeDO done, 40 frames")
    log("  (the unsaved-file warning: Blender prints reports of a Python call to the console; see the run log)")
    check(nc.CACHE_MOD in cloth.modifiers, "the cache modifier is on the cloth")
    ok, why = live_ok(seen, "Cloth")
    check(ok, f"live preview: the timeline moved while it baked ({why})")
    x1, x40 = evaluated(cloth, 1), evaluated(cloth, 40)
    r = np.linalg.norm(x40 - np.array([0, 0, 0.5]), axis=1)
    check(x40[:, 2].mean() < x1[:, 2].mean() - 0.2 and r.min() > 0.29,
          f"frame 40: the cloth fell and lies on the sphere (min distance to its centre {r.min():.3f} m)")
    yield 0.5
    shot("04_drape_frame40")
    bpy.context.scene.frame_set(20)
    yield 0.5
    shot("05_drape_frame20_scrub")

    log("== Bake to shape keys, undo, Remove bake")
    res = press(bpy.ops.nedo.to_shape_keys)
    keys = cloth.data.shape_keys
    check(res == {"FINISHED"} and keys is not None and len(keys.key_blocks) == 41 and nc.CACHE_MOD not in cloth.modifiers,
          f"Bake to shape keys: {len(keys.key_blocks) if keys else 0} keys (40 frames + Basis), cache removed")
    check(np.abs(evaluated(cloth, 40) - x40).max() < 1e-5, "the keys play the same frame 40")
    yield 0.5
    shot("06_shape_keys")
    with bpy.context.temp_override(window=win(), area=area("VIEW_3D")):
        bpy.ops.ed.undo()  # Ctrl+Z: back to before Bake to shape keys
    yield 0.5
    cloth, sc = bpy.data.objects["Cloth"], bpy.context.scene  # undo reloads the data: old references are gone
    check(nc.CACHE_MOD in cloth.modifiers, "Ctrl+Z after Bake to shape keys brings the cache back")
    select(cloth)
    res = press(bpy.ops.nedo.remove_bake)
    check(res == {"FINISHED"} and nc.CACHE_MOD not in cloth.modifiers, "Remove bake (trash button) removes the cache")
    check(np.abs(evaluated(cloth, 40)[:, 2] - 1.0).max() < 1e-6, "the cloth is flat at its start again")

    log("== Esc stops a bake; the frames so far stay")
    sc.frame_end = 600
    secs, seen, rep = yield from bake("esc", [cloth], cancel_after=6.0)
    check(any("NeDO stopped: you pushed Esc" in r for r in rep), "report: NeDO stopped: you pushed Esc")
    m = cloth.modifiers.get(nc.CACHE_MOD)
    kept = [r for r in rep if "frames stay" in r]
    check(m is not None and kept, f"frames so far stay in the cache: {kept[-1][-40:] if kept else None}")
    check(secs < 60, f"stopped quickly ({secs:.0f} s)")
    yield 0.5
    shot("07_after_esc")
    press(bpy.ops.nedo.remove_bake)
    sc.frame_end = 40

    log("== errors in the GUI")
    v3d(bpy.ops.object.select_all, action="DESELECT")
    bpy.context.view_layer.objects.active = None
    with override():
        can = bpy.ops.nedo.simulate.poll()
    check(not can, "no active mesh: the Bake button is greyed out")
    yield 0.5
    shot("08_no_selection")
    select(cloth)
    vg = cloth.vertex_groups.new(name="Pin")
    vg.add([0, 1, 2], 1.0, "REPLACE")
    cloth.nedo_cloth.pin_group = "Pin"
    cloth.nedo_cloth.soft_body = True
    before = len(reports().splitlines())
    res = press(bpy.ops.nedo.simulate)
    new = reports().splitlines()[before:]
    check(res == {"CANCELLED"} and errors and "soft body can not have pins" in errors[-1],
          "soft body with pins: a clear error, nothing runs")
    yield 0.5
    shot("09_soft_panel_and_error")
    cloth.nedo_cloth.soft_body = False
    cloth.nedo_cloth.pin_group = ""

    log("== flag in the wind, pinned, tearing on [{DEVICE}]")
    sc = new_scene(45)
    flag = grid("Flag", 0.8, 24, 1.0)
    flag.rotation_euler = (np.pi / 2, 0, 0)
    v3d(bpy.ops.object.transform_apply, rotation=True)
    left = [v.index for v in flag.data.vertices if v.co.x < -0.39]
    flag.vertex_groups.new(name="Pin").add(left, 1.0, "REPLACE")
    st = flag.nedo_cloth
    st.pin_group, st.tear, st.tear_ratio = "Pin", True, 1.3
    sc.nedo.ground = False
    sc.nedo.wind_speed, sc.nedo.wind_direction = 25.0, (0.0, 1.0, 0.0)
    select(flag)
    yield 1.0
    shot("10_panels_wind_tear")
    secs, seen, rep = yield from bake("flag", [flag])
    check(any("NeDO done: 45 frames" in r for r in rep), "report: NeDO done, 45 frames")
    log(f"  modifiers: {[m.name for m in flag.modifiers]}")
    tear = [m for m in flag.modifiers if m.name != nc.CACHE_MOD]
    n_torn = len(evaluated(flag, 45))
    for m in tear:  # measure the cached positions on the whole mesh
        m.show_viewport = False
    x = evaluated(flag, 45)
    check(np.abs(x[left] - evaluated(flag, 1)[left]).max() < 1e-4, "pins hold")
    check(x[:, 1].mean() > 0.1, f"the wind blows the flag along +Y ({x[:, 1].mean():.2f} m)")
    for m in tear:
        m.show_viewport = True
    check(tear and n_torn < len(x), f"tearing: a tear modifier, {len(x) - n_torn} vertices cut loose on frame 45")
    yield 0.5
    shot("11_flag_frame45")

    log(f"== soft ball, live preview [{DEVICE}]")
    sc = new_scene(36)
    v3d(bpy.ops.mesh.primitive_uv_sphere_add, radius=0.15, location=(0, 0, 0.45), segments=24, ring_count=12)
    ball = active()
    ball.nedo_cloth.soft_body, ball.nedo_cloth.soft_resolution = True, 10
    select(ball)
    path = OUT / "saved.blend"
    with bpy.context.temp_override(window=win()):
        bpy.ops.wm.save_as_mainfile(filepath=str(path))  # saved first: the cache goes next to the file
    with override():
        check(not nc.NEDO_PT_damage.poll(bpy.context), "soft body: the Tearing and Plasticity panel is hidden")
    yield 1.0
    shot("12_panels_soft")
    secs, seen, rep = yield from bake("ball", [ball])
    check(any("NeDO done: 36 frames" in r for r in rep), "report: NeDO done, 36 frames")
    ok, why = live_ok(seen, ball.name)
    check(ok, f"live preview of a soft body: the timeline moved while it baked ({why})")
    bottom = [evaluated(ball, f)[:, 2].min() for f in range(1, 37)]
    check(min(bottom) > -0.012 and bottom[-1] < 0.25, f"the ball lands and stays above the ground "
          f"(lowest {min(bottom) * 100:.2f} cm)")
    bpy.context.scene.frame_set(12)
    yield 0.5
    shot("13_ball_frame12")

    log("== save, reopen, the bake plays")
    name = ball.name
    check((OUT / "nedo_cache" / name / f"{name}.pc2").exists(), "saved file: the cache is next to it (//nedo_cache)")
    with bpy.context.temp_override(window=win()):
        bpy.ops.wm.save_mainfile()
        bpy.ops.wm.open_mainfile(filepath=str(path))
    yield 1.0
    ball = bpy.data.objects[name]
    check(nc.CACHE_MOD in ball.modifiers, "the cache modifier is in the saved file")
    a, b = evaluated(ball, 1), evaluated(ball, 12)
    check(np.abs(a - b).max() > 0.05, "after reopening, frames 1 and 12 differ (the cache plays)")
    shot("14_reopened")


run(steps())
