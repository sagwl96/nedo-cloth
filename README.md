# NeDO Cloth for Blender

Bake realistic cloth in Blender with **NeDO** (Neural Deformable Optimizer), on any computer.

![A cloth falls on a sphere and drapes over it](docs/gifs/drape.gif)

> **Based on NeDO** by Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin and Anka He Chen:
> [Paper](https://zhoujingyu.com/nedo.pdf) · [Project page](https://zhoujingyu.com/nedo/) ·
> [Video](https://www.youtube.com/watch?v=L8yE6wU7ZVw) · [Code (zhojyu/nedo)](https://github.com/zhojyu/nedo).
> The learned optimizer and its weights are theirs. NeDO's collision handling (Divide and Truncate) is adapted
> from NVIDIA's [Newton](https://github.com/newton-physics/newton), and the CUDA backend here runs on
> [NVIDIA Warp](https://github.com/NVIDIA/warp). This is an unofficial port, not made or endorsed by the
> NeDO authors. If you use it in research, please [cite NeDO](#credits-and-citation).

This is a port of the NeDO cloth solver (checkpoint `2026-12-05`) that needs **no PyTorch and no Triton**.
All of it is in one Blender add-on: you install a zip and bake.

| Device | Hardware | Speed |
|---|---|---|
| **NVIDIA CUDA** | NVIDIA GPU, Linux or Windows | Fastest: as fast as the original NeDO |
| **WebGPU** | Any GPU: NVIDIA, AMD, Intel, Apple (Vulkan, Metal, D3D12) | Fast |
| **CPU** | Any computer (NumPy) | Slow: for small tests |

**Contents:** [Install](#install) · [Your first bake](#your-first-bake) · [Features](#features) ·
[All settings](#all-settings) · [Tips and problems](#tips-and-problems) · [Command line](#command-line) ·
[Speed](#speed) · [For developers](#for-developers) · [Credits](#credits-and-citation)

---

## Install

1. Download the zip for your computer from the [latest release](https://github.com/sagwl96/nedo-cloth/releases/latest):
   `nedo_cloth-0.3.0-<platform>.zip`
   (`linux_x64`, `windows_x64`, `macos_arm64` or `macos_x64`). To make the zips yourself, see
   [Build the add-on](#build-the-add-on).
2. In Blender 4.2 or newer: **Edit → Preferences → Get Extensions → ⌄ (top right) → Install from Disk…**,
   then select the zip.

The zip has all the parts the solver needs. You do not install Python packages.

## Your first bake

1. Add a **Plane**. Push **Tab**, right-click → **Subdivide**, set **Number of Cuts** to 20, push **Tab**
   again. Move the plane up (for example to Z = 1 m). This is the cloth.
2. Add a **UV Sphere** below it. Move the sphere to a new collection named **Colliders**
   (**M** → **+ New Collection**).
3. Select the plane. Open **Properties → Physics** (the orbit icon) and find the **NeDO Cloth** panel.
4. Set **Colliders** to your collection. Keep **Ground at Z=0** on.
5. Click **Bake with NeDO**. The status bar shows the progress. **Esc** stops the bake.
6. Push **Space** to play. A **NeDO Cache** modifier plays the result.

> **The first bake on NVIDIA CUDA** compiles the CUDA kernels once (1–3 minutes). Later bakes start at once.

To bake again, click **Bake with NeDO** again: the new result replaces the old one.
To go back to the original mesh, click 🗑 (**Remove bake**).

---

## Features

### More than one cloth object

All the **selected** meshes are cloth, except the meshes in the Colliders collection. They are simulated
together, so they hit each other. Each object gets its own cache. The panel shows the list, for example
**Cloth: Shirt, Skirt**.

### Sewing (stitches)

A **loose edge** (an edge that is in no face) is a stitch, the same as "Sewing Springs" in Blender's cloth.
The bake pulls the two vertices of each stitch together. In the GIF, two panels around an arm are sewn
along both sides into a sleeve (the dark lines are the stitches).

![Two panels around a post; the stitches pull the open side seams shut and make a sleeve](docs/gifs/sewing.gif)

1. Put all the panels of a garment in **one** object (join objects with **Ctrl+J**).
2. In Edit Mode, select one vertex on each side of the seam and push **F**. Do this along the seam.
3. Bake. The seams close in the first frames. **Stitch stiffness** sets how hard they pull.

> **Keep seams short, or keep Stitch stiffness at 100.** NeDO's learned optimizer uses one step size for
> all the vertices of the scene. A strong pull over a long seam makes the steps large everywhere, and other
> cloth can then go through a collider (the original NeDO does the same). With the default 100, a 20 cm
> seam closes in a few frames and the rest of the scene stays correct. The add-on warns you when a seam is
> longer than 5 cm and the stiffness is above 100.

### Attach cloth to a moving body

![A skirt whose waistband is attached to swaying hips](docs/gifs/attach.gif)

Make a vertex group (for example a waistband) and set it as **Attach group**. On the first frame, each of
these vertices is glued to the nearest collider surface. Then it moves with that surface: an animated
character, a moving box, an armature-deformed body.

### Pins that follow animation

![A flag whose pinned edge is carried around a circle by its animated parent](docs/gifs/pins.gif)

**Pin group** holds vertices fixed. With **Pins follow animation** on, the pinned vertices follow the
object's own animation: keyframed move, rotate and scale, armatures, hooks, shape keys and other deform
modifiers. Use it for a flag on a moving pole, or a cape held at the shoulders.

After the bake, the deform modifiers of the cloth object are turned off, because the cache already has
their motion. **Remove bake** turns them on again.

### Start with the object's motion

![A towel thrown onto a table](docs/gifs/motion.gif)

With **Start with object motion** on, the cloth starts with the speed that the object has on the first
frame (animate the object over the first two frames). Use it to throw a towel, or to drop a cloth from a
moving car.

### Rest shape (shrink, sewing patterns)

![Two flat squares are sewn on all sides and puff up into a pillow](docs/gifs/pillow.gif)

The **rest shape** is the shape in which the cloth has no stress. By default it is the shape on the first
frame. Select a shape key as **Rest shape** to use a different shape: a smaller key makes the cloth shrink,
and a flat sewing pattern makes a garment keep the size of its pattern. In the GIF, two flat squares
are first sewn together all round (the dark lines are the stitches; no gravity). Then a second bake starts
from the sewn cloth with a **Rest shape** key in which each square is domed, so the squares puff up into a
pillow. Two bakes, because the rest shape acts from the first frame.

> In Blender 5, a new shape key starts with value 1. Set its value to 0 if the rest shape must not also
> be the start shape.

### A material for each object

![The same square with three presets on three posts: light and soft, heavy, stiff](docs/gifs/materials.gif)

Each cloth object has its own **Material**. Start from a preset, then change the values:

| Preset | Feels like | Density | Stretch | Area | Bend | Friction |
|---|---|---|---|---|---|---|
| **Default** | General cloth | 0.2 | 10 | 20 | 0.001 | 0.6 |
| **Light and soft** | Silk, T-shirt | 0.2 | 12 | 20 | 0.0003 | 0.3 |
| **Dress** | Cotton dress | 0.25 | 12 | 22 | 0.0015 | 0.8 |
| **Heavy** | Denim, blanket | 0.4 | 20 | 40 | 0.003 | 0.6 |
| **Stiff** | Leather, felt | 0.4 | 50 | 50 | 0.005 | 0.2 |

The presets use the values of NeDO's own examples: the range that the model was trained on.
When you change a value, the preset shows **Custom**.

---

## All settings

Every setting also has a tooltip in Blender: put the mouse pointer on it.

### NeDO Cloth (main panel)

| Setting | What it does |
|---|---|
| **Cloth** (list) | The objects that will be cloth: the selected meshes that are not colliders. |
| **Device** | **Auto** (recommended) uses the fastest device that works: NVIDIA CUDA, then WebGPU, then CPU. Click 🔍 to see which devices work on this computer. **nedo repo (CUDA)** runs the original NeDO (see [below](#nedo-repo-device)). |
| **Colliders** | A collection of the meshes that the cloth hits. They can move and deform, but their vertex count must stay the same. Closed meshes with outward normals work best. No colliders is fine (hanging or flying cloth). |
| **Ground at Z=0** | Adds a floor at height 0. |
| **Bake with NeDO** | Bakes the scene frame range. |
| 🗑 **Remove bake** | Removes the cache and turns the deform modifiers on again. The files stay on disk. |

### Material (this object)

| Setting | Higher value | Lower value | Model range |
|---|---|---|---|
| **Material** | Preset (see [above](#a-material-for-each-object)) | | |
| **Density** (kg/m²) | Heavier cloth, pushes harder on colliders | Lighter | 0.2–0.4 |
| **Stretch stiffness** | Stretches less | Rubbery | 10–50 |
| **Area stiffness** | Keeps its surface area, sags less | Sags more under its weight | 20–50 |
| **Bend stiffness** | Fewer, larger folds (leather) | Many small wrinkles (silk) | 0.0003–0.005 |
| **Friction** | Grips colliders | Slides off | 0.2–0.8 |

Values outside the model range work, but the result can be less natural.

### Pins, Attach and Shape (this object)

| Setting | What it does |
|---|---|
| **Pin group** | Vertex group. Vertices with weight above 0.5 do not move with the cloth. |
| **Pins follow animation** | On: pinned vertices follow the object's animation. Off: they stay where they are on the first frame. |
| **Attach group** | Vertex group. Vertices with weight above 0.5 are glued to the nearest collider surface and move with it. A vertex cannot be in both groups. |
| **Rest shape** | A shape key with the cloth's natural (no-stress) shape. Empty: the first-frame shape. |
| **Start with object motion** | On: the cloth starts with the object's speed on the first frame. Off: at rest. |

### Quality

| Setting | What it does |
|---|---|
| **Substeps** | Solver steps per frame. The model was trained at 300 steps per second: **10 at 30 fps, 12 at 25 fps, 5 at 60 fps**. More: steadier for fast motion, but slower. |
| **Iterations** | Learned-optimizer passes per step. More: more exact (less stretch and jitter), but slower. 15–40 is usual. |

### Forces and Contacts

| Setting | What it does |
|---|---|
| **Gravity** | Pull down (−Z) in m/s². 9.81 is the Earth, 0 is no gravity. |
| **Air damping** | Slows all motion a little each second. 0: none. 1: the speed falls by about 63% per second. |
| **Collider distance** | Gap that the cloth keeps from colliders (2 mm). Increase it if the cloth goes through thin or fast colliders. |
| **Contact stiffness** | How hard contacts push back. Keep 1000 unless the cloth sinks into colliders. |
| **Self collision** | Cloth hits itself and the other cloth objects. Off: faster, but layers can go through each other. |
| **Self distance** | Gap between cloth layers (2 mm). |
| **Cloth friction** | Grip of cloth on cloth. (The grip on colliders is set per object.) |
| **Stitch stiffness** | How hard stitches pull (default 100). Higher: seams close faster, but long seams can then make other cloth go through colliders. |
| **Attach stiffness** | How hard attached vertices are held on the surface. |

### Advanced

| Setting | What it does |
|---|---|
| **Contact search** | Distance in which possible contacts are found (2 cm). Must be at least 4× the collision distances. Increase it only for very fast cloth. |
| **Cache folder** | Where the bakes are written. `//` is the folder of the `.blend` file. |

### nedo repo device

**Device = nedo repo (CUDA)** runs the original NeDO from its repository, on this computer or on an SSH host.
Set it in **Edit → Preferences → Add-ons → NeDO Cloth**: SSH host (empty = this computer), repo path,
Python of the NeDO environment and checkpoint. This device does not support **Pins follow animation** or
different materials per object. The add-on tells you if you use them.

---

## Tips and problems

| Problem | What to do |
|---|---|
| NVIDIA CUDA shows ✗ | Update the NVIDIA driver. Auto then uses WebGPU. |
| The first CUDA bake seems to stop | It compiles the kernels (1–3 minutes, once). See `nedo.log` in the cache folder. |
| "has vertices that are in no face" | Delete the loose vertices: Edit Mode → **Select → Select All by Trait → Loose Geometry**, then delete only vertices that are in no edge. Keep loose *edges*: they are stitches. |
| "Collider vertex count changes" | Apply the modifiers that add or remove vertices (for example Remesh) on the colliders. |
| "a deform modifier changes the vertex count" | Remove that modifier (for example a Mesh Sequence Cache) from the cloth object. |
| The cloth goes through a collider | Increase **Substeps** or **Collider distance**. Make the collider a closed mesh. |
| A sharp collider edge or corner pokes through the cloth | Contact is checked only between cloth **vertices** and collider faces. A sharp edge can go between two cloth vertices. Use a finer cloth mesh near the edge, round (bevel) the collider edges, or increase **Collider distance**. |
| The cloth jitters or stretches too much | Increase **Iterations**. |
| A bake fails | Read `<cache folder>/<object>/nedo.log`. |

Good to know:

- The bake uses the **scene frame range**, and the **base mesh** with only its deform modifiers (armature,
  hooks, shape keys…). A Subdivision Surface modifier shows a smooth result of a low-resolution bake.
- NeDO cloth has a real size: simulate in meters (a 1 m cloth is 1 m).
- A mesh with a few thousand vertices bakes in seconds on a GPU. Use more vertices for finer folds.

---

## Command line

```bash
git clone https://github.com/sagwl96/nedo-cloth && cd nedo-cloth
python -m pip install numpy wgpu warp-lang        # warp-lang only for NVIDIA CUDA
python -m nedo_solver.devices                       # shows which devices work here
python -m nedo_solver.infer --config tests/configs/sphere-300.yaml --output out/sphere --device auto
```

- `--device`: `auto` (CUDA → WebGPU → CPU), `cuda`, `webgpu` or `cpu`.
- `--config`: a NeDO `plan.yaml` (the same format as NeDO's `infer.py`). `tests/configs/sphere-300.yaml`
  needs no other files: 13k-vertex cloth on a sphere, 300 steps.
- The output folder must not exist. It gets `rollout.npz` (positions of every saved step), `metrics.jsonl`
  and `result.json` (with the run time in seconds).

---

## Speed

### Against Blender's own cloth

The same five scenes, 60 frames each, Blender 5.3 cloth on an 8-core laptop CPU and NeDO on its RTX 3080 Laptop
GPU. Seconds for the whole bake ([full report, settings and quality numbers](docs/benchmark/README.md)):

| Scene | Vertices | Blender cloth | Blender cloth, HQ | NeDO, NVIDIA CUDA | NeDO, WebGPU |
|---|---|---|---|---|---|
| Cloth on a sphere | 1.7k | 3.2 | 10.9 | **2.3** | 5.6 |
| The same, 10x finer | 16.6k | 38.5 | 137.9 | **7.5** | 21.8 |
| Over a round table | 4.2k | 5.2 | 17.7 | **2.6** | 6.2 |
| Two cloths on a sphere | 8.5k | 10.0 | 34.8 | **4.3** | 11.3 |
| Cloth on four objects | 9.4k | 11.9 | 35.4 | **3.5** | 10.1 |

![Last frame of each scene: Blender, Blender HQ, NeDO CUDA, NeDO WebGPU](docs/benchmark/all.png)

- NeDO on CUDA is 1.4–5x faster than Blender's default cloth and 4–18x faster than its high-quality settings.
- Two cloth layers: Blender's cloth lets them go through each other (12,000+ crossing triangle pairs, both
  settings); NeDO keeps them apart. NeDO's surfaces are smooth; Blender's have a fine ripple.
- Blender HQ stretches least because its springs were set stiffer; the two are not the same material.

### Against the original NeDO

Time for 300 steps (RTX 3080 Laptop GPU, CUDA graphs on in NeDO, the two runs one after the other).
The trajectories agree with NeDO as closely as NeDO with and without CUDA graphs agree with each other
(`tests/run_parity.sh`).

| Scene | Vertices | NeDO (PyTorch + Triton) | This port, NVIDIA CUDA |
|---|---|---|---|
| twist | — | 1.12 s | 0.47 s |
| two-layers | 23k | 1.98–2.00 s | 1.91–2.28 s |
| sphere | 13k | 2.93–2.96 s | 2.84–2.92 s |

How the CUDA backend is fast:

- The whole step stays on the GPU, with one readback per step. The step is recorded once and replayed as a CUDA graph.
- Contact detection: a counting-sort grid; one warp per primitive scans the 27 neighbour cells as one list.
- Collider contacts use a BVH (`wp.Mesh`), as NeDO does.
- The learned optimizer runs in four kernels on the tensor cores (fp16 `mma.sync`, fp32 sums), after NeDO's
  fused Triton network. The layer norms are folded into the next weights.

---

## For developers

### Build the add-on

```bash
./build_addon.sh /path/to/blender        # writes dist/nedo_cloth-<version>-<platform>.zip
```

The script needs internet once: it downloads the Warp wheels (they are larger than GitHub's file limit, so
they are not in git). The other wheels are in `addon_wheels/`.

### Layout

| Path | What |
|---|---|
| `nedo_solver/` | The solver. `cpu.py` = NumPy reference, `gpu.py` + `shaders.py` = WebGPU (WGSL), `cuda.py` + `cuda_kernels.py` + `cuda_net.py` = CUDA (Warp + inline CUDA), `devices.py` = device check, `infer.py` = CLI |
| `nedo_solver/weights/2026-12-05.npz` | Checkpoint converted from `.pt` (`tools/convert_checkpoint.py`, needs torch once) |
| `nedo_cloth/` | The Blender add-on |
| `build_addon.sh`, `addon_wheels/` | Add-on build and its bundled wheels |
| `tests/` | Checks (below) |
| `docs/gifs/` | The GIFs of this README (made by `tools/make_gifs.py`) |
| `tools/make_gifs.py` | Builds, bakes and renders each README scene: `blender -b --factory-startup -P tools/make_gifs.py -- <out dir> <NVIDIA\|WEBGPU\|CPU> [scene ...]` |

`CudaSolver` uses the same step logic as the WebGPU solver: every WGSL kernel has a Warp kernel with the same
name and parameters.

The add-on writes NeDO's own job format (`garment.npz`, `body.npz`, `plan.yaml`), plus these keys that only
the bundled solver reads: `pin_mask`, `pin_positions` (pins per frame), `face_tri_ke`, `face_tri_ka`,
`face_edge_ke`, `face_density` (material per face) and `vertex_friction`.

### Checks

- `tests/blender_features.py`: a headless bake of every add-on feature through the installed add-on, with
  checks: `blender -b --factory-startup -P tests/blender_features.py -- <work dir> <NVIDIA|WEBGPU|CPU|CUDA>`.
- `tests/gpu_vs_cpu_ops.py <plan> <warm>`: GPU kernels against the NumPy backend (`NEDO_DEVICE=cuda` for CUDA,
  `NEDO_MIXED_MATERIAL=1` for a different material on each face).
- `tests/gpu_retry_check.py <plan> <steps>`: the step-retry paths (buffer growth, more prepare rounds) give the normal result.
- `tests/cuda_net_check.py <plan> [calls]`: CUDA fp16 network against the NumPy network, and kernel times.
- `tests/gemm_check.py`: WebGPU GEMM against NumPy.
- `tests/run_parity.sh <example> <steps>`: NeDO against this port (needs the NeDO repo), then `tests/trajectory_parity.py`.

## Credits and citation

NeDO (Neural Deformable Optimizer) is the work of Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin and
Anka He Chen: [paper](https://zhoujingyu.com/nedo.pdf), [project page](https://zhoujingyu.com/nedo/),
[code](https://github.com/zhojyu/nedo). This repository only ports their solver and checkpoint so that it runs
without PyTorch, and wraps it in a Blender add-on. If you use it in research, cite their paper:

```bibtex
@misc{zhou2026nedo,
  author = {Zhou, Jingyu and Zhou, Chenyang and Cao, Junjie and Macklin, Miles and Chen, Anka He},
  title = {{Neural Deformable Optimizer}},
  year = {2026},
  url = {https://zhoujingyu.com/nedo.pdf},
}
```

NeDO's Divide and Truncate collision code is adapted from NVIDIA's
[Newton](https://github.com/newton-physics/newton); the CUDA backend here runs on
[NVIDIA Warp](https://github.com/NVIDIA/warp); the WebGPU backend runs on [wgpu-py](https://github.com/pygfx/wgpu-py).

## Licence

Apache-2.0 (see `LICENSE` and `NOTICE`). Derived from NeDO (Apache-2.0), which contains Newton/Warp-derived
code (Apache-2.0). The CUDA backend uses NVIDIA Warp (Apache-2.0). No code from other ports (the NeDO
project-page WebGPU demo, "NeDO-Metal") was used.
