# NeDO Cloth — portable

Bake cloth in Blender with **NeDO** (Neural Deformable Optimizer) on any computer.
This is a port of the NeDO cloth solver (checkpoint `2026-12-05`) that needs **no PyTorch and no Triton**.
It runs on:

| Device | Hardware | Speed |
|---|---|---|
| **NVIDIA CUDA** | NVIDIA GPU, Linux or Windows | Fastest: as fast as the original NeDO |
| **WebGPU** | Any GPU: NVIDIA, AMD, Intel, Apple (Vulkan, Metal, D3D12) | Fast |
| **CPU** | Any computer (NumPy) | Slow: for small tests |

You can use it in two ways: the **Blender add-on**, or the **command line**.

---

## 1. Blender add-on

### Install

1. Get the add-on zip for your system: `nedo_cloth-0.2.0-<platform>.zip`
   (`linux_x64`, `windows_x64`, `macos_arm64` or `macos_x64`).
   To make the zips yourself, see [Build the add-on](#build-the-add-on).
2. In Blender (4.2 or newer): **Edit → Preferences → Get Extensions → ⌄ (top right) → Install from Disk…**,
   then select the zip.

All the parts the solver needs are in the zip. You do not install Python packages.

### Bake cloth

1. Select the cloth meshes (for example a subdivided plane). All selected meshes that are not colliders are
   cloth; they are simulated together and hit each other. The panel shows the list.
2. Open **Properties → Physics → NeDO Cloth**.
3. Set the panel:

   | Setting | What it does |
   |---|---|
   | **Device** | **Auto** (recommended) uses the fastest device that works. Click 🔍 to see which devices work on this computer. |
   | **Colliders** | A collection with the meshes that the cloth hits. They can move, but their vertex count must stay the same. |
   | **Pin group** | Optional vertex group (same name on each cloth object). Vertices with weight > 0.5 do not move. |
   | **Ground at Z=0** | Adds a floor. |
   | **Substeps** | Solver steps per frame. The model was trained at 300 steps per second (10 substeps at 30 fps). |
   | **Iterations**, **Density**, **Stretch/Area/Bend stiffness**, **Friction** | Solver and material settings. Start with the defaults. |
   | **Stitch stiffness** | How hard the stitches pull (see below). |
   | **Cache folder** | Where the bake is written (next to the `.blend` file by default). |

4. Click **Simulate with NeDO**. The status bar shows the progress. Push **Esc** to stop.
5. When the bake is done, a **Mesh Cache** modifier on each cloth object plays the result. Bake again to replace it.

### Stitches (sewing)

Loose edges in a cloth mesh (edges that are in no face) are stitches, as with "Sewing Springs" in Blender's own
cloth. During the bake each stitch pulls its two vertices together. To sew a garment:

1. Model the panels in **one** object. To sew panels from two objects, join them first (**Ctrl+J**).
2. In Edit Mode, select one vertex on each side of the seam and push **F** to make an edge. Do this along the seam.
3. Bake. The seams close in the first frames.

> **First bake on NVIDIA CUDA:** the CUDA kernels are compiled once (1–3 minutes). Later bakes start at once.

### Devices in the add-on

| Device | Needs |
|---|---|
| Auto (default) | Nothing. It tries NVIDIA CUDA, then WebGPU, then CPU. |
| NVIDIA CUDA | NVIDIA GPU and driver (Linux or Windows). |
| WebGPU | A GPU with Vulkan, Metal or D3D12. |
| CPU | Nothing (slow). |
| nedo repo (CUDA) | The original NeDO repo and its Python, set in the add-on preferences (on this computer or on an SSH host). |

---

## 2. Command line

```bash
git clone https://github.com/sagwl96/nedo_portable && cd nedo_portable
python -m pip install numpy wgpu warp-lang        # warp-lang only for NVIDIA CUDA
python -m nedo_wgpu.devices                       # shows which devices work here
python -m nedo_wgpu.infer --config tests/configs/sphere-300.yaml --output out/sphere --device auto
```

- `--device`: `auto` (CUDA → WebGPU → CPU), `cuda`, `webgpu` or `cpu`.
- `--config`: a NeDO `plan.yaml` (the same format as NeDO's `infer.py`). `tests/configs/sphere-300.yaml`
  needs no other files: 13k-vertex cloth on a sphere, 300 steps.
- The output folder must not exist. It gets `rollout.npz` (positions of every saved step), `metrics.jsonl` and
  `result.json` (with the run time in seconds).

---

## Speed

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

## Build the add-on

```bash
./build_addon.sh /path/to/blender        # writes dist/nedo_cloth-<version>-<platform>.zip
```

The script needs internet once: it downloads the Warp wheels (they are larger than GitHub's file limit, so
they are not in git). The other wheels are in `addon_wheels/`.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| NVIDIA CUDA shows ✗ | Update the NVIDIA driver. Auto then uses WebGPU. |
| The first CUDA bake seems to stop | It compiles the kernels (1–3 minutes, once). See the log in the cache folder (`nedo.log`). |
| "Collider vertex count changes" | Apply modifiers that add or remove vertices (for example Remesh) on the colliders. |
| "Add a collider collection or enable the ground" | The cloth must hit something: set Colliders or turn on the ground. |
| A bake fails | Read `<cache folder>/<object>/nedo.log`. |

Advanced: `NEDO_CUDA_GROUPS` sets the maximum warps of the CUDA grid-stride kernels (default 64 per SM).

---

## For developers

| Path | What |
|---|---|
| `nedo_wgpu/` | The solver. `cpu.py` = NumPy reference, `gpu.py` + `shaders.py` = WebGPU (WGSL), `cuda.py` + `cuda_kernels.py` + `cuda_net.py` = CUDA (Warp + inline CUDA), `devices.py` = device check, `infer.py` = CLI |
| `nedo_wgpu/weights/2026-12-05.npz` | Checkpoint converted from `.pt` (`tools/convert_checkpoint.py`, needs torch once) |
| `nedo_cloth/` | The Blender add-on |
| `build_addon.sh`, `addon_wheels/` | Add-on build and its bundled wheels |
| `tests/` | Checks (below) |

`CudaSolver` uses the same step logic as the WebGPU solver: every WGSL kernel has a Warp kernel with the same
name and parameters.

Checks:

- `tests/gpu_vs_cpu_ops.py <plan> <warm>`: GPU kernels against the NumPy backend (`NEDO_DEVICE=cuda` for CUDA).
- `tests/gpu_retry_check.py <plan> <steps>`: the step-retry paths (buffer growth, more prepare rounds) give the normal result.
- `tests/cuda_net_check.py <plan> [calls]`: CUDA fp16 network against the NumPy network, and kernel times.
- `tests/gemm_check.py`: WebGPU GEMM against NumPy.
- `tests/run_parity.sh <example> <steps>`: NeDO against this port (needs the NeDO repo), then `tests/trajectory_parity.py`.
- `tests/blender_e2e.py`: a headless bake through the installed add-on.

## Licence

Apache-2.0 (see `LICENSE` and `NOTICE`). Derived from NeDO (Apache-2.0), which contains Newton/Warp-derived
code (Apache-2.0). The CUDA backend uses NVIDIA Warp (Apache-2.0). No code from other ports (the NeDO
project-page WebGPU demo, "NeDO-Metal") was used.
