# nedo_portable

A torch-free port of the NeDO cloth solver (Neural Deformable Optimizer, checkpoint `2026-12-05`)
that runs on any GPU through WebGPU (Vulkan, Metal, D3D12: NVIDIA, AMD, Intel, Apple), on NVIDIA
GPUs through CUDA (NVIDIA Warp kernels), and on the CPU with NumPy. It also has the NeDO Cloth
Blender add-on, where the user selects the device.

Runtime needs `numpy` and `wgpu` (wgpu-native); the CUDA backend also needs `warp-lang` and an
NVIDIA driver. No torch or Triton.

## Layout

| Path | What |
|---|---|
| `nedo_wgpu/` | The port. `cpu.py` = NumPy reference backend, `gpu.py` + `shaders.py` = WebGPU backend (WGSL), `cuda.py` + `cuda_kernels.py` + `cuda_net.py` = CUDA backend (Warp; fp16 tensor-core network), `devices.py` = which backends work here, `infer.py` = CLI with the same plan.yaml / rollout.npz format as nedo's `infer.py` |
| `nedo_wgpu/weights/2026-12-05.npz` | Checkpoint converted from `.pt` (`tools/convert_checkpoint.py`, needs torch once) |
| `nedo_cloth/` | Blender add-on (extension). Device: Auto / NVIDIA CUDA / WebGPU / CPU use the bundled port; "nedo repo (CUDA)" runs the original nedo |
| `build_addon.sh` | Builds `dist/nedo_cloth-<ver>-<platform>.zip` for linux-x64, windows-x64, macos-arm64, macos-x64 |
| `addon_wheels/` | wgpu, cffi, pycparser, rendercanvas, rubicon_objc wheels for Blender's Python 3.13 (Blender has numpy). `build_addon.sh` downloads the warp-lang wheels (linux-x64, windows-x64; over GitHub's 100 MB limit, so not in git) |
| `tests/` | Parity and correctness checks (see below) |

## Run

```bash
PYTHONPATH=. python -m nedo_wgpu.infer --config plan.yaml --output out/ --device auto   # auto | cuda | webgpu | cpu
```

`auto` tries CUDA, then WebGPU, then the CPU, with a warning line for each fallback.
`python -m nedo_wgpu.devices` prints which backends work on this machine.
The first CUDA run compiles the kernels (1-3 minutes); Warp caches them for later runs. The output folder must not exist.

## Blender add-on

```bash
./build_addon.sh /path/to/blender
```

Install the zip for your platform (Edit > Preferences > Get Extensions > Install from Disk).
Physics properties > NeDO Cloth > Device:

| Device | Needs |
|---|---|
| Auto (default) | Uses the first that works: NVIDIA CUDA, WebGPU, CPU |
| NVIDIA CUDA | NVIDIA GPU and driver, Linux or Windows. First bake compiles the kernels (1-3 minutes) |
| WebGPU | Any GPU with Vulkan, Metal or D3D12 |
| CPU | Nothing (slow) |
| nedo repo (CUDA) | The nedo repo and Python set in the add-on preferences (locally or on an SSH host) |

The search button next to Device shows which devices work on this computer.

## Tests

- `tests/gpu_vs_cpu_ops.py`: WebGPU kernels against the NumPy backend (`NEDO_DEVICE=cuda` checks the CUDA backend; also for `gpu_retry_check.py`).
- `tests/cuda_net_check.py <plan> [calls]`: CUDA fp16 network against the NumPy network, plus kernel times.
- `tests/run_parity.sh <example> <steps> [cpu_steps]` (Tent): nedo graph on/off, port WebGPU/CUDA/CPU, then `tests/trajectory_parity.py` metrics.
- `tests/gemm_check.py`, `tests/gpu_retry_check.py`: GEMM vs NumPy; step-retry paths vs a normal run.
- `tests/blender_e2e.py`: headless bake through the installed extension.
- `tests/configs/sphere-300.yaml`: timing run (13k vertices, 300 steps) that needs no nedo repo.

## Speed design (WebGPU backend)

- One GPU→CPU readback per step. Contact detection (counting-sort grid), pair counts and the
  DAT refresh decision stay on the GPU; kernels that depend on them use indirect dispatch written by
  the `gate` kernel. On pair-buffer overflow or too few prepare rounds the step is restored from a
  GPU snapshot and run again (`tests/gpu_retry_check.py` checks that this gives the normal result).
- The steady-state step is recorded once and replayed through raw wgpu-native calls
  (`NEDO_WGPU_REPLAY=0` turns this off).
- Register-tiled GEMM (2/4/8 rows per thread by size, `tests/gemm_check.py`), 32-lane row reductions.
- Energy metrics run on a worker thread with the same values.

## CUDA backend

`CudaSolver` reuses the WebGPU solver's step logic. `WarpGpu` has the same interface as the WebGPU
device: every WGSL kernel has a Warp kernel with the same name and parameters, indirect dispatch is
a guard on the workgroup count, and the replayed step is a CUDA graph. The learned optimizer follows
nedo's fused fp16 pipeline (`nedo/nn/fused.py`): Warp tile kernels with tensor-core fp16 matmuls,
fp32 sums, the layer norms folded into the next weights and a fixed-point atomic mean pool.
Tile sizes: `NEDO_CUDA_BM` (32), `NEDO_CUDA_BLOCK` (256), `NEDO_CUDA_CH` (64).

## Licence

Apache-2.0 (see `LICENSE`, `NOTICE`). Derived from NeDO (Apache-2.0), which contains Newton/Warp-derived
code (Apache-2.0). The CUDA backend uses NVIDIA Warp (Apache-2.0). No code from other ports (the NeDO project-page WebGPU demo, "NeDO-Metal") was used.
