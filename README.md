# nedo_portable

A torch-free port of the NeDO cloth solver (Neural Deformable Optimizer, checkpoint `2026-12-05`)
that runs on any GPU through WebGPU (Vulkan, Metal, D3D12: NVIDIA, AMD, Intel, Apple) and on the
CPU with NumPy. It also has the NeDO Cloth Blender add-on with a Device option (WebGPU / CPU / CUDA).

Runtime needs only `numpy` and `wgpu` (wgpu-native). No torch, CUDA, Warp or Triton.

## Layout

| Path | What |
|---|---|
| `nedo_wgpu/` | The port. `cpu.py` = NumPy reference backend, `gpu.py` + `shaders.py` = WebGPU backend (WGSL), `infer.py` = CLI with the same plan.yaml / rollout.npz format as nedo's `infer.py` |
| `nedo_wgpu/weights/2026-12-05.npz` | Checkpoint converted from `.pt` (`tools/convert_checkpoint.py`, needs torch once) |
| `nedo_cloth/` | Blender add-on (extension). Device: WebGPU / CPU use the bundled port; CUDA runs the original nedo |
| `build_addon.sh` | Builds `dist/nedo_cloth-<ver>-<platform>.zip` for linux-x64, windows-x64, macos-arm64, macos-x64 |
| `addon_wheels/` | wgpu, cffi, pycparser, rendercanvas, rubicon_objc wheels for Blender's Python 3.13 (Blender has numpy) |
| `tests/` | Parity and correctness checks (see below) |

## Run

```bash
PYTHONPATH=. python -m nedo_wgpu.infer --config plan.yaml --output out/ --device auto   # auto | webgpu | cpu
```

`auto` tries WebGPU and falls back to the CPU with a warning line. The output folder must not exist.

## Blender add-on

```bash
./build_addon.sh /path/to/blender
```

Install the zip for your platform (Edit > Preferences > Get Extensions > Install from Disk).
Physics properties > NeDO Cloth > Device. WebGPU and CPU need no setup. CUDA uses the nedo repo
and Python set in the add-on preferences (locally or on an SSH host), as before.

## Tests

- `tests/gpu_vs_cpu_ops.py`: WebGPU kernels against the NumPy backend.
- `tests/run_parity.sh <example> <steps> [cpu_steps]` (Tent): nedo graph on/off, port WebGPU/CPU, then `tests/trajectory_parity.py` metrics.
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

## Licence

Apache-2.0 (see `LICENSE`, `NOTICE`). Derived from NeDO (Apache-2.0), which contains Newton/Warp-derived
code (Apache-2.0). No code from other ports (the NeDO project-page WebGPU demo, "NeDO-Metal") was used.
