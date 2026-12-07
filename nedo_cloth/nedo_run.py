"""Run nedo's infer.py on a job folder written by the Blender add-on.

Usage: python nedo_run.py <nedo_repo> <job_dir> <weights.pt>
Adds static pins (garment.npz "pin_mask") that Scene.from_dir does not read.
"""
import shutil
import sys
from pathlib import Path

import numpy as np

repo, job, weights = (Path(a).resolve() for a in sys.argv[1:4])
sys.path.insert(0, str(repo))
import infer  # noqa: E402

_load = infer.load_plan_and_scene


def load_with_pins(path, device):
    plan, config, scene = _load(path, device)
    with np.load(job / "garment.npz") as garment:
        mask = garment["pin_mask"] if "pin_mask" in garment else None
    if mask is not None and mask.any():
        import torch
        scene.pin_mask = torch.as_tensor(mask, dtype=torch.bool, device=scene.rest.device)
        targets = scene.positions[scene.pin_mask].clone()
        # shortcut: pins hold their start position; animated pins need a pins_fn that follows a target.
        scene.pins_fn = lambda _t: targets
    return plan, config, scene


infer.load_plan_and_scene = load_with_pins
shutil.rmtree(job / "out", ignore_errors=True)
infer.run_rollout(job / "plan.yaml", weights, job / "out")
