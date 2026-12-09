"""Convert a nedo torch checkpoint (.pt) to a portable .npz (run once, needs torch).

Usage: python tools/convert_checkpoint.py checkpoints/2026-12-05.pt nedo_solver/weights/2026-12-05.npz
"""
import json
import sys

import numpy as np
import torch

src, dst = sys.argv[1:3]
ckpt = torch.load(src, map_location="cpu", weights_only=True)
arrays = {k: v.detach().float().numpy() for k, v in ckpt["network"].items()}
arrays["config_json"] = np.array(json.dumps(ckpt["config"]["network"]))
np.savez(dst, **arrays)
print(f"{len(arrays) - 1} tensors, {sum(a.size for k, a in arrays.items() if k != 'config_json')} params -> {dst}")
