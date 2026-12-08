"""NVIDIA backend (Warp, CUDA): the WebGPU solver's steps as Warp kernels, the steady-state step replayed as a
CUDA graph, and the learned optimizer as nedo's fused fp16 pipeline on the tensor cores.

Needs only the NVIDIA driver and the warp-lang wheel (Linux / Windows x86-64)."""
import json

import numpy as np
import warp as wp

wp.config.quiet = True

from . import cuda_kernels, cuda_net  # noqa: E402
from .cuda_kernels import KERNELS  # noqa: E402
from .gpu import GpuSolver  # noqa: E402

F32 = np.float32


class Buf:
    """One device allocation with int32 and float32 views (the WebGPU buffers are untyped 4-byte words)."""

    def __init__(self, words, device):
        self.u = wp.zeros(max(int(words), 4), dtype=wp.int32, device=device)
        self.f = self.u.view(wp.float32)
        self.size = 4 * self.u.shape[0]


class WarpGpu:
    """Same interface as gpu.Gpu; `run` launches the Warp twin of a WGSL kernel."""

    def __init__(self):
        wp.init()
        if not wp.is_cuda_available():
            raise RuntimeError("no CUDA device")
        self.device = wp.get_device("cuda:0")
        self.one = wp.array([1], dtype=wp.int32, device=self.device)  # gate value of a non-indirect launch
        self.values = {}  # site -> last argument values (see rec_dirty)
        self.capturing = False
        self.rec_dirty = False
        self.keep = []  # pinned host copies a capture reads from

    def describe(self):
        return f"cuda {self.device.name}"

    # ---- buffers
    def buf(self, data=None, nbytes=None, dtype=F32):
        if data is not None:
            a = np.ascontiguousarray(data, dtype).ravel()
            nbytes = a.nbytes
        b = Buf(-(-int(nbytes) // 4), self.device)
        if data is not None and a.nbytes:
            self.write(b, a, dtype)
        return b

    def write(self, b, data, dtype=F32):
        a = np.ascontiguousarray(data, dtype).ravel().view(np.int32)
        if not a.size:
            return
        if self.capturing:  # a graph copies from host memory at every launch: give it its own pinned copy
            src = wp.array(a, dtype=wp.int32, device="cpu", pinned=True)
            self.keep.append(src)
            self.rec_dirty = True
        else:
            src = wp.array(a, dtype=wp.int32, device="cpu")
        wp.copy(b.u, src, count=a.size)

    def read(self, b, dtype=F32, count=None):
        words = b.u.shape[0] if count is None else max(int(count), 1)
        return b.u[:words].numpy().view(dtype)[:count].copy()

    # ---- launches
    def run(self, name, threads, site=None, indirect=None, **kw):
        k, block = KERNELS[name]
        args = [self.one, 0] if indirect is None else [indirect[0].u, indirect[1] // 4]
        for a in k.adj.args[2:]:
            v = kw[a.label]
            if isinstance(v, Buf):
                v = v.f if a.type.dtype == wp.float32 else v.u
            args.append(v)
        values = tuple(kw[a.label] for a in k.adj.args[2:] if not isinstance(kw[a.label], Buf))
        key = site or name
        if self.values.get(key) != values:
            self.values[key] = values
            self.rec_dirty = True
        # indirect: launch the slot's most threads (pair kernels: the capacity n); the kernel checks the count
        dim = max(int(threads or kw.get("n", 1)), 1)
        if block:
            wp.launch(k, dim=(-(-dim // block), block), inputs=args, block_dim=block, device=self.device)
        else:
            wp.launch(k, dim=dim, inputs=args, device=self.device)

    def copy(self, src, dst, nbytes, src_off=0, dst_off=0):
        wp.copy(dst.u, src.u, dest_offset=int(dst_off) // 4, src_offset=int(src_off) // 4, count=int(nbytes) // 4)

    def clear(self, b):
        b.u.zero_()

    def flush(self):
        pass

    # ---- CUDA graph of one steady-state step
    def begin_record(self):
        self.rec_dirty = False
        self.capturing = True
        wp.capture_begin(device=self.device)

    def end_record(self):
        graph = wp.capture_end(device=self.device)
        self.capturing = False
        wp.capture_launch(graph)  # a capture records only: run the step now
        return graph

    def replay(self, graph):
        wp.capture_launch(graph)


class CudaSolver(GpuSolver):
    device = WarpGpu

    def network_setup(self, weights):
        print(json.dumps({"note": "loading the CUDA kernels; the first run compiles them (1-3 minutes, then cached)"}),
              flush=True)
        for module in (cuda_kernels, cuda_net):
            wp.load_module(module, device=self.g.device)
        self.net = cuda_net.Network(weights, self.model, self.g.device)

    def network(self, cand):
        self.net(self.grad.f, self.pinned.u, self.lastg.f, self.lastu.f, self.ls.f, cand.f, self.raw.f,
                 self.ls_new.f, self.prop.f)
