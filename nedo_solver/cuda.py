"""NVIDIA backend (Warp, CUDA): the WebGPU solver's steps as Warp kernels, the steady-state step replayed as a
CUDA graph, and the learned optimizer as nedo's fused fp16 pipeline on the tensor cores.

Needs only the NVIDIA driver and the warp-lang wheel (Linux / Windows x86-64)."""
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import warp as wp

wp.config.quiet = True

from . import cuda_kernels, cuda_net  # noqa: E402
from .cuda_kernels import KERNELS, LANES  # noqa: E402
from . import cpu  # noqa: E402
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
        # grid-stride kernels run at most `groups` warps (64 per SM measured best on an RTX 3080 Laptop)
        self.groups = int(os.environ.get("NEDO_CUDA_GROUPS", 0)) or 64 * self.device.sm_count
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
            v = kw.get(a.label, 0)  # `groups` is set below
            if isinstance(v, Buf):
                v = v.f if a.type.dtype == wp.float32 else v.u
            args.append(v)
        values = tuple(kw.get(a.label) for a in k.adj.args[2:] if not isinstance(kw.get(a.label), Buf))
        key = site or name
        if self.values.get(key) != values:
            self.values[key] = values
            self.rec_dirty = True
        # indirect: launch the slot's most threads (pair kernels: the capacity n); the kernel checks the count
        dim = max(int(threads or kw.get("n", 1)), 1)
        if name in LANES:  # grid-stride kernel: `groups` items at a time, LANES threads each
            dim = min(dim, 32 * self.groups // LANES[name]) * LANES[name]
            args[-1] = dim // LANES[name]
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

    def __init__(self, model, weights, body_faces, body_first, config, **kw):
        super().__init__(model, weights, body_faces, body_first, config, **kw)
        if self.nc:
            self._body_meshes(np.asarray(body_faces), np.asarray(body_first, F32))

    def _body_meshes(self, faces, first):
        """One Warp mesh (BVH) per collider component over the bnext buffer (bcur with track_body: the closest
        point is found there, then carried to bnext); refit every step."""
        dev, g = self.g.device, self.g
        self.bsearch = self.bcur if self.config.track_body else self.bnext
        g.write(self.bsearch, first)  # build each BVH on real positions
        self.bvec = wp.array(ptr=self.bsearch.f.ptr, dtype=wp.vec3, shape=(len(first),), device=dev)
        parts = [p[p >= 0].ravel() for p in self.body_parts]
        cf = [faces[ids].astype(np.int32) for ids in parts]
        self.meshes = [wp.Mesh(points=self.bvec, indices=wp.array(f.ravel(), dtype=wp.int32, device=dev)) for f in cf]
        self.mesh_ids = wp.array([m.id for m in self.meshes], dtype=wp.uint64, device=dev)
        self.cfaces = wp.array(np.concatenate(cf).ravel(), dtype=wp.int32, device=dev)
        self.foff = wp.array(np.cumsum([0] + [len(f) for f in cf])[:-1], dtype=wp.int32, device=dev)
        verts = [np.unique(f) for f in cf]
        self.cverts = wp.array(np.concatenate(verts), dtype=wp.int32, device=dev)
        self.ccomp = wp.array(np.concatenate([np.full(len(v), c) for c, v in enumerate(verts)]), dtype=wp.int32,
                              device=dev)
        self.blo, self.bhi = (wp.zeros((self.nc, 3), dtype=wp.float32, device=dev) for _ in range(2))
        self.prev_face = wp.full(self.n * self.nc, -1, dtype=wp.int32, device=dev)
        # nedo graph mode: vertices this far outside a component's box get no contact plane
        self.cull = max(0.05, self.model.config.body_contact_radius + self.config.query_radius)

    def query(self, kind, x, order, off, cell, count):
        if not hasattr(self, "packs"):
            m, b = self.model, self.g.buf
            self.packs = {k: (b(nbytes=4 * c * len(p)), b(nbytes=12 * c * len(p)))
                          for k, c, p in (("vt", 3, m.faces), ("ee", 2, m.edges))}
        pv, pc = self.packs[kind]
        k, prims = (3, self.faces) if kind == "vt" else (2, self.edges)
        self.g.run("pack_prims", count, site="pack" + kind, indirect=self.slot("scatter", 0, count, True), x=x,
                   prims=prims, order=order, pv=pv, pc=pc, n=count, k=k)
        r = self.config.query_radius
        if kind == "vt":
            nv = self.model.collide_count  # soft-body inside vertices (last) never collide
            self.grun("query_vt", 0, nv, True, x=x, pv=pv, pc=pc, order=order, offsets=off, cell=cell,
                      fptr=self.vt_fptr, fidx=self.vt_fidx, out=self.pairs["vt"], count=self.dstate, n=nv,
                      nprim=count, radius=r, cap=self.cap["vt"])
        else:
            self.grun("query_ee", 0, count, True, pv=pv, pc=pc, order=order, offsets=off, cell=cell,
                      fptr=self.ee_fptr, fidx=self.ee_fidx, out=self.pairs["ee"], count=self.dstate, n=count,
                      radius=r, cap=self.cap["ee"], edge_eps=self.config.edge_eps)

    def evaluate_async(self, pos=None):
        """As GpuSolver.evaluate_async, with the cloth contact terms summed on the GPU (no pair readback)."""
        pos = self.pos if pos is None else pos
        dev, n, m, c = self.g.device, self.n, self.model, self.model.config
        p = self.energy._params(None, None)
        sums = wp.zeros(2, dtype=wp.float64, device=dev)
        npairs = self.npairs
        if p["cloth_k"] != 0.0 and npairs["vt"] + npairs["ee"]:
            groups = min(npairs["vt"] + npairs["ee"], 65536)
            wp.launch(cuda_kernels.pair_energy, groups, device=dev,
                      inputs=[self.cand.f, pos.f, self.faces.u, self.edges.u, self.pairs["vt"].u, self.pairs["ee"].u,
                              npairs["vt"], npairs["ee"], float(c.cloth_contact_radius), float(p["cloth_k"]),
                              float(p["cloth_mu"]), float(p["eps"]), float(self.config.edge_eps), sums, groups])
        r = lambda b: self.g.read(b, count=3 * n).reshape(n, 3)  # noqa: E731
        body = None
        if self.nc:
            body = tuple(self.g.read(b, count=3 * n * self.nc).reshape(n, self.nc, 3)
                         for b in (self.bpts, self.bdisp, self.bnrm))
        snap = (r(self.cand), r(self.inertial), r(pos), body, cpu.Pairs.empty())
        targets = None
        if self.stitch is not None and len(self.stitch[3]):
            targets = self.g.read(self.atarget, count=3 * len(self.stitch[3])).reshape(-1, 3)
        cloth = sums.numpy()
        force = self.force
        if not hasattr(self, "_pool"):
            self._pool = ThreadPoolExecutor(1)

        def work():
            if targets is not None:
                self.energy.targets = targets
            self.energy.force = force
            terms = self.energy.evaluate(*snap)[1]
            terms["cloth_contact"], terms["cloth_friction"] = float(cloth[0]), float(cloth[1])
            return terms
        return self._pool.submit(work)

    def body_contacts(self):
        dev = self.g.device
        for m in self.meshes:
            m.refit()
        wp.launch(cuda_kernels.body_reset, self.nc, inputs=[self.blo, self.bhi], device=dev)
        track = self.config.track_body
        for bx in (self.bnext, self.bcur) if track else (self.bnext,):  # track: the box covers the whole move
            wp.launch(cuda_kernels.body_extent, self.cverts.shape[0],
                      inputs=[bx.f, self.cverts, self.ccomp, self.blo, self.bhi], device=dev)
        wp.launch(cuda_kernels.body_mesh_query, self.n * self.nc,
                  inputs=[self.pos.f, self.bsearch.f, self.bnext.f, self.bcur.f, self.mesh_ids, self.cfaces, self.foff,
                          self.blo, self.bhi, float(self.cull), self.prev_face, self.bpts.f, self.bdisp.f, self.bnrm.f,
                          self.nc, int(track)],
                  device=dev)

    def network_setup(self, weights):
        print(json.dumps({"note": "loading the CUDA kernels; the first run compiles them (1-3 minutes, then cached)"}),
              flush=True)
        for module in (cuda_kernels, cuda_net):
            wp.load_module(module, device=self.g.device)
        self.net = cuda_net.Network(weights, self.model, self.g.device)

    def network(self, cand):
        self.net(self.grad.f, self.pinned.u, self.lastg.f, self.lastu.f, self.ls.f, cand.f, self.raw.f,
                 self.ls_new.f, self.prop.f)
