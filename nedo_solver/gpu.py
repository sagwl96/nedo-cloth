"""WebGPU backend (wgpu-py: Vulkan / Metal / D3D12): same steps as solver.Solver, on the GPU."""
import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import wgpu

from . import cpu
from .shaders import KERNELS, NCELL, gemm_rows, gemm_source, kernel_source

F32 = np.float32
MAX_SLOTS = 64   # indirect-dispatch slots (see GpuSolver.slot)
MAX_ROUNDS = 8   # nedo's DAT rounds in prepare
U = wgpu.BufferUsage
NET_LAYERS = ("input_encoder.0", "input_encoder.2", "blocks.0.projection", "blocks.0.mlp.0", "blocks.0.mlp.2",
              "direction_head.0", "direction_head.2", "scale_head.0", "scale_head.2")


_EXTRAS_SET = False


def _no_indirect_validation():
    """wgpu validates every indirect dispatch with an extra pass (~6 us of GPU time each). All our indirect
    arguments come from the gate kernel, which caps them at 65535, so that check is not needed."""
    global _EXTRAS_SET
    if _EXTRAS_SET:
        return
    _EXTRAS_SET = True
    try:
        from wgpu.backends.wgpu_native.extras import set_instance_extras
        set_instance_extras(flags=["Empty"])
    except Exception:  # older wgpu-py or instance already created: keep the default (slower, still correct)
        pass


class Gpu:
    def __init__(self, power="high-performance"):
        _no_indirect_validation()
        self.adapter = wgpu.gpu.request_adapter_sync(power_preference=power)
        if self.adapter is None:
            raise RuntimeError("no WebGPU adapter")
        lim = self.adapter.limits
        req = {k: lim[k] for k in ("max-storage-buffer-binding-size", "max-buffer-size")}
        req["max-storage-buffers-per-shader-stage"] = min(lim["max-storage-buffers-per-shader-stage"], 12)
        self.device = self.adapter.request_device_sync(required_limits=req)
        self.queue = self.device.queue
        self.pipes, self.uniforms, self.groups = {}, {}, {}
        self.encoder = self.cpass = None
        self.open_sites = set()  # sites whose uniform was (re)written for the commands not yet submitted
        self.rec = None  # list while recording encoder operations (see replay)
        self.rec_dirty = False  # a uniform changed while recording: the recording is not a steady-state step

    def describe(self):
        i = self.adapter.info
        return f"webgpu {i['backend_type']} {i['device']}"

    # ---- buffers
    def buf(self, data=None, nbytes=None, dtype=F32):
        if data is not None:
            a = np.ascontiguousarray(data, dtype).ravel()
            nbytes = a.nbytes
        b = self.device.create_buffer(size=max(int(nbytes), 16), usage=U.STORAGE | U.COPY_SRC | U.COPY_DST | U.INDIRECT)
        if data is not None and a.nbytes:
            self.queue.write_buffer(b, 0, a)
        return b

    def write(self, b, data, dtype=F32):
        a = np.ascontiguousarray(data, dtype).ravel()
        if a.nbytes:
            self.queue.write_buffer(b, 0, a)

    def read(self, b, dtype=F32, count=None):
        self.flush()
        size = None if count is None else max(int(count) * 4, 4)
        return np.frombuffer(self.queue.read_buffer(b, 0, size), dtype)[:count].copy()

    # ---- pipelines
    def _pipeline(self, key, source, kinds):
        if key in self.pipes:
            return self.pipes[key]
        entries = [{"binding": 0, "visibility": wgpu.ShaderStage.COMPUTE,
                    "buffer": {"type": wgpu.BufferBindingType.uniform}}]
        for b, kind in enumerate(kinds, 1):
            t = wgpu.BufferBindingType.read_only_storage if kind in ("f", "u") else wgpu.BufferBindingType.storage
            entries.append({"binding": b, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": t}})
        bgl = self.device.create_bind_group_layout(entries=entries)
        module = self.device.create_shader_module(code=source)
        pipe = self.device.create_compute_pipeline(
            layout=self.device.create_pipeline_layout(bind_group_layouts=[bgl]),
            compute={"module": module, "entry_point": "main"})
        self.pipes[key] = (pipe, bgl)
        return self.pipes[key]

    def _enc(self):
        if self.cpass is not None:
            self.cpass.end()
            self.cpass = None
        if self.encoder is None:
            self.encoder = self.device.create_command_encoder()
        return self.encoder

    def _dispatch(self, key, pipe, bgl, params, buffers, groups):
        """groups: (x, y, z) workgroups, or ("indirect", args_buffer, byte_offset)."""
        values = tuple(v for v, _ in params)
        ent = self.uniforms.get(key)
        if ent is None or ent[1] != values:
            data = np.zeros(max(4, -(-len(params) // 4) * 4), np.uint32)
            for j, (v, t) in enumerate(params):
                data[j] = np.array(v, F32).view(np.uint32) if t == "f32" else int(v)
            if ent is None:
                ent = self.uniforms[key] = [self.device.create_buffer(size=data.nbytes, usage=U.UNIFORM | U.COPY_DST), None]
            elif key in self.open_sites:
                # queue writes land before the pending commands run: two values for one site would collide
                raise RuntimeError(f"uniform of site {key!r} changed within one submit")
            self.queue.write_buffer(ent[0], 0, data)
            ent[1] = values
            self.rec_dirty = True
        self.open_sites.add(key)
        ub = ent[0]
        gkey = (key, tuple(id(b) for b in buffers))
        bg = self.groups.get(gkey)
        if bg is None:
            entries = [{"binding": 0, "resource": {"buffer": ub, "offset": 0, "size": ub.size}}]
            entries += [{"binding": j, "resource": {"buffer": b, "offset": 0, "size": b.size}}
                        for j, b in enumerate(buffers, 1)]
            bg = self.device.create_bind_group(layout=bgl, entries=entries)
            self.groups[gkey] = (bg, buffers)  # keep buffers alive while the group is cached
        else:
            bg = bg[0]
        if self.cpass is None:  # one pass for a run of dispatches; copies/clears end it
            self.cpass = self._enc().begin_compute_pass()
        self.cpass.set_pipeline(pipe)
        self.cpass.set_bind_group(0, bg)
        if groups[0] == "indirect":
            self.cpass.dispatch_workgroups_indirect(groups[1], groups[2])
        else:
            self.cpass.dispatch_workgroups(*groups)
        if self.rec is not None:
            self.rec.append(("d", pipe, bg, groups))

    @staticmethod
    def _grid(groups):
        groups = max(int(groups), 1)
        x = min(groups, 65535)
        return (x, -(-groups // x), 1)

    def run(self, name, threads, site=None, indirect=None, **kw):
        """threads: total invocations, or None with indirect=(args_buffer, byte_offset)."""
        k = KERNELS[name]
        pipe, bgl = self._pipeline(name, None if name in self.pipes else kernel_source(name),
                                   [kind for _, kind in k["bindings"]])
        params = [(kw[p], t) for p, t in k["params"]]
        buffers = [kw[b] for b, _ in k["bindings"]]
        groups = ("indirect", *indirect) if indirect is not None else self._grid(-(-threads // k["wg"]))
        self._dispatch(site or name, pipe, bgl, params, buffers, groups)

    def gemm(self, inp, layer, out, n, K, O, act="none", res=None, site=None):
        tm = gemm_rows(n)
        key = ("gemm", K, O, act, res is not None, tm)
        kinds = ["f", "f", "f", "fw"] + (["f"] if res is not None else [])
        pipe, bgl = self._pipeline(key, None if key in self.pipes else gemm_source(K, O, act, res is not None, tm), kinds)
        bufs = [inp, *layer, out] + ([res] if res is not None else [])
        self._dispatch(site or str(key), pipe, bgl, [(n, "u32")], bufs, (-(-n // (16 * tm)), O // 32, 1))

    def copy(self, src, dst, nbytes, src_off=0, dst_off=0):
        self._enc().copy_buffer_to_buffer(src, int(src_off), dst, int(dst_off), int(nbytes))
        if self.rec is not None:
            self.rec.append(("c", src, int(src_off), dst, int(dst_off), int(nbytes)))

    def clear(self, b):
        self._enc().clear_buffer(b)
        if self.rec is not None:
            self.rec.append(("z", b))

    def flush(self):
        self._enc() if self.cpass is not None else None
        if self.encoder is not None:
            self.queue.submit([self.encoder.finish()])
            self.encoder = None
        self.open_sites.clear()
        if self.rec is not None:
            self.rec.append(("f",))

    def begin_record(self):
        self.flush()
        self.rec, self.rec_dirty = [], False

    def end_record(self):
        ops, self.rec = self.rec, None
        return ops

    def replay(self, ops):
        """Encode and submit recorded operations again (same pipelines, bind groups, buffers; uniforms unchanged).
        Dispatches go straight to wgpu-native: the recorded step already passed wgpu's validation, and `ops`
        keeps every object alive."""
        self.flush()
        try:
            from wgpu.backends.wgpu_native._ffi import ffi, lib
            set_pipe, set_bg = lib.wgpuComputePassEncoderSetPipeline, lib.wgpuComputePassEncoderSetBindGroup
            disp, disp_ind = lib.wgpuComputePassEncoderDispatchWorkgroups, lib.wgpuComputePassEncoderDispatchWorkgroupsIndirect
            null = ffi.NULL
        except Exception:  # shortcut: no raw access in another wgpu-py version -> wgpu-py calls (slower, same work)
            lib = None
        enc = cp = None
        for op in ops:
            if op[0] == "d":
                if cp is None:
                    enc = enc or self.device.create_command_encoder()
                    cp = enc.begin_compute_pass()
                    h = cp._internal
                _, pipe, bg, groups = op
                if lib is None:
                    cp.set_pipeline(pipe)
                    cp.set_bind_group(0, bg)
                    if groups[0] == "indirect":
                        cp.dispatch_workgroups_indirect(groups[1], groups[2])
                    else:
                        cp.dispatch_workgroups(*groups)
                    continue
                set_pipe(h, pipe._internal)
                set_bg(h, 0, bg._internal, 0, null)
                if groups[0] == "indirect":
                    disp_ind(h, groups[1]._internal, groups[2])
                else:
                    disp(h, *groups)
                continue
            if cp is not None:
                cp.end()
                cp = None
            enc = enc or self.device.create_command_encoder()
            if op[0] == "c":
                enc.copy_buffer_to_buffer(op[1], op[2], op[3], op[4], op[5])
            elif op[0] == "z":
                enc.clear_buffer(op[1])
            else:
                self.queue.submit([enc.finish()])
                enc = None
        if cp is not None:
            cp.end()
        if enc is not None:
            self.queue.submit([enc.finish()])


class GpuSolver:
    """Mirror of solver.Solver whose state lives in GPU buffers."""

    device = Gpu  # cuda.CudaSolver swaps in its Warp device

    def __init__(self, model, weights, body_faces, body_first, config, *, prescribe_pins=False, stitch=None):
        self.g = g = self.device()
        self.model, self.config = model, config
        self.n = n = len(model.rest)
        self.pin_ids = np.flatnonzero(model.pinned).astype(np.uint32)
        self.has_pins = len(self.pin_ids) > 0
        self.prescribe_pins = prescribe_pins
        self.energy = cpu.Energy(model, config, stitch)  # metrics only (rare), on readbacks
        self.stitch = stitch
        self.detections = 0
        self.initial_scale = 1e-4
        m, mat, c = model, model.material, model.config
        self.mu_cloth = mat.friction if mat.cloth_friction is None else mat.cloth_friction
        self.eps = float(F32(c.friction_eps * c.dt))

        b = g.buf
        self.faces, self.edges, self.hinges = b(m.faces, dtype=np.uint32), b(m.edges, dtype=np.uint32), b(m.hinges, dtype=np.uint32)
        self.dm, self.area, self.bw = b(m.dm_inverse.reshape(-1, 4)), b(m.face_area), b(m.bending_weight)
        self.brest = b(m.bending_rest if len(m.hinges) else np.zeros(1, F32))
        if m.tets is not None:  # soft bodies
            self.tets, self.tdm = b(m.tets, dtype=np.uint32), b(m.tet_dm_inverse.reshape(-1, 9))
            self.tvol, self.tlame = b(m.tet_volume), b(m.tet_lame)
        self.vmat = b(np.stack((m.vertex_mass, m.vertex_friction), 1))  # per vertex: mass, body friction
        self.fmat = b(m.face_stiffness)  # per face: stretch mu, bulk, slope
        self.pinned = b(m.pinned.astype(np.uint32), dtype=np.uint32)
        self.pin_buf = b(self.pin_ids, dtype=np.uint32)
        self.pins = b(nbytes=12 * max(len(self.pin_ids), 1))
        vec = lambda: b(nbytes=12 * n)  # noqa: E731
        (self.pos, self.vel, self.pvel, self.inertial, self.target, self.cand, self.prop, self.outp, self.ref,
         self.lastg, self.lastu, self.raw, self.grad, self.disp) = (vec() for _ in range(14))
        self.vb, self.fb, self.eb = b(nbytes=24 * n), b(nbytes=24 * len(m.faces)), b(nbytes=24 * len(m.edges))
        self.frac, self.flags = b(nbytes=4 * n), b(nbytes=8)
        self.ls, self.ls_new = b(nbytes=16), b(nbytes=16)
        self.network_setup(weights)

        def filt(keys, rows, width):
            r = keys // width
            ptr_ = np.concatenate(([0], np.cumsum(np.bincount(r, minlength=rows))))
            return b(ptr_, dtype=np.uint32), b(keys % width, dtype=np.uint32)

        self.vt_fptr, self.vt_fidx = filt(m.vt_filter, n, len(m.faces))
        self.ee_fptr, self.ee_fidx = filt(m.ee_filter, len(m.edges), len(m.edges))
        self.keys_f, self.keys_e = b(nbytes=4 * len(m.faces)), b(nbytes=4 * len(m.edges))
        self.order_f, self.order_e = b(nbytes=4 * len(m.faces)), b(nbytes=4 * len(m.edges))
        self.off_f, self.off_e = b(nbytes=4 * (NCELL + 1)), b(nbytes=4 * (NCELL + 1))
        self.cell_f, self.cell_e = b(nbytes=4), b(nbytes=4)
        self.cnt, self.bsum = b(nbytes=4 * NCELL), b(nbytes=4 * 256)  # cnt is zero between detections
        # dstate: [extent VT, extent EE, VT pair count, EE pair count]; live: gate state; status: per-step checks
        self.dstate, self.live, self.status = b(nbytes=16), b(nbytes=16), b(nbytes=16)
        self.table, self.args = b(nbytes=16 * MAX_SLOTS, dtype=np.uint32), b(nbytes=12 * MAX_SLOTS)
        self.slots, self.table_rows = {}, []
        self.cap = {"vt": 32 * n, "ee": 32 * len(m.edges)}
        self._alloc_pairs()
        self.prep_rounds = 2  # prepare() encodes this many DAT rounds; a step that needs more is re-run with all 8
        self.snap = {name: vec() for name in ("pos", "vel", "pvel", "lastg", "lastu", "ref")}
        self.snap_small = b(nbytes=64)  # ls (16 B) | dstate (16 B) | live (16 B) | status (16 B)
        self.epos = vec()  # positions before finish(), for the energy metric
        self.fext, self.force = vec(), None  # external force (wind): zero until a step passes one
        self.program, self.program_snapshot = None, None  # recorded steady-state step (see step)

        self.nc = 0
        self.dummy = b(nbytes=16)
        if len(body_faces):
            q = cpu.BodyQuery(body_faces, len(body_first), body_first)
            groups = np.concatenate(q.parts).astype(np.int64)
            self.ngroups = len(groups)
            crange = np.concatenate(([0], np.cumsum([len(p) for p in q.parts])))
            self.nc = len(q.parts)
            self.body_parts = q.parts
            self.bfaces = b(np.asarray(body_faces), dtype=np.uint32)
            self.bgroups = b(np.where(groups < 0, 0xFFFFFFFF, groups).astype(np.uint32), dtype=np.uint32)
            self.crange = b(crange, dtype=np.uint32)
            self.gb = b(nbytes=36 * self.ngroups)
            self.bnext, self.bcur = b(nbytes=12 * len(body_first)), b(nbytes=12 * len(body_first))
            self.bpts, self.bdisp, self.bnrm = (b(nbytes=12 * n * self.nc) for _ in range(3))
        if stitch is not None:
            idx, ratios, _k, att, _ak = stitch
            self.sidx, self.sratio = b(idx, dtype=np.uint32), b(ratios)
            self.aid, self.atarget = b(att, dtype=np.uint32), b(nbytes=12 * max(len(att), 1))
        self.dat = config.dat
        self.radius = F32(config.dat_gamma * config.query_radius * 0.5)
        self.has_snapshot = False
        self.started = False

    def describe(self):
        return self.g.describe()

    def update_model(self, state):
        """The model's faces, edges, material or rest state changed (tearing, plasticity): upload them, and
        detect contacts again at the next step."""
        g, m = self.g, self.model
        for buf, a, dtype in ((self.faces, m.faces, np.uint32), (self.edges, m.edges, np.uint32),
                              (self.dm, m.dm_inverse.reshape(-1, 4), F32), (self.area, m.face_area, F32),
                              (self.fmat, m.face_stiffness, F32), (self.bw, m.bending_weight, F32),
                              (self.brest, m.bending_rest, F32)):
            if len(a):
                g.write(buf, a, dtype)
        self.has_snapshot = False

    def network_setup(self, weights):
        """Buffers and weights of the learned optimizer (see network)."""
        b, n, m = self.g.buf, self.n, self.model
        self.stats = b(nbytes=16)
        self.parts = -(-3 * n // 64)
        self.part = b(nbytes=4 * self.parts)
        self.pool_parts = -(-n // 128)
        self.pool = b(nbytes=4 * 96 * self.pool_parts)
        self.A, self.H, self.H2, self.V, self.M, self.T, self.Z, self.D1 = (b(nbytes=4 * 96 * n) for _ in range(8))
        self.Ubuf = b(nbytes=4 * 384 * n)
        self.feat = b(nbytes=4 * 9 * n)
        self.w = {name: (b(weights[name + ".weight"]), b(weights[name + ".bias"])) for name in NET_LAYERS}
        self.norm = {name: (b(weights[name + ".weight"]), b(weights[name + ".bias"]))
                     for name in ("blocks.0.norm1", "blocks.0.norm2", "output_norm")}
        ptr, nbr = cpu.mesh_graph(m.network_edges, n)
        self.gptr, self.gnbr = b(ptr, dtype=np.uint32), b(nbr, dtype=np.uint32)
        self.free_count = float(max((~m.pinned).sum() * 3, 1))

    def _alloc_pairs(self):
        b = self.g.buf
        self.pairs = {k: b(nbytes=8 * self.cap[k]) for k in ("vt", "ee")}
        self.snap_pairs = {k: b(nbytes=8 * self.cap[k]) for k in ("vt", "ee")}

    @property
    def npairs(self):
        c = self.g.read(self.dstate, np.uint32, 4)
        return {"vt": int(min(c[2], self.cap["vt"])), "ee": int(min(c[3], self.cap["ee"]))}

    # ---------------------------------------------------------------- GPU-side gating
    def slot(self, name, kind, threads, gated):
        """Indirect-args slot for a dispatch: kind 0 fixed threads, 1 VT pairs, 2 EE pairs; gated = only when live."""
        key = (name, kind, int(threads), bool(gated))
        if key not in self.slots:
            if len(self.table_rows) >= MAX_SLOTS:
                raise RuntimeError("too many dispatch slots")
            self.slots[key] = len(self.table_rows)
            self.table_rows.append((kind, int(threads), KERNELS[name]["wg"], int(bool(gated))))
            self.g.write(self.table, np.array(self.table_rows, np.uint32), np.uint32)
            # arguments of a new slot are only valid after the next gate dispatch
            self.gate(2)
        return (self.args, 12 * self.slots[key])

    def grun(self, name, kind, threads, gated, **kw):
        self.g.run(name, threads, site=kw.pop("site", name), indirect=self.slot(name, kind, threads, gated), **kw)

    def gate(self, mode):
        self.g.run("gate", 64, site=f"gate{mode}", flags=self.flags, live=self.live, dstate=self.dstate,
                   table=self.table, args=self.args, status=self.status, nslots=MAX_SLOTS, mode=mode,
                   cap_vt=self.cap["vt"], cap_ee=self.cap["ee"])

    # ---------------------------------------------------------------- pieces
    def positions(self, state):
        return self.g.read(self.pos, count=3 * self.n).reshape(-1, 3)

    def set_pins(self, x, pins):
        if self.has_pins:  # pin targets: written once per step by _step_writes
            self.g.run("set_pins", len(self.pin_ids), site="pins", x=x, ids=self.pin_buf, pins=self.pins, n=len(self.pin_ids))

    def detect(self, x, mode=3):
        """Collision detection on the GPU, run only if the gate (mode, see the gate kernel) says live."""
        g, m = self.g, self.model
        self.gate(mode)
        if x is not self.ref:
            self.grun("copy_f", 0, 3 * self.n, True, site="copy_ref", src=x, dst=self.ref, n=3 * self.n)
        self.grun("zero_u", 0, 4, True, site="zero_dstate", buf=self.dstate, n=4)
        r = self.config.query_radius
        for kind, slot, prims, k, keys, order, off, cell in (
                ("vt", 0, self.faces, 3, self.keys_f, self.order_f, self.off_f, self.cell_f),
                ("ee", 1, self.edges, 2, self.keys_e, self.order_e, self.off_e, self.cell_e)):
            count = len(m.faces) if kind == "vt" else len(m.edges)
            self.grun("grid_extent", 0, count, True, site="ext" + kind, x=x, prims=prims, ext=self.dstate,
                      n=count, k=k, slot=slot)
            self.grun("grid_keys", 0, count, True, site="keys" + kind, x=x, prims=prims, ext=self.dstate, keys=keys,
                      cell=cell, n=count, k=k, radius=r, pair_margin=int(kind == "ee"), slot=slot)
            self.grun("hist", 0, count, True, site="hist" + kind, keys=keys, cnt=self.cnt, n=count)
            self.grun("scan_block", 0, NCELL // 4, True, cnt=self.cnt, off=off, bsum=self.bsum, pad=0)
            self.grun("scan_top", 0, 256, True, bsum=self.bsum, off=off, ncell=NCELL)
            self.grun("scan_add", 0, NCELL, True, off=off, bsum=self.bsum, ncell=NCELL)
            self.grun("scatter", 0, count, True, site="scatter" + kind, keys=keys, off=off, cnt=self.cnt, order=order,
                      n=count)
            self.query(kind, x, order, off, cell, count)
        self.gate(2)  # pair counts changed: refresh pair-sized dispatch arguments, record the counts in status
        self.has_snapshot = True

    def query(self, kind, x, order, off, cell, count):
        """Contact pairs from the sorted grid (order, cell offsets) into self.pairs[kind]; counts in dstate."""
        r = self.config.query_radius
        if kind == "vt":
            nv = self.model.collide_count  # soft-body inside vertices (last) never collide
            self.grun("query_vt", 0, nv, True, x=x, faces=self.faces, order=order, offsets=off, cell=cell,
                      fptr=self.vt_fptr, fidx=self.vt_fidx, out=self.pairs["vt"], count=self.dstate,
                      n=nv, radius=r, cap=self.cap["vt"])
        else:
            self.grun("query_ee", 0, count, True, x=x, edges=self.edges, order=order, offsets=off,
                      cell=cell, fptr=self.ee_fptr, fidx=self.ee_fidx, out=self.pairs["ee"], count=self.dstate,
                      n=count, radius=r, cap=self.cap["ee"], edge_eps=self.config.edge_eps)

    def project(self, proposed, current, gated=False):
        """DAT into self.outp; sets flags[0] (refresh). gated: run only if live (prepare rounds after the first)."""
        g, m = self.g, self.model
        nb = max(len(m.faces), len(m.edges))
        if gated:
            run = lambda name, threads, **kw: self.grun(name, 0, threads, True, **kw)  # noqa: E731
        else:
            run = lambda name, threads, **kw: g.run(name, threads, **kw)  # noqa: E731
        run("dat_init", self.n, proposed=proposed, origin=current, disp=self.disp, vb=self.vb, frac=self.frac,
            flags=self.flags, n=self.n)
        run("dat_bounds", nb, origin=current, disp=self.disp, faces=self.faces, edges=self.edges, fb=self.fb,
            eb=self.eb, nf=len(m.faces), ne=len(m.edges))
        self.grun("dat_vt", 1, 0, gated, origin=current, disp=self.disp, vb=self.vb, fb=self.fb, faces=self.faces,
                  pairs=self.pairs["vt"], frac=self.frac, dstate=self.dstate, n=self.cap["vt"], slot=2,
                  gamma=self.config.dat_gamma)
        self.grun("dat_ee", 2, 0, gated, origin=current, disp=self.disp, eb=self.eb, edges=self.edges,
                  pairs=self.pairs["ee"], frac=self.frac, dstate=self.dstate, n=self.cap["ee"], slot=3,
                  gamma=self.config.dat_gamma)
        run("dat_apply", self.n, reference=self.ref, origin=current, disp=self.disp, frac=self.frac, out=self.outp,
            flags=self.flags, n=self.n, radius=self.radius, refresh_radius=self.radius * F32(1 - 1e-6))

    def gradient(self, x):
        g, m, c = self.g, self.model, self.model.config
        body = (self.bpts, self.bdisp, self.bnrm) if self.nc else (self.dummy,) * 3
        g.run("vertex_grad", self.n, x=x, inertial=self.inertial, current=self.pos, vmat=self.vmat, bpts=body[0],
              bdisp=body[1], bnrm=body[2], fext=self.fext, grad=self.grad, n=self.n, nc=self.nc, dt=c.dt, gravity=c.gravity,
              radius=c.body_contact_radius, k=c.body_contact_stiffness, eps=self.eps)
        g.run("elastic_grad", max(len(m.faces), len(m.hinges)), x=x, faces=self.faces, dm=self.dm, area=self.area,
              fmat=self.fmat, hinges=self.hinges, bw=self.bw, brest=self.brest, grad=self.grad, nf=len(m.faces),
              nh=len(m.hinges))
        if m.tets is not None:
            g.run("tet_grad", len(m.tets), x=x, tets=self.tets, tdm=self.tdm, tvol=self.tvol, tlame=self.tlame,
                  grad=self.grad, nt=len(m.tets))
        if c.cloth_contact_stiffness != 0.0:
            common = dict(x=x, current=self.pos, grad=self.grad, radius=c.cloth_contact_radius,
                          k=c.cloth_contact_stiffness, mu=self.mu_cloth, eps=self.eps)
            self.grun("vt_grad", 1, 0, False, faces=self.faces, pairs=self.pairs["vt"], dstate=self.dstate,
                      n=self.cap["vt"], slot=2, **common)
            self.grun("ee_grad", 2, 0, False, edges=self.edges, pairs=self.pairs["ee"], dstate=self.dstate,
                      n=self.cap["ee"], slot=3, edge_eps=self.config.edge_eps, **common)
        if self.stitch is not None:
            idx, _r, k, att, ak = self.stitch
            g.run("stitch_grad", max(len(idx), len(att)), x=x, sidx=self.sidx, ratio=self.sratio, aid=self.aid,
                  atarget=self.atarget, grad=self.grad, ns=len(idx), na=len(att), k=k, ak=ak)

    def network(self, cand):
        """Learned optimizer: proposal = cand + exp(log_scale') * direction, into self.prop."""
        g, n, w, nm = self.g, self.n, self.w, self.norm
        g.run("net_raw", 3 * n, grad=self.grad, pinned=self.pinned, raw=self.raw, part=self.part, n=n)
        g.run("net_reduce", 64, site="red0", part=self.part, stats=self.stats, nparts=self.parts, mode=0, count=self.free_count)
        g.run("net_sq", 3 * n, raw=self.raw, stats=self.stats, part=self.part, n=n)
        g.run("net_reduce", 64, site="red1", part=self.part, stats=self.stats, nparts=self.parts, mode=1, count=self.free_count)
        g.run("net_feat", n, raw=self.raw, lastg=self.lastg, lastu=self.lastu, ls=self.ls, pinned=self.pinned,
              stats=self.stats, feat=self.feat, n=n)
        g.run("net_enc1", 96 * n, feat=self.feat, w=w["input_encoder.0"][0], b=w["input_encoder.0"][1], out=self.A, n=n)
        g.gemm(self.A, w["input_encoder.2"], self.H, n, 96, 96)
        g.run("layernorm", 32 * n, site="ln1", x=self.H, g=nm["blocks.0.norm1"][0], b=nm["blocks.0.norm1"][1], out=self.V, n=n)
        g.run("neighbor_mean", 96 * n, v=self.V, ptr=self.gptr, nbr=self.gnbr, out=self.M, n=n)
        g.gemm(self.M, w["blocks.0.projection"], self.H2, n, 96, 96, res=self.H, site="proj")
        g.run("layernorm", 32 * n, site="ln2", x=self.H2, g=nm["blocks.0.norm2"][0], b=nm["blocks.0.norm2"][1], out=self.T, n=n)
        g.gemm(self.T, w["blocks.0.mlp.0"], self.Ubuf, n, 96, 384, act="gelu")
        g.gemm(self.Ubuf, w["blocks.0.mlp.2"], self.H, n, 384, 96, res=self.H2, site="mlp2")
        g.run("layernorm", 32 * n, site="ln3", x=self.H, g=nm["output_norm"][0], b=nm["output_norm"][1], out=self.Z, n=n)
        g.gemm(self.Z, w["direction_head.0"], self.D1, n, 96, 96, act="silu", site="dir0")
        g.run("pool_partial", 384 * self.pool_parts, z=self.Z, part=self.pool, n=n)
        g.run("scale_head", 384, part=self.pool, w1=w["scale_head.0"][0], b1=w["scale_head.0"][1],
              w2=w["scale_head.2"][0], b2=w["scale_head.2"][1], ls=self.ls, ls_new=self.ls_new,
              nparts=self.pool_parts, n=n)
        g.run("propose", 32 * n, d1=self.D1, w=w["direction_head.2"][0], b=w["direction_head.2"][1],
              ls_new=self.ls_new, cand=cand, out=self.prop, n=n)

    # ---------------------------------------------------------------- solver steps
    def _snapshot(self, restore=False):
        """Copy the state a step changes to the snapshot buffers (or back, restore=True)."""
        g = self.g
        big = [(getattr(self, k), v, 12 * self.n) for k, v in self.snap.items()]
        big += [(self.pairs[k], self.snap_pairs[k], 8 * self.cap[k]) for k in ("vt", "ee")]
        for live_buf, snap_buf, nbytes in big:
            g.copy(*((snap_buf, live_buf) if restore else (live_buf, snap_buf)), nbytes)
        for j, buf in enumerate((self.ls, self.dstate, self.live, self.status)):
            if restore:
                g.copy(self.snap_small, buf, 16, src_off=16 * j)
            else:
                g.copy(buf, self.snap_small, 16, dst_off=16 * j)

    def prepare(self, state, body_cur, body_next, pins, attach, rounds=None):
        g, c = self.g, self.model.config
        if not self.started:
            g.write(self.pos, state.positions)
            g.write(self.vel, state.velocity)
            g.copy(self.vel, self.pvel, 12 * self.n)
            g.write(self.ls, np.full(3, math.log(self.initial_scale), F32))
            g.clear(self.lastg)
            g.clear(self.lastu)
            self.started = True
        self._snapshot()
        self.gate(2)  # pair-sized dispatch arguments from the current pair counts
        if self.prescribe_pins:
            self.set_pins(self.pos, pins)
        if self.nc:
            self.body_contacts()
        dt = c.dt
        damping = math.exp(-c.damping_rate * dt) if c.damping_rate else 1.0
        gstep = F32(c.gravity * dt * dt)
        mode = {"inertial": 0, "adaptive": 1, "gravity": 2}[self.config.initialization]
        same = mode == 0 or gstep == 0
        g.run("predict", self.n, pos=self.pos, vel=self.vel, pvel=self.pvel, inertial=self.inertial, goal=self.target,
              n=self.n, vel_scale=F32(dt * damping), dt=dt, gstep=gstep, mode=0 if same else mode)
        if self.nc and self.config.track_body:  # fast colliders: start outside them (cpu.push_out)
            g.run("push_out", self.n, x=self.target, pts=self.bpts, nrm=self.bnrm, n=self.n, nc=self.nc,
                  radius=c.body_contact_radius)
            same = False
        self.set_pins(self.inertial, pins)
        self.set_pins(self.target, pins)
        if not self.dat:
            if c.cloth_contact_stiffness == 0.0:
                g.clear(self.dstate)
                self.gate(2)
            else:
                self.detect(self.target)
            g.copy(self.target, self.cand, 12 * self.n)
            return
        if not self.config.reuse_contacts or not self.has_snapshot:
            self.detect(self.pos)
        g.copy(self.pos, self.cand, 12 * self.n)
        goal = self.inertial if same else self.target
        # nedo: up to 8 rounds of [project, accept, stop unless refresh, detect]. Here rounds after the first run
        # only while the GPU gate is live; step() re-runs the step with all 8 if `rounds` was not enough.
        rounds = 1 if same else (rounds or self.prep_rounds)
        for r in range(rounds):
            self.project(goal, self.cand, gated=r > 0)
            if r == 0:
                g.copy(self.outp, self.cand, 12 * self.n)
            else:
                self.grun("copy_f", 0, 3 * self.n, True, site="copy_cand", src=self.outp, dst=self.cand, n=3 * self.n)
            self.detect(self.cand, mode=0 if r == 0 else 1)
        if rounds < MAX_ROUNDS and not same:
            g.copy(self.live, self.status, 4, dst_off=8)  # still live: nedo would have run another round

    def body_contacts(self):
        """Closest collider point, its motion and the outward normal for every (vertex, collider component)."""
        g = self.g
        track = self.config.track_body
        bs = self.bcur if track else self.bnext  # the collider the closest point is found on (cpu.BodyQuery)
        g.run("body_bounds", self.ngroups, bx=bs, bfaces=self.bfaces, groups=self.bgroups, gb=self.gb,
              ng=self.ngroups)
        g.run("body_query", self.n * self.nc, x=self.pos, bs=bs, bnext=self.bnext, bcur=self.bcur, bfaces=self.bfaces,
              groups=self.bgroups, gb=self.gb, crange=self.crange, pts=self.bpts, disp=self.bdisp, nrm=self.bnrm,
              n=self.n, nc=self.nc, track=int(track))

    def _step_writes(self, body_cur, body_next, pins, attach, force=None):
        """Every per-step input upload (queue writes: they land before the step's first submit)."""
        g = self.g
        if force is not None or self.force is not None:
            g.write(self.fext, np.zeros((self.n, 3), F32) if force is None else force)
            self.force = force
        g.write(self.status, np.zeros(3, np.uint32), np.uint32)  # per-step checks; status[3] (detections) stays
        if attach is not None:
            g.write(self.atarget, attach)
        if self.has_pins:
            g.write(self.pins, pins)
        if self.nc:
            g.write(self.bnext, body_next)
            g.write(self.bcur, body_cur)

    def iterate(self, pins):
        g = self.g
        self.gradient(self.cand)
        self.network(self.cand)
        self.set_pins(self.prop, pins)
        proposal = self.prop
        if self.dat:
            self.project(self.prop, self.cand)
            self.detect(self.outp, mode=0)  # runs on the GPU only if the projection asked for a refresh
            proposal = self.outp
        g.copy(self.raw, self.lastg, 12 * self.n)
        g.copy(self.ls_new, self.ls, 12)
        g.run("history", 3 * self.n, prop=proposal, cand=self.cand, lastu=self.lastu, n=self.n)

    def step(self, state, body_cur, body_next, pins=None, attach=None, compute_energy=False, force=None):
        """One time step, fully queued on the GPU; one status readback at the end. If a pair buffer overflowed or
        the prepare rounds ran out, the step is restored from its snapshot and run again (bigger buffer / 8 rounds)."""
        g = self.g
        has_snapshot, rounds = self.has_snapshot, None
        while True:
            # Steady-state steps issue identical commands: replay the recorded step (like a CUDA graph).
            replay = self.program is not None and rounds is None and has_snapshot == self.program_snapshot
            record = not replay and rounds is None and self.started and os.environ.get("NEDO_SOLVER_REPLAY") != "0"
            self._step_writes(body_cur, body_next, pins, attach, force)  # uploads stay outside the recording
            if replay:
                g.replay(self.program)
            else:
                if record:
                    g.begin_record()
                self.prepare(state, body_cur, body_next, pins, attach, rounds)
                g.flush()  # no readback: the GPU starts while Python encodes the next part
                for _ in range(self.config.iterations):
                    self.iterate(pins)
                    g.flush()
                g.copy(self.pos, self.epos, 12 * self.n)  # always, so every step has the same commands
                g.run("finish", 3 * self.n, cand=self.cand, pos=self.pos, vel=self.vel, pvel=self.pvel, n=self.n,
                      dt=self.model.config.dt)
                g.flush()
                ops = g.end_record() if record else None
            st = g.read(self.status, np.uint32, 4)  # waits for the step
            over = {k: int(st[j]) for j, k in enumerate(("vt", "ee")) if st[j] > self.cap[k]}
            if not over and not st[2]:
                if record and not g.rec_dirty:
                    self.program, self.program_snapshot = ops, has_snapshot
                break
            self.has_snapshot = has_snapshot
            if st[2]:  # this scene needs more DAT rounds: encode all of them from now on
                rounds = self.prep_rounds = MAX_ROUNDS
                self.program = None
            if over:
                self._grow(over)
            self._snapshot(restore=True)
        self.detections = int(st[3])
        if not self.config.reuse_contacts:
            self.has_snapshot = False
        state.frame += 1
        return self.evaluate_async(pos=self.epos) if compute_energy else {}

    def _grow(self, need):
        """Bigger pair buffers; the snapshot's pairs move to the new snapshot buffers."""
        self.program = None  # recorded commands use the old buffers
        old_snap, old_cap = self.snap_pairs, dict(self.cap)
        for k, total in need.items():
            self.cap[k] = max(int(total * 1.5) + 64, 2 * self.cap[k])
        self._alloc_pairs()
        for k in ("vt", "ee"):
            self.g.copy(old_snap[k], self.snap_pairs[k], 8 * old_cap[k])

    def readback(self, pos=None):
        """Current candidate, inertial, positions (or `pos` buffer), body contact and pairs as NumPy."""
        r = lambda b, k=3: self.g.read(b, count=k * self.n).reshape(self.n, -1)  # noqa: E731
        body = None
        if self.nc:
            body = tuple(self.g.read(b, count=3 * self.n * self.nc).reshape(self.n, self.nc, 3)
                         for b in (self.bpts, self.bdisp, self.bnrm))
        npairs = self.npairs
        p = {k: self.g.read(self.pairs[k], np.uint32, 2 * npairs[k]).reshape(-1, 2).astype(np.int32)
             for k in ("vt", "ee")}
        pairs = cpu.Pairs(p["vt"][:, 0], p["vt"][:, 1], p["ee"][:, 0], p["ee"][:, 1])
        return r(self.cand), r(self.inertial), r(self.pos if pos is None else pos), body, pairs

    def evaluate_async(self, pos=None):
        """Read back now, run the CPU energy on a worker thread (one worker: results stay in order). -> Future."""
        snap = self.readback(pos)
        targets = None
        if self.stitch is not None and len(self.stitch[3]):
            targets = self.g.read(self.atarget, count=3 * len(self.stitch[3])).reshape(-1, 3)
        force = self.force
        if not hasattr(self, "_pool"):
            self._pool = ThreadPoolExecutor(1)

        def work():
            if targets is not None:
                self.energy.targets = targets
            self.energy.force = force
            return self.energy.evaluate(*snap)[1]
        return self._pool.submit(work)
