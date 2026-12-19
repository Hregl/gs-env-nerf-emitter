"""Dr.Jit custom op: query a Gaussian-splat environment inside Mitsuba.

Mirrors the structure of ``nerf_emitter_op`` so it works with Dr.Jit 0.4.4
(the version shipped with Mitsuba 3.4.1); ``dr.wrap`` is not available there.

Inputs are two ``mi.TensorXf`` of shape (3, N) (origin, direction components),
output is the flattened (3N,) radiance tensor; the emitter unravels it to
``mi.Color3f``.
"""
from __future__ import annotations

import drjit as dr
import mitsuba as mi
import torch

from emitters.nerf_op import drjit_to_torch, torch_to_drjit, torch_ensure_shape

GS_OP_STATS = {"calls": 0, "rays": 0, "saved": False}
_GSHELL_STATS = {"calls": 0, "rays": 0, "fb": 0}
GS_DIR_STATS = {"fwd_calls": 0, "fwd_rays": 0, "bwd_calls": 0, "bwd_rays": 0,
                "jvp_rejected": 0, "dc_fallbacks_rejected": 0}


def _aux_sig(aux, keys):
    out = []
    for k in keys:
        t = aux[k]
        out.append((k, id(t), t.data_ptr(), int(getattr(t, "_version", -1)),
                    tuple(t.shape), str(t.dtype)))
    return tuple(out)
# §4.78 in-situ timing: paired CUDA events per query call, recorded without
# synchronising and read once at process exit.
EVENTS = []
# Accumulator for dL/dSH when the environment is trainable (GS_TRAIN_LIGHT=1).
# The pipeline allocates it on the first backward and steps it per training
# step; it is never touched when the light is frozen.
LIGHT_GRAD = {"buf": None}


def _log_call(o, d):
    GS_OP_STATS["calls"] += 1
    n = int(o.shape[0])
    GS_OP_STATS["rays"] += n
    c = GS_OP_STATS["calls"]
    if c <= 5 or c % 100 == 0:
        print(f"[gsop] call {c} N={n} total={GS_OP_STATS['rays']}", flush=True)
    import os
    if (os.environ.get("GS_SAVE_RAYS") == "1" and not GS_OP_STATS["saved"]
            and n >= 1024):
        torch.save({"o": o.detach().cpu(), "d": d.detach().cpu()},
                   "D:/projPaperNew/results/real_rays_diag.pt")
        GS_OP_STATS["saved"] = True
        print(f"[gsop] saved real rays: {n}", flush=True)


def _ev_enabled():
    import os
    return os.environ.get("GS_EVENTS") == "1"


def _ev_begin(phase, n, extra=None):
    if not _ev_enabled():
        return None
    try:
        s = torch.cuda.current_stream()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record(s)
        return {"phase": phase, "n": int(n), "stream": int(s.cuda_stream),
                "e0": e0, "e1": e1, "extra": dict(extra or {})}
    except Exception:
        return None


def _ev_finish(ev):
    if ev is None:
        return
    try:
        ev["e1"].record(torch.cuda.current_stream())
        EVENTS.append(ev)
    except Exception:
        pass


def _dump_events():
    if not _ev_enabled():
        return
    import json
    import os
    try:
        torch.cuda.synchronize()
    except Exception:
        pass
    rows = []
    for ev in EVENTS:
        try:
            rows.append({"phase": ev["phase"], "n": ev["n"], "stream": ev["stream"],
                         "ms": float(ev["e0"].elapsed_time(ev["e1"])),
                         **ev["extra"]})
        except Exception:
            pass
    out = {"rows": rows}
    for ph in ("fwd", "bwd"):
        rs = [r for r in rows if r["phase"] == ph]
        if rs:
            out[ph] = {"calls": len(rs), "rays": int(sum(r["n"] for r in rs)),
                       "ms_sum": float(sum(r["ms"] for r in rs)),
                       "s_sum": float(sum(r["ms"] for r in rs)) / 1e3,
                       "streams": sorted(set(r["stream"] for r in rs))}
    p = os.environ.get("GS_EVENTS_OUT",
                       "D:/projPaperNew/results/teapot_prof77/events.json")
    try:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        json.dump(out, open(p, "w"), indent=1)
    except Exception:
        pass
    print("[gsev] fwd %s bwd %s" % (out.get("fwd"), out.get("bwd")), flush=True)


if _ev_enabled():
    import atexit as _atexit
    _atexit.register(_dump_events)


def gs_env_op(o_tensor, d_tensor, gs, cfg, index=None):
    class GSOp(dr.CustomOp):
        def eval(self, *args):
            self.args = args
            self.args_torch = drjit_to_torch(self.args)
            o = self.args_torch[0].t().contiguous()
            d = self.args_torch[1].t().contiguous()
            _log_call(o, d)
            _ev = _ev_begin("fwd", o.shape[0])
            import os, time, json, hashlib
            trace = os.environ.get("GS_TRACE") == "1"
            if trace:
                key = hashlib.md5(o.detach().cpu().numpy().tobytes()
                                  + d.detach().cpu().numpy().tobytes()).hexdigest()
                t0 = time.perf_counter()
            from gs_env.query import query, query_indexed
            _probe = hasattr(gs, "probe_query")
            # Chunked forward: the 512^2 / high-spp renders issue very large
            # wavefronts (index.select alone allocates (m, candidate_k) int64),
            # so the query is evaluated in bounded ray chunks and concatenated.
            _FCH = int(os.environ.get("GS_OP_FORWARD_CHUNK", "65536"))
            # §5.2 fast isotropic path (see gs_env/fast_query.py).  Only used
            # when the entry requests it, an index exists and the light is
            # frozen; otherwise the original query runs unchanged.
            _fast_env = None
            if (os.environ.get("GS_FAST_QUERY", "0") == "1" and index is not None
                    and not gs.sh.requires_grad and not _probe):
                try:
                    from gs_env import fast_query as _fq
                    if os.environ.get("GS_FAST_MODE", "v3").startswith("cuda_shell"):
                        from gs_env.shell_cuda import get_shell as _get_shell
                        _fast_env = _get_shell(gs, _fq.BOUNDARY)
                    else:
                        _fast_env = _fq.get_fast(gs, index)
                except Exception as _fe:
                    print("[gsfast] unavailable:", repr(_fe)[:200], flush=True)
                    _fast_env = None
            _shell_probe = getattr(gs, "_shell_cuda", None)
            _dir_expected = (getattr(_shell_probe, "_dir", None) is not None)
            _fmode = os.environ.get("GS_FAST_MODE", "v3")
            if _dir_expected and (not _fmode.startswith("cuda_shell")
                                  or _fast_env is None
                                  or _fast_env is not _shell_probe):
                GS_DIR_STATS["dc_fallbacks_rejected"] += 1
                raise RuntimeError("direction table is active; refusing non-cuda_shell "
                                   "forward path that would fall back to DC")
            if _fast_env is not None:
                if _fmode.startswith("cuda_shell"):
                    # §5.3: fused shell-indexed kernel + sparse PyTorch backward
                    _se = _fast_env
                    _outs = []
                    _auxs = []
                    for _st in range(0, o.shape[0], _FCH):
                        _en = min(_st + _FCH, o.shape[0])
                        _L, _aux = _se.forward(o[_st:_en], d[_st:_en], cfg)
                        _outs.append(_L.float())
                        _auxs.append({k: _aux[k] for k in
                                      ("ids", "valid", "keep", "local",
                                       "enc", "valid_raw")})
                    self.res_torch = torch.cat(_outs, 0) if len(_outs) > 1 else _outs[0]
                    self._fast_env = _se.bf            # backward compositor
                    self._fast_aux = {k: torch.cat([a[k] for a in _auxs], 0)
                                      for k in ("ids", "valid", "keep", "local")}
                    self._shell_env = _se
                    self._fast_is_dir = bool(_se._dir is not None)
                    self._fast_dir_token = _se.dir_token() if self._fast_is_dir else None
                    self._fast_aux_sig = (_aux_sig(self._fast_aux,
                                                   ("ids", "valid", "keep", "local"))
                                          if self._fast_is_dir else None)
                    self._fast_aux_raw = {
                        "enc": torch.cat([a["enc"] for a in _auxs], 0),
                        "valid_raw": torch.cat([a["valid_raw"] for a in _auxs], 0),
                        "keep": torch.cat([a["keep"] for a in _auxs], 0)}
                    _GSHELL_STATS["calls"] += 1
                    _GSHELL_STATS["rays"] += int(o.shape[0])
                    _GSHELL_STATS["fb"] += _se.fallback_rays
                    if self._fast_is_dir:
                        GS_DIR_STATS["fwd_calls"] += 1
                        GS_DIR_STATS["fwd_rays"] += int(o.shape[0])
                    _se.fallback_rays = 0
                    if _GSHELL_STATS["calls"] % 20 == 0:
                        print("[gsshell] calls=%d rays=%d fallback_rays=%d dir=%s"
                              % (_GSHELL_STATS["calls"], _GSHELL_STATS["rays"],
                                 _GSHELL_STATS["fb"], self._fast_is_dir), flush=True)
                else:
                    _outs = []
                    _auxs = []
                    for _st in range(0, o.shape[0], _FCH):
                        _en = min(_st + _FCH, o.shape[0])
                        _L, _aux = _fast_env.forward(o[_st:_en], d[_st:_en], cfg, mode=_fmode)
                        _outs.append(_L.float())
                        _auxs.append({k: _aux[k] for k in ("ids", "valid", "keep", "local")})
                    self.res_torch = torch.cat(_outs, 0) if len(_outs) > 1 else _outs[0]
                    self._fast_env = _fast_env
                    self._fast_aux = {k: torch.cat([a[k] for a in _auxs], 0)
                                      for k in ("ids", "valid", "keep", "local")}
                self._fast_o = o.detach()
                self._fast_d = d.detach()
            elif o.shape[0] > _FCH:
                _outs = []
                for _st in range(0, o.shape[0], _FCH):
                    _en = min(_st + _FCH, o.shape[0])
                    if _probe:
                        _outs.append(gs.probe_query(o[_st:_en], d[_st:_en]))
                    elif index is not None:
                        _outs.append(query_indexed(gs, o[_st:_en], d[_st:_en],
                                                   index, cfg=cfg))
                    else:
                        _outs.append(query(gs, o[_st:_en], d[_st:_en], cfg=cfg))
                self.res_torch = torch.cat(_outs, 0)
            elif _probe:
                self.res_torch = gs.probe_query(o, d)
            elif index is not None:
                self.res_torch = query_indexed(gs, o, d, index, cfg=cfg)
            else:
                self.res_torch = query(gs, o, d, cfg=cfg)
            _ev_finish(_ev)
            if trace:
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                with open("D:/projPaperNew/results/gs_trace.jsonl", "a") as fh:
                    fh.write(json.dumps({"call": GS_OP_STATS["calls"], "n": int(o.shape[0]),
                                         "kind": "forward", "hash": key, "dt": dt}) + chr(10))
            return torch_to_drjit(self.res_torch.flatten().contiguous())

        def forward(self):
            _se_chk = getattr(self, "_shell_env", None)
            _sh_probe = getattr(gs, "_shell_cuda", None)
            if (getattr(self, "_fast_is_dir", False)
                    or getattr(_se_chk, "_dir", None) is not None
                    or getattr(_sh_probe, "_dir", None) is not None):
                GS_DIR_STATS["jvp_rejected"] += 1
                raise RuntimeError("direction JVP is not implemented; refusing DC/query fallback")
            grad_in = drjit_to_torch(self.grad_in('args'))
            o = self.args_torch[0].t().contiguous()
            d = self.args_torch[1].t().contiguous()
            go = grad_in[0].t().contiguous()
            gd = grad_in[1].t().contiguous()
            from gs_env.query import query

            from gs_env.query import query_indexed
            def f(oo, dd):
                if index is not None:
                    return query_indexed(gs, oo, dd, index, cfg=cfg)
                return query(gs, oo, dd, cfg=cfg)

            _L, dL = torch.autograd.functional.jvp(f, (o, d), (go, gd))
            self.set_grad_out(torch_to_drjit(dL.flatten().contiguous()))

        def backward(self):
            import os, time, json
            grad_out = drjit_to_torch(self.grad_out())
            grad_out = torch_ensure_shape(grad_out, self.res_torch)
            o = self.args_torch[0].t().contiguous().detach()
            d = self.args_torch[1].t().contiguous().detach()
            _CH_ev = int(os.environ.get("GS_OP_BACKWARD_CHUNK", "32768"))
            _ev = _ev_begin("bwd", o.shape[0],
                            {"chunk": _CH_ev,
                             "chunks": (int(o.shape[0]) + _CH_ev - 1) // _CH_ev,
                             "sh_req": bool(gs.sh.requires_grad)})
            # §5.2 sparse backward: when the forward used the fast path, the
            # hit ids are cached on this op instance; recompute only the two
            # selected hits instead of the full candidate query.
            _se_dir = getattr(self, "_shell_env", None)
            _is_dir = (getattr(self, "_fast_is_dir", False)
                       or getattr(_se_dir, "_dir", None) is not None)
            if _is_dir:
                if (getattr(self, "_shell_env", None) is None
                        or getattr(self, "_fast_aux", None) is None
                        or getattr(self, "_fast_dir_token", None) is None):
                    GS_DIR_STATS["dc_fallbacks_rejected"] += 1
                    raise RuntimeError("direction backward cache missing; refusing DC fallback")
                if _se_dir.dir_token() != self._fast_dir_token:
                    GS_DIR_STATS["dc_fallbacks_rejected"] += 1
                    raise RuntimeError("direction/shell state changed after forward")
                if getattr(self, "_fast_aux_sig", None) != _aux_sig(
                        self._fast_aux, ("ids", "valid", "keep", "local")):
                    GS_DIR_STATS["dc_fallbacks_rejected"] += 1
                    raise RuntimeError("direction hit cache was mutated/reordered after forward")
            if (getattr(self, "_fast_env", None) is not None
                    and getattr(self, "_fast_aux", None) is not None):
                _fe = self._fast_env
                _CHf = int(os.environ.get("GS_OP_BACKWARD_CHUNK", "32768"))
                if (getattr(self, "_shell_env", None) is not None
                        and (os.environ.get("GS_FAST_BACKWARD", "v4") == "cuda"
                             or _is_dir)):
                    _se = self._shell_env
                    go = torch.zeros_like(o)
                    gd = torch.zeros_like(d)
                    for _st in range(0, o.shape[0], _CHf):
                        _en = min(_st + _CHf, o.shape[0])
                        if _is_dir:
                            _aux = {k: self._fast_aux[k][_st:_en]
                                    for k in ("ids", "valid", "keep")}
                            _go, _gd = _se.backward(
                                o[_st:_en], d[_st:_en], grad_out[_st:_en],
                                _aux, cfg, expected_token=self._fast_dir_token)
                            GS_DIR_STATS["bwd_calls"] += 1
                            GS_DIR_STATS["bwd_rays"] += int(_en - _st)
                        else:
                            _aux = {k: self._fast_aux_raw[k][_st:_en]
                                    for k in ("enc", "valid_raw", "keep")}
                            _go, _gd = _se.backward(o[_st:_en], d[_st:_en],
                                                    grad_out[_st:_en], _aux, cfg)
                        go[_st:_en] = _go.to(go.dtype)
                        gd[_st:_en] = _gd.to(gd.dtype)
                    self.set_grad_in('args', (torch_to_drjit(go.t().contiguous()),
                                              torch_to_drjit(gd.t().contiguous())))
                    self._fast_aux = None
                    self._fast_aux_raw = None
                    self._shell_env = None
                    self._fast_dir_token = None
                    self._fast_aux_sig = None
                    self._fast_is_dir = False
                    _ev_finish(_ev)
                    return
                if _is_dir:
                    GS_DIR_STATS["dc_fallbacks_rejected"] += 1
                    raise RuntimeError("direction active without CUDA shell cache; refusing FastEnv DC")
                go = torch.zeros_like(o)
                gd = torch.zeros_like(d)
                for _st in range(0, o.shape[0], _CHf):
                    _en = min(_st + _CHf, o.shape[0])
                    _aux = {k: self._fast_aux[k][_st:_en]
                            for k in ("ids", "valid", "keep", "local")}
                    with torch.enable_grad():
                        _go, _gd = _fe.backward_hits(o[_st:_en], d[_st:_en],
                                                     grad_out[_st:_en], _aux, cfg)
                    if _go is not None:
                        go[_st:_en] = _go
                    if _gd is not None:
                        gd[_st:_en] = _gd
                self.set_grad_in('args', (torch_to_drjit(go.t().contiguous()),
                                          torch_to_drjit(gd.t().contiguous())))
                self._fast_aux = None
                self._fast_aux_raw = None
                self._shell_env = None
                self._fast_env = None
                self._fast_dir_token = None
                self._fast_aux_sig = None
                self._fast_is_dir = False
                _ev_finish(_ev)
                return
            _sh_probe = getattr(gs, "_shell_cuda", None)
            if (getattr(_sh_probe, "_dir", None) is not None):
                GS_DIR_STATS["dc_fallbacks_rejected"] += 1
                raise RuntimeError("direction table active without sparse cache; refusing full-query DC")
            from gs_env.query import query, query_indexed
            _trace_b = os.environ.get("GS_TRACE") == "1"
            if _trace_b:
                _tb = time.perf_counter()
            # Chunked backward: the 512^2 renders issue ~590k-ray calls; a
            # single autograd graph over that many rays x candidate_k x depth
            # exhausts 16 GB, so each chunk builds and frees its own graph.
            _CH = int(os.environ.get("GS_OP_BACKWARD_CHUNK", "32768"))
            _probe = hasattr(gs, "probe_query")
            go = torch.zeros_like(o)
            gd = torch.zeros_like(d)
            for _st in range(0, o.shape[0], _CH):
                _en = min(_st + _CH, o.shape[0])
                # The op backward is invoked from Dr.Jit, often inside a
                # torch.no_grad() context (eval/validation renders); force grad
                # mode so the light's sh gradient can be built here.
                with torch.enable_grad():
                    _oo = o[_st:_en].detach().requires_grad_(True)
                    _dd = d[_st:_en].detach().requires_grad_(True)
                    if _probe:
                        _L = gs.probe_query(_oo, _dd)
                    elif index is not None:
                        _L = query_indexed(gs, _oo, _dd, index, cfg=cfg)
                    else:
                        _L = query(gs, _oo, _dd, cfg=cfg)
                    if gs.sh.requires_grad:
                        if not _L.requires_grad:
                            # all rays in this chunk are dead: zero gradient
                            del _L, _oo, _dd
                            continue
                        _go, _gd, _gsh = torch.autograd.grad(
                            _L, (_oo, _dd, gs.sh), grad_out[_st:_en], allow_unused=True)
                        if _gsh is not None:
                            if LIGHT_GRAD["buf"] is None:
                                LIGHT_GRAD["buf"] = torch.zeros_like(gs.sh)
                            LIGHT_GRAD["buf"].add_(_gsh)
                    else:
                        _go, _gd = torch.autograd.grad(
                            _L, (_oo, _dd), grad_out[_st:_en], allow_unused=True)
                if _go is not None:
                    go[_st:_en] = _go
                if _gd is not None:
                    gd[_st:_en] = _gd
                del _L, _oo, _dd, _go, _gd
            _ev_finish(_ev)
            if _trace_b:
                torch.cuda.synchronize()
                with open("D:/projPaperNew/results/gs_trace.jsonl", "a") as fh:
                    fh.write(json.dumps({"call": GS_OP_STATS["calls"], "n": int(o.shape[0]),
                                         "kind": "backward",
                                         "dt": time.perf_counter() - _tb}) + chr(10))
            if go is None:
                go = torch.zeros_like(o)
            if gd is None:
                gd = torch.zeros_like(d)
            self.set_grad_in('args', (torch_to_drjit(go.t().contiguous()),
                                      torch_to_drjit(gd.t().contiguous())))

    return dr.custom(GSOp, (o_tensor, d_tensor))
