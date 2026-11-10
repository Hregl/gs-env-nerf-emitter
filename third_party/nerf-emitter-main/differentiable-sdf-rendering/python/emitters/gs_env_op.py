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


def gs_env_op(o_tensor, d_tensor, gs, cfg, index=None):
    class GSOp(dr.CustomOp):
        def eval(self, *args):
            self.args = args
            self.args_torch = drjit_to_torch(self.args)
            o = self.args_torch[0].t().contiguous()
            d = self.args_torch[1].t().contiguous()
            _log_call(o, d)
            import os, time, json, hashlib
            trace = os.environ.get("GS_TRACE") == "1"
            if trace:
                key = hashlib.md5(o.detach().cpu().numpy().tobytes()
                                  + d.detach().cpu().numpy().tobytes()).hexdigest()
                t0 = time.perf_counter()
            from gs_env.query import query, query_indexed
            if index is not None:
                self.res_torch = query_indexed(gs, o, d, index, cfg=cfg)
            else:
                self.res_torch = query(gs, o, d, cfg=cfg)
            if trace:
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                with open("D:/projPaperNew/results/gs_trace.jsonl", "a") as fh:
                    fh.write(json.dumps({"call": GS_OP_STATS["calls"], "n": int(o.shape[0]),
                                         "hash": key, "dt": dt}) + chr(10))
            return torch_to_drjit(self.res_torch.flatten().contiguous())

        def forward(self):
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
            grad_out = drjit_to_torch(self.grad_out())
            grad_out = torch_ensure_shape(grad_out, self.res_torch)
            o = self.args_torch[0].t().contiguous().detach().requires_grad_(True)
            d = self.args_torch[1].t().contiguous().detach().requires_grad_(True)
            from gs_env.query import query, query_indexed
            if index is not None:
                L = query_indexed(gs, o, d, index, cfg=cfg)
            else:
                L = query(gs, o, d, cfg=cfg)
            go, gd = torch.autograd.grad(L, (o, d), grad_out, allow_unused=True)
            if go is None:
                go = torch.zeros_like(o)
            if gd is None:
                gd = torch.zeros_like(d)
            self.set_grad_in('args', (torch_to_drjit(go.t().contiguous()),
                                      torch_to_drjit(gd.t().contiguous())))

    return dr.custom(GSOp, (o_tensor, d_tensor))
