"""Decompose the real-ray cost: direct torch vs Dr.Jit CustomOp vs cheap op.

Uses results/real_rays.pt (saved from the diagnostic training) and the 192x96
GS.  The cheap op keeps nonzero o/d derivatives so the backward runs through
the same bridge, isolating the cross-framework overhead from the GS compute.
"""
import sys, time
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python")
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main")
sys.path.insert(0, r"D:/projPaperNew")
import mitsuba as mi
mi.set_variant("cuda_ad_rgb")
import drjit as dr
import numpy as np
import torch
from gs_env import GaussianEnv, QueryConfig, query, query_indexed
from gs_env.angular import AngularIndex
from emitters.gs_env_op import gs_env_op
from emitters.nerf_op import drjit_to_torch, torch_to_drjit, torch_ensure_shape

ck = torch.load("D:/projPaperNew/results/head_env_192.pt", weights_only=False)
gs = GaussianEnv(*(ck[k].cuda() for k in ("centers","scales","quats","opacities","sh")))
index = AngularIndex(gs, (0.0,0.0,0.0), 10.0, 0.6, support="sigma3")
cfg = QueryConfig(max_depth=8, support="sigma3", chunk_size=128, fast_topk=True, candidate_k=256)
rays = torch.load("D:/projPaperNew/results/real_rays_diag.pt")
o = rays["o"].cuda(); d = rays["d"].cuda()
d /= d.norm(dim=1, keepdim=True).clamp_min(1e-9)
print("real rays", o.shape, flush=True)

def t_direct(fn=query):
    oo = o.clone().requires_grad_(True); dd = d.clone().requires_grad_(True)
    torch.cuda.synchronize(); t0=time.time()
    L = fn(gs, oo, dd, cfg=cfg) if fn is query else fn(gs, oo, dd, index, cfg=cfg)
    torch.autograd.grad(L.sum(), (oo, dd))
    torch.cuda.synchronize(); return time.time()-t0

def to_mi(x):
    return mi.TensorXf(np.ascontiguousarray(x.detach().cpu().numpy().T))

o_t, d_t = to_mi(o), to_mi(d)
def t_op(opfn):
    oo = mi.TensorXf(o_t); dd = mi.TensorXf(d_t)
    dr.enable_grad(oo, dd)
    torch.cuda.synchronize(); t0=time.time()
    L = opfn(oo, dd)
    dr.backward(dr.sum(L))
    dr.eval(dr.grad(oo), dr.grad(dd))
    torch.cuda.synchronize(); return time.time()-t0

class CheapOp(dr.CustomOp):
    def eval(self, *args):
        self.args = args
        self.args_torch = drjit_to_torch(self.args)
        o = self.args_torch[0]; d = self.args_torch[1]
        self.res_torch = (o + 2.0 * d)
        return torch_to_drjit(self.res_torch.flatten().contiguous())
    def backward(self):
        g = drjit_to_torch(self.grad_out())
        g = torch_ensure_shape(g, self.res_torch)
        go = g.t().contiguous(); gd = (2.0 * g).t().contiguous()
        self.set_grad_in('args', (torch_to_drjit(go), torch_to_drjit(gd)))

def cheap(oo, dd):
    return dr.custom(CheapOp, (oo, dd))

def gsop(oo, dd):
    return gs_env_op(oo, dd, gs, cfg, index)

for name, fn in (("direct brute", None), ("direct indexed", "ix"),
                 ("CustomOp GS", lambda oo,dd: t_op(gsop)),
                 ("CustomOp cheap", lambda oo,dd: t_op(cheap))):
    if fn is None:
        ts = [t_direct() for _ in range(3)]
    elif fn == "ix":
        ts = [t_direct(query_indexed) for _ in range(3)]
    else:
        ts = [fn(o_t, d_t) for _ in range(3)]
    print(f"{name}: {np.mean(ts):.4f} s (min {np.min(ts):.4f})", flush=True)
