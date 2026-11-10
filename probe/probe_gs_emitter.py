import sys
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python")
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main")
sys.path.insert(0, r"D:/projPaperNew")
import mitsuba as mi
mi.set_variant("cuda_ad_rgb")
import torch, numpy as np
from pathlib import Path
from nerfstudio.utils.eval_utils import eval_setup
from gs_env import GaussianEnv, QueryConfig, query

cfg = Path("D:/projPaperNew/third_party/nerf-emitter-main/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/config_gs192.yml")
config, pipeline, ckpt, step = eval_setup(cfg, test_mode="test")
env = pipeline.sdf_scene.environment()
print("env", type(env).__name__, "gs set:", getattr(env, "gs_env", None) is not None, flush=True)
# query the emitter and compare with the direct GS192 query at the same GL points
rng = np.random.default_rng(0)
d = rng.normal(size=(8,3)); d /= np.linalg.norm(d,axis=1,keepdims=True); d = d.astype(np.float32)
p_gl = np.array([[0.0,0.0,0.0]], np.float32) + 0.0
# MI centre
si = mi.SurfaceInteraction3f()
pc = np.full((len(d),3), 0.5, np.float32)
si.p = mi.Point3f(pc[:,0], pc[:,1], pc[:,2])
si.wi = mi.Vector3f(-d[:,0], -d[:,1], -d[:,2])
env.set_guiding_weight(mi.Float(np.ones(len(d), np.float32)))
with torch.no_grad():
    L = np.asarray(env.eval(si)).reshape(-1,3)
ck = torch.load("D:/projPaperNew/results/head_env_192.pt", weights_only=False)
gs = GaussianEnv(*(ck[k] for k in ("centers","scales","quats","opacities","sh")))
M = np.array([[0,0,1],[1,0,0],[0,1,0]], np.float32)
d_gl = d @ M.T
with torch.no_grad():
    Lq = query(gs, torch.zeros((len(d),3), dtype=torch.float64), torch.tensor(d_gl, dtype=torch.float64),
               cfg=QueryConfig(max_depth=16, support="sigma3")).numpy()
print("emitter", np.round(L,4))
print("direct ", np.round(Lq,4))
print("max abs diff", float(np.abs(L-Lq).max()))
# position-gradient check through the custom op
import drjit as dr
dr.enable_grad(si.p.x, si.p.y, si.p.z)
Lg = env.eval(si)
dr.backward(dr.sum(Lg))
gx = np.asarray(dr.grad(si.p.x)).reshape(-1)
gy = np.asarray(dr.grad(si.p.y)).reshape(-1)
gz = np.asarray(dr.grad(si.p.z)).reshape(-1)
print("grad p (first 3)", np.round(np.stack([gx,gy,gz],-1)[:3],5))
print("grad norm", float(np.linalg.norm(np.stack([gx,gy,gz],-1))))
