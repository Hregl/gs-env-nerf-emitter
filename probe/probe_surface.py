import sys
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python")
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main")
import mitsuba as mi
mi.set_variant("cuda_ad_rgb")
import torch, numpy as np
from pathlib import Path
from nerfstudio.utils.eval_utils import eval_setup
cfg = Path("D:/projPaperNew/third_party/nerf-emitter-main/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/config.yml")
config, pipeline, ckpt, step = eval_setup(cfg, test_mode="test")
env = pipeline.sdf_scene.environment()
pipeline.rotater.apply_sdf_scene(pipeline.sdf_scene, 0)
env.set_camera_idx(0)
ck = torch.load("D:/projPaperNew/third_party/nerf-emitter-main/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/nerfstudio_models/step-000002319.ckpt", map_location="cpu")
sdf = ck["pipeline"]["SamplingIntegrator.sdf.data"].numpy()[..., 0]
print("sdf shape", sdf.shape, "min", float(sdf.min()), "max", float(sdf.max()), flush=True)
idx = np.argwhere(np.abs(sdf) < 0.004)
print("surface voxels", len(idx), flush=True)
sel = idx[::max(1, len(idx)//6)][:6]
for i in sel:
    p = (i.astype(np.float32) + 0.5) / 256.0
    print("voxel", i, "p_mi", np.round(p, 3), flush=True)
p = (sel[0].astype(np.float32) + 0.5) / 256.0
rng = np.random.default_rng(0); d = rng.normal(size=(12,3)); d /= np.linalg.norm(d,axis=1,keepdims=True); d = d.astype(np.float32)
n = len(d); env.set_guiding_weight(mi.Float(np.ones(n, np.float32)))
with torch.no_grad():
    L = np.asarray(env.eval_nerf_ray(mi.Point3f(*[float(x) for x in p]), mi.Vector3f(d[:,0],d[:,1],d[:,2]), mi.Float(0.0))).reshape(-1,3)
print("L at surface point", np.round(L,4), flush=True)
print("mean", L.mean(0).round(4), "std", L.std(0).round(4), flush=True)
