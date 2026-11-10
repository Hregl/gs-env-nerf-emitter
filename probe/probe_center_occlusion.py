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
pipeline.rotater.apply_sdf_scene(pipeline.sdf_scene, 0); env.set_camera_idx(0)
rng = np.random.default_rng(0); d = rng.normal(size=(8,3)); d /= np.linalg.norm(d,axis=1,keepdims=True); d = d.astype(np.float32)
print("t  mean L  per-dir L (R)")
for t in (0.0, 0.1, 0.2, 0.3, 0.4, 0.6):
    p = np.float32(0.5) + t*d
    env.set_guiding_weight(mi.Float(np.ones(len(d), np.float32)))
    with torch.no_grad():
        L = np.asarray(env.eval_nerf_ray(mi.Point3f(p[:,0],p[:,1],p[:,2]),
                                         mi.Vector3f(d[:,0],d[:,1],d[:,2]), mi.Float(0.0))).reshape(-1,3)
    print(t, round(float(L.mean()),4), np.round(L[:,0],3), flush=True)
