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
zs = [0.4,0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.9,1.0,1.1,1.3]
n = len(zs)
env.set_guiding_weight(mi.Float(np.ones(n, np.float32)))
d = np.zeros((n,3), np.float32); d[:,2] = 1.0
with torch.no_grad():
    L = np.asarray(env.eval_nerf_ray(mi.Point3f(0.5,0.5,0.5), mi.Vector3f(d[:,0],d[:,1],d[:,2]), mi.Float(0.0))).reshape(-1,3)
# eval_nerf_ray takes a single origin; loop per z instead
print("z  L(+z)  L(-z)")
for z in zs:
    with torch.no_grad():
        a = np.asarray(env.eval_nerf_ray(mi.Point3f(0.5,0.5,z), mi.Vector3f(0,0,1), mi.Float(0.0))).reshape(-1,3)
        b = np.asarray(env.eval_nerf_ray(mi.Point3f(0.5,0.5,z), mi.Vector3f(0,0,-1), mi.Float(0.0))).reshape(-1,3)
    print(z, np.round(a[0],4), np.round(b[0],4), flush=True)
