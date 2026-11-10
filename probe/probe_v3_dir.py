import sys, os
sys.path.insert(0, r"D:\projPaperNew\third_party\nerf-emitter-main\differentiable-sdf-rendering\python")
sys.path.insert(0, r"D:\projPaperNew\third_party\nerf-emitter-main")
import mitsuba as mi
mi.set_variant("cuda_ad_rgb")
import torch, numpy as np
from pathlib import Path
from nerfstudio.utils.eval_utils import eval_setup

cfg = Path(r"D:\projPaperNew\third_party\nerf-emitter-main\outputs\synthetic\head_staircase_v2\sdf-nerfacto\v3\config.yml")
config, pipeline, ckpt, step = eval_setup(cfg, test_mode="test")
env = pipeline.sdf_scene.environment()
pipeline.rotater.apply_sdf_scene(pipeline.sdf_scene, 0)
env.set_camera_idx(0)

# 12 directions on a sphere, in MI coords
rng=np.random.default_rng(0)
d=rng.normal(size=(12,3)); d/=np.linalg.norm(d,axis=1,keepdims=True)
d=d.astype(np.float32)
n=len(d)
env.set_guiding_weight(mi.Float(np.ones(n,np.float32)))
si=mi.SurfaceInteraction3f(); si.p=mi.Point3f(0.5,0.5,0.5)
si.wi=mi.Vector3f(d[:,0],d[:,1],d[:,2])
with torch.no_grad():
    Le=np.asarray(env.eval(si)).reshape(-1,3)
    Lr=np.asarray(env.eval_nerf_ray(mi.Point3f(0.5,0.5,0.5), mi.Vector3f(d[:,0],d[:,1],d[:,2]), mi.Float(0.0))).reshape(-1,3)
    Lr2=np.asarray(env.eval_nerf_ray(mi.Point3f(0.5,0.5,0.5), mi.Vector3f(-d[:,0],-d[:,1],-d[:,2]), mi.Float(0.0))).reshape(-1,3)
print("dir  eval  ray(+d)  ray(-d)")
for i in range(n):
    print(np.round(d[i],2), np.round(Le[i],4), np.round(Lr[i],4), np.round(Lr2[i],4))
