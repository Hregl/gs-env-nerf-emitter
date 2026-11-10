import sys, os, json
sys.path.insert(0, r"D:\projPaperNew\third_party\nerf-emitter-main\differentiable-sdf-rendering\python")
sys.path.insert(0, r"D:\projPaperNew\third_party\nerf-emitter-main")
sys.path.insert(0, r"D:\projPaperNew")
import mitsuba as mi
mi.set_variant("cuda_ad_rgb")
import torch, numpy as np, cv2
from pathlib import Path
from nerfstudio.utils.eval_utils import eval_setup
import experiments.head_shading as HS
from gs_env import GaussianEnv, QueryConfig, query
cfg=Path(r"D:\projPaperNew\third_party\nerf-emitter-main\outputs\synthetic\head_staircase_v2\sdf-nerfacto\v3\config.yml")
config,pipeline,ckpt,step=eval_setup(cfg,test_mode="test")
env=pipeline.sdf_scene.environment(); pipeline.rotater.apply_sdf_scene(pipeline.sdf_scene,0); env.set_camera_idx(0)
rng=np.random.default_rng(0); d=rng.normal(size=(24,3)); d/=np.linalg.norm(d,axis=1,keepdims=True); d=d.astype(np.float32)
M_mi2gl=np.array([[0,0,1],[1,0,0],[0,1,0]],np.float32)
d_gl=(M_mi2gl@d.T).T
n=len(d); env.set_guiding_weight(mi.Float(np.ones(n,np.float32)))
with torch.no_grad():
    L=np.asarray(env.eval_nerf_ray(mi.Point3f(0.5,0.5,0.5), mi.Vector3f(d[:,0],d[:,1],d[:,2]), mi.Float(0.0))).reshape(-1,3)
envmap=cv2.imread(r'D:\projPaperNew\data\head\data\instant-ngp\head_in_staircase_v2_rotated\env.exr',cv2.IMREAD_UNCHANGED)[:,:,::-1]
Lg=HS.sample_envmap(envmap, d_gl.astype(np.float64))
ck=torch.load(r"D:\projPaperNew\results\head_env_assigned.pt",weights_only=False)
gs=GaussianEnv(ck["centers"],ck["scales"],ck["quats"],ck["opacities"],ck["sh"])
with torch.no_grad():
    Ls=query(gs,torch.zeros((n,3),dtype=torch.float64),torch.tensor(d_gl,dtype=torch.float64),cfg=QueryConfig(max_depth=16,support="sigma3")).numpy()
def corr(a,b):
    a=a-a.mean(0); b=b-b.mean(0); return float((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()))
print("corr nerf-gt",round(corr(L,Lg),3),"nerf-gs",round(corr(L,Ls),3),"gt-gs",round(corr(Lg,Ls),3))
print("means nerf",L.mean(0).round(4),"gt",Lg.mean(0).round(4),"gs",Ls.mean(0).round(4))
for i in range(6): print(np.round(d_gl[i],2),np.round(L[i],3),np.round(Lg[i],3),np.round(Ls[i],3))
