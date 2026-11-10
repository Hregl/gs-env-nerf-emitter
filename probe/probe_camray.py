import sys, json, math
sys.path.insert(0, r"D:\projPaperNew\third_party\nerf-emitter-main\differentiable-sdf-rendering\python")
sys.path.insert(0, r"D:\projPaperNew\third_party\nerf-emitter-main")
import mitsuba as mi
mi.set_variant("cuda_ad_rgb")
import torch, numpy as np, cv2
from pathlib import Path
from nerfstudio.utils.eval_utils import eval_setup
cfg=Path(r"D:\projPaperNew\third_party\nerf-emitter-main\outputs\synthetic\head_staircase_v2\sdf-nerfacto\v3\config.yml")
config,pipeline,ckpt,step=eval_setup(cfg,test_mode="test")
env=pipeline.sdf_scene.environment(); pipeline.rotater.apply_sdf_scene(pipeline.sdf_scene,0); env.set_camera_idx(0)
meta=json.load(open('data/instant-ngp/head_in_staircase_v2_rotated/transforms.json'))
f=meta['frames'][9]; w,h=meta['w'],meta['h']; fl=w/(2*math.tan(math.radians(meta['x_fov'])/2))
c2w=np.array(f['transform_matrix']); Rc=c2w[:3,:3]; t=c2w[:3,3]*0.3333
G=np.array([[0,1,0],[0,0,1],[1,0,0]],np.float32)
o_mi=(G@t)*(0.5/0.3333)+0.5
print("o_mi",o_mi)
pts=[(20,20),(256,60),(500,500),(256,256)]
us=np.array([p[0] for p in pts],np.float32); vs=np.array([p[1] for p in pts],np.float32)
dc=np.stack([(us+0.5-w/2)/fl, -(vs+0.5-h/2)/fl, -np.ones_like(us)],-1)
d_gl=dc@Rc.T; d_gl/=np.linalg.norm(d_gl,axis=1,keepdims=True)
d_mi=(G@d_gl.T).T.astype(np.float32)
n=len(pts); env.set_guiding_weight(mi.Float(np.ones(n,np.float32)))
with torch.no_grad():
    L=np.asarray(env.eval_nerf_ray(mi.Point3f(*[float(x) for x in o_mi]), mi.Vector3f(d_mi[:,0],d_mi[:,1],d_mi[:,2]), mi.Float(0.0))).reshape(-1,3)
img=cv2.imread('results/head_v3/novel_view_fixed3/0009.exr',cv2.IMREAD_UNCHANGED)[:,:,::-1]
for i,(u,v) in enumerate(pts):
    print((u,v),"L_nerf",np.round(L[i],4),"render",np.round(img[v,u],4))
