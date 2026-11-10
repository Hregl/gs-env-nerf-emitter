import sys
sys.path.insert(0, r"D:\projPaperNew\third_party\nerf-emitter-main\differentiable-sdf-rendering\python")
sys.path.insert(0, r"D:\projPaperNew\third_party\nerf-emitter-main")
import mitsuba as mi
mi.set_variant("cuda_ad_rgb")
import torch, numpy as np
from pathlib import Path
from nerfstudio.utils.eval_utils import eval_setup
cfg=Path(r"D:\projPaperNew\third_party\nerf-emitter-main\outputs\synthetic\head_staircase_v2\sdf-nerfacto\v3\config.yml")
config,pipeline,ckpt,step=eval_setup(cfg,test_mode="test")
print("scene_scale",pipeline.scene_scale)
print("gl2mi",np.asarray(pipeline.torch_gl2mi_left.cpu()).round(3).tolist())
cams=pipeline.datamanager.eval_dataset.cameras
print("n cams",len(cams))
c2w=cams.camera_to_worlds[0].cpu().numpy()
print("c2w0\n",np.round(c2w,3))
o=c2w[:3,3]
print("cam origin gl",o)
print("cam origin mi", (np.array([[0,1,0],[0,0,1],[1,0,0]])@o)*(0.5/pipeline.scene_scale)+0.5)
