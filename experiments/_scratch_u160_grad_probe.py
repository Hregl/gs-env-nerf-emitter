import os, yaml, numpy as np, torch, cv2
from pathlib import Path
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR","1"); os.environ.setdefault("PYTHONUTF8","1")
os.environ.setdefault("GS_MAX_DEPTH","2"); os.environ.setdefault("GS_QUERY_CHUNK","8192"); os.environ.setdefault("GS_CANDIDATE_K","64")
import mitsuba as mi
mi.set_variant("cuda_ad_rgb")
import drjit as dr
from nerfstudio.utils.eval_utils import eval_setup
from nerfstudio.utils.mi_util import render_aggregate
from emitters import gs_env_op
REPO=r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG=REPO+"/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u160/sdf-nerfacto/v1/eval_config.yml"
cfg=yaml.load(open(CFG,encoding="utf-8"),Loader=yaml.Loader)
cfg.vis="none"; cfg.load_dir=Path(os.path.dirname(CFG))/"nerfstudio_models"; cfg.load_step=2159
cfg.pipeline.datamanager.camera_res_scale_factor=0.5
_,pipeline,_,step=eval_setup(None,_config=cfg,test_mode="test")
print("step",step)
scene=pipeline.sdf_scene; env=scene.environment(); dm=pipeline.datamanager; rot=pipeline.rotater
gs=env.gs_env; gs.sh.requires_grad_(True)
print("gs.sh",gs.sh.shape,gs.sh.requires_grad)
j=dm.cached_train[0].get("image_idx",0)
sensor=dm.mi_train_sensor_generator(0)
if rot is not None:
    rot.apply_sdf_scene(scene,j); rot.apply_mi_sensor(sensor,j)
img=render_aggregate(scene,sensor=sensor,spp=8,spp_per_batch=8,seed=0,params=pipeline.params)
rgb=img[...,:3]
obs=dm.cached_train[0]["image"].float().numpy()
obs_t=mi.TensorXf(obs[...,:3].astype(np.float32))
pth=Path(str(dm.mi_train_dataparser_outputs.image_filenames[0]))
m=cv2.imread(str(pth.parent.parent/"masks"/(pth.stem+".png")),cv2.IMREAD_GRAYSCALE)
if m.shape[:2]!=obs.shape[:2]:
    m=cv2.resize(m,(obs.shape[1],obs.shape[0]),interpolation=cv2.INTER_AREA)
mask_t=mi.TensorXf((m>127)[...,None].astype(np.float32))
diff=rgb-obs_t
loss=dr.sum(diff*diff*mask_t)/dr.sum(mask_t)
print("loss",float(np.array(dr.detach(loss)).ravel()[0]))
dr.backward(loss)
buf=gs_env_op.LIGHT_GRAD["buf"]
print("buffer", None if buf is None else (tuple(buf.shape), float(buf.abs().sum()), float(buf.abs().max())))
near=(gs.centers.norm(dim=1)<1.2)
print("near count",int(near.sum()))
if buf is not None:
    print("near grad abs sum",float(buf[near].abs().sum()),"all",float(buf.abs().sum()))
