"""Debug: replay the M-render NeRF op inputs (frame 0104) through a manual query."""
import os
import sys
import functools

import numpy as np

os.environ["PYTHONUTF8"] = "1"
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG_GS = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
CFG_NERF = REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml"
LIGHT = r"D:/projPaperNew/results/head_capacity_55/lights/A.pt"
sys.path[:0] = [REPO + "/differentiable-sdf-rendering/python", r"D:/projPaperNew",
                r"D:/projPaperNew/tools", r"D:/projPaperNew/experiments"]
import mitsuba as mi
mi.set_variant("cuda_ad_rgb")
import yaml
import torch
from pathlib import Path
from nerfstudio.utils.eval_utils import eval_setup
import head_gs_bounded_shell_eval  # noqa
from emitters.nerf import NeRFEmitter
from emitters.nerf_emitter_op import nerf_emitter_op

cfg = yaml.load(open(CFG_GS, encoding="utf-8"), Loader=yaml.Loader)
cfg.vis = "none"
cfg.load_dir = Path(CFG_GS).parent / "nerfstudio_models"
cfg.pipeline.gs_env_checkpoint = Path(LIGHT)
_, pipe, _, step = eval_setup(None, _config=cfg, test_mode="test")
scene = pipe.sdf_scene
env = scene.environment()
rot = pipe.rotater
dm = pipe.datamanager
from nerfstudio.data.datasets.base_dataset import InputDataset
InputDataset.exclude_batch_keys_from_device = ["image", "mask"]
cn = yaml.load(open(CFG_NERF, encoding="utf-8"), Loader=yaml.Loader)
cn.vis = "none"
cn.load_dir = Path(CFG_NERF).parent / "nerfstudio_models"
_, np_, _, nstep = eval_setup(None, _config=cn, test_mode="test")
env.set_op(functools.partial(nerf_emitter_op, pipeline=np_,
                             torch_mi2gl_left=np_.torch_mi2gl_left, scene_scale=np_.scene_scale,
                             path_guiding=np_.path_guiding, rotater=np_.rotater))
files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
j = [k for k, f in enumerate(files) if f == "0104.exr"][0]
idx = int(dm.cached_train[j].get("image_idx", j))
rot.apply_sdf_scene(scene, idx)
print("camera_idx now", int(env.camera_idx), "expected", idx, flush=True)
z = np.load(r"D:/projPaperNew/results/head_cross_57/opdump_0000.npz")
Y = np.array([0.2126, 0.7152, 0.0722])
o = z["o"].astype(np.float32)
v = z["v"].astype(np.float32)
print("dump rgb mean", float((z["rgb"] @ Y).mean()), "ci", z["ci"], flush=True)


def q(o, v, step=1 << 16):
    outs = []
    for s in range(0, len(o), step):
        oc, vc = o[s:s + step], v[s:s + step]
        si = mi.SurfaceInteraction3f()
        si.p = mi.Point3f(*[mi.Float(oc[:, i]) for i in range(3)])
        si.wi = mi.Vector3f(*[mi.Float(-vc[:, i]) for i in range(3)])
        env.set_guiding_weight(mi.Float(np.ones(len(oc), np.float32)))
        outs.append(np.asarray(NeRFEmitter.eval(env, si, True), np.float64).reshape(-1, 3))
    return np.concatenate(outs, 0)


T = env.world_transform()
ow = T.transform_affine(mi.Point3f(*[mi.Float(o[:, i]) for i in range(3)]))
vw = T.transform_affine(mi.Vector3f(*[mi.Float(v[:, i]) for i in range(3)]))
ow = np.stack([np.asarray(ow.x), np.asarray(ow.y), np.asarray(ow.z)], 1).astype(np.float32)
vw = np.stack([np.asarray(vw.x), np.asarray(vw.y), np.asarray(vw.z)], 1).astype(np.float32)
r = q(ow, vw)
print("world replay mean", float((r @ Y).mean()), "maxdiff vs dump",
      float(np.abs(r - z["rgb"]).max()), "rel_l1",
      float(np.abs(r - z["rgb"]).sum() / max(np.abs(z["rgb"]).sum(), 1e-30)), flush=True)
