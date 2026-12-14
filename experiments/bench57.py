import os
import sys
import time

import numpy as np
import torch


def torch_sync():
    torch.cuda.synchronize()

os.environ["PYTHONUTF8"] = "1"
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG_GS = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
CFG_NERF = REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml"
LIGHT = r"D:/projPaperNew/results/head_capacity_55/lights/A.pt"
sys.path[:0] = [REPO + "/differentiable-sdf-rendering/python", r"D:/projPaperNew",
                r"D:/projPaperNew/tools", r"D:/projPaperNew/experiments", r"D:/projPaperNew/Head_5_7"]
import mitsuba as mi
mi.set_variant("cuda_ad_rgb")
import drjit as dr
import yaml
import functools
from pathlib import Path
from nerfstudio.utils.eval_utils import eval_setup
import head_gs_bounded_shell_eval  # noqa
from gs_env import nearfield_50 as nf
from emitters.nerf import NeRFEmitter
from emitters.nerf_emitter_op import nerf_emitter_op

cfg = yaml.load(open(CFG_GS, encoding="utf-8"), Loader=yaml.Loader)
cfg.vis = "none"; cfg.load_dir = Path(CFG_GS).parent / "nerfstudio_models"
cfg.pipeline.gs_env_checkpoint = Path(LIGHT)
_, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
env = pipeline.sdf_scene.environment()
from nerfstudio.data.datasets.base_dataset import InputDataset
InputDataset.exclude_batch_keys_from_device = ["image", "mask"]
cn = yaml.load(open(CFG_NERF, encoding="utf-8"), Loader=yaml.Loader)
cn.vis = "none"; cn.load_dir = Path(CFG_NERF).parent / "nerfstudio_models"
_, np_, _, nstep = eval_setup(None, _config=cn, test_mode="test")
env.set_op(functools.partial(nerf_emitter_op, pipeline=np_,
                             torch_mi2gl_left=np_.torch_mi2gl_left, scene_scale=np_.scene_scale,
                             path_guiding=np_.path_guiding, rotater=np_.rotater))
pipeline.rotater.apply_sdf_scene(pipeline.sdf_scene, 2)
light = nf.load_light(LIGHT)
rng = np.random.default_rng(1)
N = 32768
P = rng.uniform(0.55, 0.95, (N, 3))
d = rng.normal(size=(N, 3)); d /= np.linalg.norm(d, axis=1)[:, None]
for chunk in (512, 2048):
    t = time.time(); nf.composite(P, d, light, K=2, boundary=True, chunk=chunk); torch_sync()
    print("composite chunk", chunk, "%.2fs" % (time.time() - t), flush=True)
inv = env.world_transform().inverse()
pc = inv.transform_affine(mi.Point3f(*[P[:, i].astype(np.float32) for i in range(3)]))
dc = inv.transform_affine(mi.Vector3f(*[d[:, i].astype(np.float32) for i in range(3)]))
pw = mi.Point3f(*[np.asarray(pc)[:, i] * 0 + 0.5 for i in range(3)])
si = mi.SurfaceInteraction3f()
si.p = mi.Point3f(mi.Float(np.full(N, 0.7, np.float32)), mi.Float(np.full(N, 0.5, np.float32)),
                  mi.Float(np.full(N, -0.3, np.float32)))
si.wi = mi.Vector3f(mi.Float((-np.asarray(dc.z)).astype(np.float32)),
                    mi.Float((-np.asarray(dc.x)).astype(np.float32)),
                    mi.Float((-np.asarray(dc.y)).astype(np.float32)))
env.set_guiding_weight(mi.Float(np.ones(N, np.float32)))
for rep in range(3):
    t = time.time(); r = NeRFEmitter.eval(env, si, True); torch_sync()
    print("nerf", rep, "%.2fs" % (time.time() - t), flush=True)
