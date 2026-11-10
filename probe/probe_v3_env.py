"""Probe the v3 environment emitter: type, rotation state, and eval() path."""
import os, sys, json
sys.path.insert(0, r"D:\projPaperNew\third_party\nerf-emitter-main\differentiable-sdf-rendering\python")
sys.path.insert(0, r"D:\projPaperNew\third_party\nerf-emitter-main")
import mitsuba as mi
mi.set_variant("cuda_ad_rgb")
import torch, numpy as np
from pathlib import Path
from nerfstudio.utils.eval_utils import eval_setup

cfg = Path(r"D:\projPaperNew\third_party\nerf-emitter-main\outputs\synthetic\head_staircase_v2\sdf-nerfacto\v3\config.yml")
config, pipeline, ckpt, step = eval_setup(cfg, test_mode="test")
print("step", step, "ckpt", ckpt)
print("guiding_type", pipeline.config.guiding_type, "emitter_xml_path", pipeline.config.emitter_xml_path)
env = pipeline.sdf_scene.environment()
print("env class", type(env).__name__, "nerf_op set:", getattr(env, 'nerf_emitter_op', None) is not None,
      "m_scale", getattr(env, 'm_scale', None))
print("rotater", pipeline.rotater is not None, "num_rotations", pipeline.rotater.num_rotations() if pipeline.rotater else None)
print("rot ids unique", pipeline.rotater.unique_rotations if pipeline.rotater else None)
print("eval dataset len", len(pipeline.datamanager.eval_dataset))
print("eval rotations", pipeline.datamanager.eval_dataset._dataparser_outputs.metadata.get('rotations'))

# query the emitter from the object centre in a few directions
env.set_camera_idx(0)
pipeline.rotater.apply_sdf_scene(pipeline.sdf_scene, 0) if pipeline.rotater else None
dirs = np.array([[0,0,1],[0,0,-1],[1,0,0],[-1,0,0],[0,1,0],[0,-1,0]], np.float32)
si = mi.SurfaceInteraction3f()
si.p = mi.Point3f(0.5, 0.5, 0.5)          # MI bbox centre
si.wi = mi.Vector3f(dirs[:,0], dirs[:,1], dirs[:,2])
env.set_guiding_weight(mi.Float(np.ones(len(dirs), np.float32)))
with torch.no_grad():
    L = env.eval(si)
print("L centre", np.asarray(L).reshape(-1,3))
