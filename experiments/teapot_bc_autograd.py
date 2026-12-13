"""§4.9 autograd cross-check: dL/da at a=0 on one 90 and one 180 frame.

Renders with the scene parameters bound (`params=pipeline.params`), enables
grad on the base-colour tensor, uses the frozen a=0 denominator s0, and
reports sum(dL/dbc * bc), the directional derivative along the global
log-scale.  Compare with the shared-denominator central difference.

Usage: python experiments/teapot_bc_autograd.py
Outputs: results/teapot_bc_grad/autograd.json
"""
import json
import os

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = (REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320"
       "/sdf-nerfacto/v1/eval_config.yml")
OUT = r"D:/projPaperNew/results/teapot_bc_grad"
KEY = "principled-bsdf.base_color.volume.data"
FRAMES = {90: 65}
SPP = 64


def main():
    import drjit as dr
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from pathlib import Path
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.datamanager.dataparser.load_mask = False
    cfg.pipeline.model.eval_use_mask = False
    cfg.pipeline.spp = 128
    cfg.pipeline.primal_spp_mult = 4
    cfg.pipeline.spp_per_batch = 256
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    dm = pipeline.datamanager
    rot = pipeline.rotater
    train_files = [os.path.basename(str(x))
                   for x in dm.mi_train_dataset._dataparser_outputs.image_filenames]
    base = np.asarray(mi.TensorXf(pipeline.params[KEY])).astype(np.float32)

    def prep(j):
        img = cv2.imread(os.path.join(DATA, "images", train_files[j]),
                         cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
        ref = mi.TensorXf(img)
        sensor = dm.mi_train_sensor_generator(j)
        if rot is not None:
            rot.apply_sdf_scene(scene, j)
            rot.apply_mi_sensor(sensor, j)
        return sensor, ref

    out = {}
    for group, j in FRAMES.items():
        sensor, ref = prep(j)
        pipeline.params[KEY] = mi.TensorXf(base)
        pipeline.params.update()
        p0 = render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=256, seed=0)[..., :3]
        s0 = 1.0 / (1e-3 + dr.maximum(p0, ref))
        p = mi.TensorXf(base)
        dr.enable_grad(p)
        pipeline.params[KEY] = p
        pipeline.params.update()
        pred = render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=256, seed=0,
                                params=pipeline.params)[..., :3]
        loss = dr.mean(dr.abs(pred * s0 - ref * s0))
        dr.backward(loss)
        g = np.asarray(dr.grad(p)).astype(np.float64)
        d = float((g * base).sum())
        out[str(group)] = {"frame": j, "spp": SPP, "dLda_autograd": d,
                           "grad_norm": float(np.linalg.norm(g)),
                           "finite": bool(np.isfinite(d))}
        dr.disable_grad(p)
        pipeline.params[KEY] = mi.TensorXf(base)
        pipeline.params.update()
        print(group, j, out[str(group)], flush=True)
    json.dump(out, open(os.path.join(OUT, "autograd_90_65.json"), "w"), indent=2)
    print("wrote", os.path.join(OUT, "autograd_90_65.json"))


if __name__ == "__main__":
    main()
