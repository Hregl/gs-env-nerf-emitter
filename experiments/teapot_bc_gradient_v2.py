"""§4.9 check 1: the true training gradient of the base colour at a=0.

`relative_max_l1` detaches the predicted image in its denominator.  The
optimizer therefore sees, at a=0, a fixed per-pixel scale
s0 = 1/(1e-3 + max(pred0, ref)).  This script recomputes the 16-frame
central difference with that shared s0 on both sides (plus the original
self-denominator value for comparison), and attempts a direct autograd check
(one 90-degree and one 180-degree frame) by differentiating through the
render with the same frozen s0.

Outputs: results/teapot_bc_grad/summary_v2.json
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
FRAMES = {0: [0, 10, 20, 30], 90: [45, 55, 65, 75],
          180: [90, 100, 110, 120], 270: [135, 145, 155, 165]}
AUTOGRAD = {90: 55, 180: 100}
EPS = 0.05
SPP = 64


def main():
    os.makedirs(OUT, exist_ok=True)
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

    def set_scale(a):
        pipeline.params[KEY] = mi.TensorXf(np.clip(base * np.exp(a), 1e-5, 1.0))
        pipeline.params.update()

    def render(j, seed=0):
        img = cv2.imread(os.path.join(DATA, "images", train_files[j]),
                         cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
        ref = mi.TensorXf(img)
        sensor = dm.mi_train_sensor_generator(j)
        if rot is not None:
            rot.apply_sdf_scene(scene, j)
            rot.apply_mi_sensor(sensor, j)
        out = render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=256, seed=seed)
        return out[..., :3], ref

    def f(x):
        try:
            return float(x)
        except TypeError:
            return float(np.asarray(dr.slice(dr.detach(x), 0)))

    rows = []
    for group, frames in FRAMES.items():
        for j in frames:
            set_scale(0.0)
            p0, ref = render(j)
            s0 = 1.0 / (1e-3 + dr.maximum(p0, ref))
            set_scale(+EPS)
            pp, _ = render(j)
            lp_shared = f(dr.mean(dr.abs(pp * s0 - ref * s0)))
            s_p = 1.0 / (1e-3 + dr.maximum(pp, ref))
            lp_self = f(dr.mean(dr.abs(pp * s_p - ref * s_p)))
            set_scale(-EPS)
            pm, _ = render(j)
            lm_shared = f(dr.mean(dr.abs(pm * s0 - ref * s0)))
            s_m = 1.0 / (1e-3 + dr.maximum(pm, ref))
            lm_self = f(dr.mean(dr.abs(pm * s_m - ref * s_m)))
            rows.append({"group": group, "train_index": j,
                         "dLda_shared": (lp_shared - lm_shared) / (2 * EPS),
                         "dLda_self": (lp_self - lm_self) / (2 * EPS),
                         "lp_shared": lp_shared, "lm_shared": lm_shared})
            print(group, j, "shared", round(rows[-1]["dLda_shared"], 5),
                  "self", round(rows[-1]["dLda_self"], 5), flush=True)
    set_scale(0.0)

    # direct autograd cross-check on two frames
    autograd = {}
    for group, j in AUTOGRAD.items():
        try:
            set_scale(0.0)
            p0, ref = render(j)
            s0 = 1.0 / (1e-3 + dr.maximum(p0, ref))
            p = pipeline.params[KEY]
            p = mi.TensorXf(p)
            dr.enable_grad(p)
            pipeline.params[KEY] = p
            pipeline.params.update()
            pred, _ = render(j)
            loss = dr.mean(dr.abs(pred * s0 - ref * s0))
            dr.backward(loss)
            g = np.asarray(dr.grad(p)).astype(np.float64)
            autograd[str(group)] = {"frame": j,
                                    "dLda": float((g * base).sum()),
                                    "grad_norm": float(np.linalg.norm(g))}
            dr.disable_grad(p)
        except Exception as exc:  # noqa
            autograd[str(group)] = {"frame": j, "error": repr(exc)}
        print("autograd", group, autograd[str(group)], flush=True)

    grp = {}
    for g in FRAMES:
        v = [r["dLda_shared"] for r in rows if r["group"] == g]
        grp[str(g)] = {"mean": float(np.mean(v)), "median": float(np.median(v)),
                       "signs": [1 if x > 0 else -1 for x in v]}
    allv = [r["dLda_shared"] for r in rows]
    rep = {"frames": rows, "groups": grp, "autograd": autograd,
           "all_mean": float(np.mean(allv)), "all_median": float(np.median(allv)),
           "frac_negative": float(np.mean([x < 0 for x in allv]))}
    print(json.dumps({"groups": grp, "all_mean": rep["all_mean"],
                      "frac_negative": rep["frac_negative"], "autograd": autograd}, indent=1))
    json.dump(rep, open(os.path.join(OUT, "summary_v2.json"), "w"), indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
