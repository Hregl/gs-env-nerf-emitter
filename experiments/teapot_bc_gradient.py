"""§4.8 check 2: does the training loss want the base colour brighter or darker?

Under the original capture light (GS environment), for training frames covering
the four rotation groups, render the training image with
base_color(a) = clip(exp(a) * base_color), evaluate the training loss
(relative_max_l1, no mask, same as the MI phase), and estimate dL/da at a=0 by
a same-seed central difference (a=+-0.05).  Negative dL/da means the loss wants
a brighter base colour.

Outputs: results/teapot_bc_grad/summary.json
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
EPS = 0.05
SPP = 512


def main():
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from pathlib import Path
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    import losses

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
    p0 = mi.TensorXf(pipeline.params[KEY])
    base = np.array(p0).astype(np.float32)
    print("base_color", base.shape, float(base.mean()), flush=True)

    def set_scale(a):
        pipeline.params[KEY] = mi.TensorXf(np.clip(base * np.exp(a), 1e-5, 1.0))
        pipeline.params.update()

    def frame_loss(j):
        img = cv2.imread(os.path.join(DATA, "images", train_files[j]),
                         cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
        ref = mi.TensorXf(img)
        sensor = dm.mi_train_sensor_generator(j)
        if rot is not None:
            rot.apply_sdf_scene(scene, j)
            rot.apply_mi_sensor(sensor, j)
        out = render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=256, seed=0)
        v = losses.relative_max_l1(out[..., :3], ref)
        try:
            return float(v)
        except TypeError:
            import drjit as _dr
            return float(np.asarray(_dr.slice(_dr.detach(v), 0)))

    rows = []
    for group, frames in FRAMES.items():
        for j in frames:
            set_scale(+EPS)
            lp = frame_loss(j)
            set_scale(-EPS)
            lm = frame_loss(j)
            d = (lp - lm) / (2 * EPS)
            rows.append({"group": group, "train_index": j, "loss_plus": lp,
                         "loss_minus": lm, "dL_da": d,
                         "rot": float(rot.unique_rotations[int(rot.map_rotation_ids(j))])})
            print(group, j, round(lp, 5), round(lm, 5), "dL/da", round(d, 5), flush=True)
    set_scale(0.0)
    grp = {}
    for g in FRAMES:
        v = [r["dL_da"] for r in rows if r["group"] == g]
        grp[str(g)] = {"mean": float(np.mean(v)), "median": float(np.median(v)),
                       "signs": [1 if x > 0 else -1 for x in v]}
    allv = [r["dL_da"] for r in rows]
    rep = {"frames": rows, "groups": grp,
           "all_mean": float(np.mean(allv)), "all_median": float(np.median(allv)),
           "frac_negative": float(np.mean([x < 0 for x in allv])),
           "note": "dL/da<0 means the training loss wants a brighter base colour; "
                   "a is a global log-scale applied after the endpoint (averaged) state"}
    print(json.dumps(rep["groups"], indent=1), "\nall", rep["all_mean"], rep["frac_negative"])
    json.dump(rep, open(os.path.join(OUT, "summary.json"), "w"), indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
