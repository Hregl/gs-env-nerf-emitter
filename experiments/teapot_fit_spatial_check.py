"""Does the fitted near-field light reproduce the teacher's position dependence?

For each view's dumped surface paths, evaluate the fitted GS light at the
actual surface point and at the object centre (same directions, pose and
weights) and compare the weighted gain with the teacher's values from §2.86.

Usage: python experiments/teapot_fit_spatial_check.py
"""
import json
import os

import numpy as np
import torch
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2/sdf-nerfacto/v1/config.yml"
FIT = r"D:/projPaperNew/results/teapot_gs_light_fit.pt"
DUMPS = r"D:/projPaperNew/results/teapot_surface_vs_centre"
OUT = os.path.join(DUMPS, "fit_spatial_check.json")
VIEWS = (19, 89, 179)
SUB = int(os.environ.get("SPATIAL_SUB", "20000"))


def main():
    import drjit as dr
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.pipeline.env_map_path = None
    cfg.pipeline.gs_env_checkpoint = FIT
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment()
    cams = pipeline.datamanager.mi_train_dataset.cameras
    rep = {"light": "fit", "checkpoint": FIT, "views": {}}
    for view in VIEWS:
        sensor = pipeline.get_mi_sensor(cams, view)
        zs = [np.load(os.path.join(DUMPS, f)) for f in sorted(os.listdir(DUMPS))
              if f.startswith(f"v{view}_dump_") and f.endswith(".npz")]
        if not zs:
            print("no dump for view", view); continue
        P = np.concatenate([z["p"] for z in zs], 0).astype(np.float64)
        W = np.concatenate([z["wi"] for z in zs], 0).astype(np.float64)
        WT = np.concatenate([z["w"] for z in zs], 0).astype(np.float64)
        if len(P) > SUB:
            _sel = np.random.default_rng(0).choice(len(P), SUB, replace=False)
            P, W, WT = P[_sel], W[_sel], WT[_sel]
        ins = ((P >= 0) & (P <= 1)).all(1)
        def ev(pp):
            outs = []
            for st in range(0, len(pp), 50000):
                en = min(st + 50000, len(pp))
                si = mi.SurfaceInteraction3f()
                si.wi = mi.Vector3f(*[W[st:en, k].astype(np.float32) for k in range(3)])
                si.p = mi.Point3f(*[pp[st:en, k].astype(np.float32) for k in range(3)])
                with torch.no_grad():
                    outs.append(np.asarray(dr.migrate(dr.detach(env.eval(si)),
                                                      dr.AllocType.Host)).reshape(-1, 3))
            return np.concatenate(outs, 0)
        Ls = ev(P)
        Pc = P.copy(); Pc[ins] = 0.5
        Lc = ev(Pc)
        w = WT[ins].mean(1); a = Ls[ins].mean(1); b = Lc[ins].mean(1)
        rec = {"n": int(ins.sum()),
               "sum_wL_surface": float((w * a).sum()),
               "sum_wL_centre": float((w * b).sum()),
               "weighted_gain_centre": float((w * (b - a)).sum() / max((w * a).sum(), 1e-12)),
               "relL1": float(np.abs(b - a).mean() / max(np.abs(a).mean(), 1e-12)),
               "corr": float(np.corrcoef(a, b)[0, 1]),
               "means": [float(a.mean()), float(b.mean())]}
        rep["views"][str(view)] = rec
        print("view", view, json.dumps({k: round(v, 3) if isinstance(v, float) else v
                                        for k, v in rec.items()}))
    json.dump(rep, open(OUT, "w"), indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
