"""Surface origin vs object centre: what the query position itself buys.

Same frozen teacher, same per-view pose, camera_idx, world directions and the
renderer's own path weights, on the actual surface paths of views 19/89/179:

  surface - query at the path's own surface point (the renderer's default);
  centre  - query at the object centre (0.5, 0.5, 0.5, the same point in the
            per-view canonical frame), direction and weights unchanged.

Reports, per view: foreground MAE against the observation, error on a fixed
highlight mask (teacher render at spp 64, independent seed), and the weighted
surface-path contribution difference from per-path dumps at spp 1.  Background
paths (p outside the bbox) are left unchanged and reported separately.

Usage: python experiments/teapot_surface_vs_centre.py [spp]
"""
import json
import os
import sys

import cv2
import numpy as np
import torch
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2/sdf-nerfacto/v1/config.yml"
OUT = r"D:/projPaperNew/results/teapot_surface_vs_centre"
VIEWS = (19, 89, 179)
SPP = int(sys.argv[1]) if len(sys.argv) > 1 else 32
SEED = 6789
SEED_MASK = 12345
SPP_MASK = 64


def main():
    import drjit as dr
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    os.makedirs(OUT, exist_ok=True)
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from emitters.vMF import VonMisesFisherEmitter

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.pipeline.gs_env_checkpoint = None
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment()
    env.set_guiding_weight(mi.Float(1.0))
    orig_eval = VonMisesFisherEmitter.eval
    cams = pipeline.datamanager.mi_train_dataset.cameras
    rep = {"spp": SPP, "seed": SEED, "mask": {"seed": SEED_MASK, "spp": SPP_MASK},
           "views": {}}

    def render(sensor, spp, seed):
        return np.asarray(render_aggregate(scene, sensor=sensor, spp=spp,
                                           spp_per_batch=spp, seed=seed))[..., :3].astype(np.float64)

    for view in VIEWS:
        sensor = pipeline.get_mi_sensor(cams, view)
        w2c = env.world_transform().inverse()
        ci = int(env.camera_idx)
        print(f"view {view}: camera_idx {ci} to_world {np.round(np.array(env.world_transform().matrix)[0],2).tolist()}")
        obs = cv2.imread(os.path.join(DATA, "images", f"{view:04d}.exr"),
                         cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float64)
        m = cv2.imread(os.path.join(DATA, "masks", f"{view:04d}.png"),
                       cv2.IMREAD_UNCHANGED)[..., 0] > 128

        # fixed highlight mask from the teacher at an independent seed
        T_mask = render(sensor, SPP_MASK, SEED_MASK)
        lum = T_mask.mean(-1)
        thr = np.percentile(lum[m], 99.0)
        hm = m & (lum >= thr)

        I_t = render(sensor, SPP, SEED)

        def centre_eval(self, si, active=True):
            pc = w2c.transform_affine(si.p)
            inside = ((pc.x >= 0) & (pc.x <= 1) & (pc.y >= 0) & (pc.y <= 1)
                      & (pc.z >= 0) & (pc.z <= 1))
            si2 = mi.SurfaceInteraction3f()
            si2.wi = si.wi
            si2.p = mi.Point3f(dr.select(inside, 0.5, si.p.x),
                               dr.select(inside, 0.5, si.p.y),
                               dr.select(inside, 0.5, si.p.z))
            return orig_eval(self, si2, active)

        VonMisesFisherEmitter.eval = centre_eval
        I_c = render(sensor, SPP, SEED)
        VonMisesFisherEmitter.eval = orig_eval

        # per-path dumps at spp 1 (teacher), then the centre value on the same paths
        pre = os.path.join(OUT, f"v{view}_dump_")
        for f in os.listdir(OUT):
            if f.startswith(f"v{view}_dump_") and f.endswith(".npz"):
                os.remove(os.path.join(OUT, f))
        os.environ["HL_DUMP"] = pre
        render(sensor, 1, 0)
        zs = [np.load(os.path.join(OUT, f)) for f in sorted(os.listdir(OUT))
              if f.startswith(f"v{view}_dump_") and f.endswith(".npz")]
        P = np.concatenate([z["p"] for z in zs], 0).astype(np.float64)
        W = np.concatenate([z["wi"] for z in zs], 0).astype(np.float64)
        WT = np.concatenate([z["w"] for z in zs], 0).astype(np.float64)
        Ls = np.concatenate([z["Le"] for z in zs], 0).astype(np.float64)
        ins = ((P >= 0) & (P <= 1)).all(1)
        Lc = np.zeros_like(Ls)
        for st in range(0, len(P), 50000):
            en = min(st + 50000, len(P))
            pp = P[st:en].copy()
            pp[ins[st:en]] = 0.5
            si = mi.SurfaceInteraction3f()
            si.wi = mi.Vector3f(*[W[st:en, k].astype(np.float32) for k in range(3)])
            si.p = mi.Point3f(*[pp[:, k].astype(np.float32) for k in range(3)])
            with torch.no_grad():
                Lc[st:en] = np.asarray(dr.migrate(dr.detach(env.eval(si)), dr.AllocType.Host)).reshape(-1, 3)
        w_surf = WT[ins].mean(1); Ls_s = Ls[ins].mean(1); Lc_s = Lc[ins].mean(1)
        surf = {"n": int(ins.sum()),
                "sum_wL_surface": float((w_surf * Ls_s).sum()),
                "sum_wL_centre": float((w_surf * Lc_s).sum()),
                "weighted_gain_centre": float((w_surf * (Lc_s - Ls_s)).sum()
                                              / max((w_surf * Ls_s).sum(), 1e-12)),
                "relL1_centre_vs_surface": float(np.abs(Lc_s - Ls_s).mean()
                                                 / max(np.abs(Ls_s).mean(), 1e-12)),
                "corr": float(np.corrcoef(Ls_s, Lc_s)[0, 1]),
                "means": [float(Ls_s.mean()), float(Lc_s.mean())]}
        bg = {"n": int((~ins).sum()),
              "sum_wL": float((WT[~ins].mean(1) * Ls[~ins].mean(1)).sum())}
        rec = {"image": {
                   "fg_mae_teacher": float(np.abs(I_t[m] - obs[m]).mean()),
                   "fg_mae_centre": float(np.abs(I_c[m] - obs[m]).mean()),
                   "fg_mae_between": float(np.abs(I_c[m] - I_t[m]).mean()),
                   "fg_means": [float(I_t[m].mean()), float(I_c[m].mean())],
                   "highlight_px": int(hm.sum()),
                   "highlight_obs_mean": float(obs[hm].mean()),
                   "highlight_teacher_mean": float(I_t[hm].mean()),
                   "highlight_centre_mean": float(I_c[hm].mean()),
                   "highlight_mae_teacher": float(np.abs(I_t[hm] - obs[hm]).mean()),
                   "highlight_mae_centre": float(np.abs(I_c[hm] - obs[hm]).mean())},
               "paths": {"surface": surf, "background": bg},
               "camera_idx": ci}
        rep["views"][str(view)] = rec
        np.save(os.path.join(OUT, f"v{view}_teacher.npy"), I_t)
        np.save(os.path.join(OUT, f"v{view}_centre.npy"), I_c)
        print(json.dumps({k: v for k, v in rec.items()}, indent=1))
    json.dump(rep, open(os.path.join(OUT, "surface_vs_centre.json"), "w"), indent=2)
    print("wrote", os.path.join(OUT, "surface_vs_centre.json"))


if __name__ == "__main__":
    main()
