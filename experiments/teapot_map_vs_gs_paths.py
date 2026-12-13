"""Same-path radiance check at render-time directions (view 19, spp 1, seed 0).

Renders the map arm and the same-map GS arm with the integrator dump enabled
(HL_DUMP), with the per-view environment rotation applied, then compares the
per-path light values.  Paths are sampled from the same vMF proposal with the
same seed, so the path sets are identical; any difference is the light.

Usage: python experiments/teapot_map_vs_gs_paths.py [view]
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
EXR = DATA + "/env.exr"
GS_EXR = r"D:/projPaperNew/results/teapot_env_gs.pt"
OUT = r"D:/projPaperNew/results/teapot_map_vs_gs_paths"
VIEW = int(sys.argv[1]) if len(sys.argv) > 1 else 19
SPP = 1
SEED = 0


def main():
    import drjit as dr
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    os.makedirs(OUT, exist_ok=True)

    env_img = cv2.imread(EXR, cv2.IMREAD_UNCHANGED)[:, :, ::-1].astype(np.float64)
    env_img[:, 0] = env_img[:, -1] = 0.5 * (env_img[:, 0] + env_img[:, -1])
    ry, rx = env_img.shape[:2]

    def map_lookup(em, si, active=True):
        v = em.world_transform().inverse().transform_affine(-si.wi)
        u = (np.asarray(dr.atan2(v.x, -v.z)) * (0.5 / np.pi) - 0.5 / (rx - 1)) % 1.0
        vv = np.asarray(dr.safe_acos(v.y)) / np.pi
        uv = np.stack([u, vv], 1) * np.array([rx - 1, ry - 1])
        p = np.minimum(uv.astype(np.int64), np.array([rx - 2, ry - 2]))
        w1 = uv - p
        w0 = 1 - w1
        out = (w0[:, 0:1] * w0[:, 1:2] * env_img[p[:, 1], p[:, 0]]
               + w1[:, 0:1] * w0[:, 1:2] * env_img[p[:, 1], p[:, 0] + 1]
               + w0[:, 0:1] * w1[:, 1:2] * env_img[p[:, 1] + 1, p[:, 0]]
               + w1[:, 0:1] * w1[:, 1:2] * env_img[p[:, 1] + 1, p[:, 0] + 1])
        return mi.Color3f(out[:, 0].astype(np.float32), out[:, 1].astype(np.float32),
                          out[:, 2].astype(np.float32))

    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from emitters.vMF import VonMisesFisherEmitter

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.pipeline.gs_env_checkpoint = None
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment()
    s = float(pipeline.scene_scale)
    env.set_guiding_weight(mi.Float(1.0))
    sensor = pipeline.get_mi_sensor(pipeline.datamanager.mi_train_dataset.cameras, VIEW)

    def dump_render(tag):
        pre = os.path.join(OUT, f"{tag}_")
        os.environ["HL_DUMP"] = pre
        for f in os.listdir(OUT):
            if f.startswith(tag + "_") and f.endswith(".npz"):
                os.remove(os.path.join(OUT, f))
        render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=SPP, seed=SEED)
        P, W, L, WT = [], [], [], []
        for f in sorted(os.listdir(OUT)):
            if f.startswith(tag + "_") and f.endswith(".npz"):
                z = np.load(os.path.join(OUT, f))
                P.append(z["p"]); W.append(z["wi"]); L.append(z["Le"]); WT.append(z["w"])
        return (np.concatenate(P).astype(np.float64), np.concatenate(W).astype(np.float64),
                np.concatenate(L).astype(np.float64), np.concatenate(WT).astype(np.float64))

    orig = VonMisesFisherEmitter.eval
    VonMisesFisherEmitter.eval = lambda self, si, active=True: map_lookup(self, si, active)
    Pm, Wm, Lm, WTm = dump_render("map")
    VonMisesFisherEmitter.eval = orig
    print("map arm paths:", len(Pm), "mean", Lm.mean())

    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    ck = torch.load(GS_EXR, map_location="cpu", weights_only=False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    shell = GaussianEnv(*(ck[k].double().to(dev) for k in
                          ("centers", "scales", "quats", "opacities", "sh")))
    qcfg = QueryConfig(max_depth=3, support="sigma3", chunk_size=8192,
                       fast_topk=True, candidate_k=128)
    idx = AngularIndex(shell, (0.0, 0.0, 0.0), 10.0, 0.6, support="sigma3")
    env.set_gs(shell, qcfg, s, idx)
    Pg, Wg, Lg, WTg = dump_render("gs")
    env.gs_env = None
    print("gs arm paths:", len(Pg), "mean", Lg.mean())

    rep = {"view": VIEW, "spp": SPP, "seed": SEED,
           "n_map": int(len(Pm)), "n_gs": int(len(Pg)),
           "map_mean": float(Lm.mean()), "gs_mean": float(Lg.mean())}
    if len(Pm) == len(Pg):
        dP = np.abs(Pm - Pg).max(1); dW = np.abs(Wm - Wg).max(1)
        rep["paths_identical"] = bool(dP.max() < 1e-5 and dW.max() < 1e-5)
        dm = Lm.mean(1); dg = Lg.mean(1)
        rep["ratio_mean"] = float(dg.mean() / max(dm.mean(), 1e-12))
        rep["relL1"] = float(np.abs(Lg - Lm).mean() / max(np.abs(Lm).mean(), 1e-12))
        rep["corr"] = float(np.corrcoef(dm, dg)[0, 1])
        thr = np.percentile(dm, 99.0)
        b = dm >= thr
        rep["bright_relL1"] = float(np.abs(Lg[b] - Lm[b]).mean() / max(np.abs(Lm[b]).mean(), 1e-12))
        rep["dark_relL1"] = float(np.abs(Lg[~b] - Lm[~b]).mean() / max(np.abs(Lm[~b]).mean(), 1e-12))
        ins = ((Pm >= 0) & (Pm <= 1)).all(1)
        for tag, mask in (("surface", ins), ("background", ~ins)):
            rep[tag] = {"n": int(mask.sum()),
                        "relL1": float(np.abs(Lg[mask] - Lm[mask]).mean()
                                       / max(np.abs(Lm[mask]).mean(), 1e-12)),
                        "corr": float(np.corrcoef(dm[mask], dg[mask])[0, 1]),
                        "means": [float(dm[mask].mean()), float(dg[mask].mean())]}
        np.savez_compressed(os.path.join(OUT, "paths.npz"), p=Pm, wi=Wm, L_map=Lm, L_gs=Lg)
    print(json.dumps(rep, indent=1))
    json.dump(rep, open(os.path.join(OUT, f"paths_v{VIEW}.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
