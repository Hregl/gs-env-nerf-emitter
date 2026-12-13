"""Per-channel brightness calibration of the fitted near-field shell to the
g=1.555 control, measured on the five TRAINING views (frozen step-1999).

For each training view the renderer's own surface paths (p, wi, w) are dumped
at spp 1, seed 0.  Both lights are evaluated on those same paths and their
mean incident RGB is formed with the path weights (which carry visibility and
the material/BSDF contribution):

    M_L[c] = sum_p w_p * L_p[c] / sum_p w_p

The fitted shell is then scaled per channel by M_g1555[c] / M_fit[c] so that
its average brightness and colour match the g=1.555 control on the training
surfaces.  Writes results/teapot_gs_light_fit_fast_scaled.pt.
"""
import json
import os
import sys

import numpy as np
import torch
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/sdf-nerfacto/v1/config.yml"
CKPTS = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/sdf-nerfacto/v1/nerfstudio_models"
FIT = r"D:/projPaperNew/results/teapot_gs_light_fit_fast.pt"
G1555 = r"D:/projPaperNew/results/teapot_env_gs_near4k_g1555.pt"
OUT = r"D:/projPaperNew/results/teapot_fit_scale"
SCALED = r"D:/projPaperNew/results/teapot_gs_light_fit_fast_scaled.pt"
VIEWS = (0, 1, 2, 3, 4)
C0 = 0.28209479177387814


def main():
    import drjit as dr
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from pathlib import Path
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    os.makedirs(OUT, exist_ok=True)

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(CKPTS); cfg.load_step = 1999
    cfg.pipeline.env_map_path = None; cfg.pipeline.gs_env_checkpoint = None
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment(); env.set_guiding_weight(mi.Float(1.0))
    cams = pipeline.datamanager.mi_train_dataset.cameras
    s = float(pipeline.scene_scale)

    def load_shell(path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        return GaussianEnv(*(ck[k].double().to("cuda") for k in
                             ("centers", "scales", "quats", "opacities", "sh"))), ck

    fit_gs, fit_ck = load_shell(FIT)
    g_gs, g_ck = load_shell(G1555)
    index = AngularIndex(fit_gs, (0.0, 0.0, 0.0), 1.5, 0.6, support="sigma3")
    qcfg = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192,
                       fast_topk=True, candidate_k=min(index.k_bin, max(64, index.k_req)))
    env.set_gs(g_gs, qcfg, s, index)

    paths = []
    for v in VIEWS:
        sensor = pipeline.get_mi_sensor(cams, v)
        pre = os.path.join(OUT, f"v{v:02d}_dump_")
        for f in os.listdir(OUT):
            if f.startswith(f"v{v:02d}_dump_") and f.endswith(".npz"):
                os.remove(os.path.join(OUT, f))
        os.environ["HL_DUMP"] = pre
        render_aggregate(scene, sensor=sensor, spp=1, spp_per_batch=1, seed=0)
        zs = [np.load(os.path.join(OUT, f)) for f in sorted(os.listdir(OUT))
              if f.startswith(f"v{v:02d}_dump_") and f.endswith(".npz")]
        P = np.concatenate([z["p"] for z in zs], 0).astype(np.float64)
        W = np.concatenate([z["wi"] for z in zs], 0).astype(np.float64)
        WT = np.concatenate([z["w"] for z in zs], 0).astype(np.float64)
        ins = ((P >= 0) & (P <= 1)).all(1)
        P, W, WT = P[ins], W[ins], WT[ins]
        paths.append((P, W, WT))
        print(f"view {v}: {int(ins.sum())} surface paths", flush=True)

    def eval_light(shell, P, W):
        env.gs_env = shell
        outs = []
        for st in range(0, len(P), 50000):
            en = min(st + 50000, len(P))
            si = mi.SurfaceInteraction3f()
            si.wi = mi.Vector3f(*[W[st:en, k].astype(np.float32) for k in range(3)])
            si.p = mi.Point3f(*[P[st:en, k].astype(np.float32) for k in range(3)])
            with torch.no_grad():
                outs.append(np.asarray(dr.migrate(dr.detach(env.eval(si)),
                                                  dr.AllocType.Host)).reshape(-1, 3))
        return np.concatenate(outs, 0)

    tot_w = {"fit": 0.0, "g": 0.0}
    num = {"fit": np.zeros(3), "g": np.zeros(3)}
    unw = {"fit": np.zeros(3), "g": np.zeros(3)}
    n_all = 0
    for v, (P, W, WT) in enumerate(paths):
        w = WT.mean(1)
        Lf = eval_light(fit_gs, P, W)
        Lg = eval_light(g_gs, P, W)
        num["fit"] += (w[:, None] * Lf).sum(0); num["g"] += (w[:, None] * Lg).sum(0)
        tot_w["fit"] += float(w.sum()); tot_w["g"] += float(w.sum())
        unw["fit"] += Lf.sum(0); unw["g"] += Lg.sum(0)
        n_all += len(P)
        print(f"view {v}: fit mean RGB {np.round(Lf.mean(0),4)}, "
              f"g1555 mean RGB {np.round(Lg.mean(0),4)}", flush=True)

    M_fit = num["fit"] / tot_w["fit"]; M_g = num["g"] / tot_w["g"]
    ratio = M_g / np.maximum(M_fit, 1e-12)
    print("weighted mean incident RGB fit", np.round(M_fit, 6))
    print("weighted mean incident RGB g1555", np.round(M_g, 6))
    print("per-channel ratio g1555/fit", np.round(ratio, 6))
    print("unweighted mean RGB fit", np.round(unw["fit"] / n_all, 6),
          "g", np.round(unw["g"] / n_all, 6),
          "ratio", np.round((unw["g"] / np.maximum(unw["fit"], 1e-12)), 6))

    o = dict(fit_ck)
    with torch.no_grad():
        r = (0.5 + C0 * fit_ck["sh"].double()) * torch.tensor(ratio, dtype=torch.float64)
        o["sh"] = ((r - 0.5) / C0).float()
    meta = dict(o.get("meta") or {})
    meta.update({"source": "per-Gaussian fitted shell scaled per channel to the "
                           "g=1.555 control's weighted mean incident RGB on 5 training views",
                 "base_checkpoint": os.path.abspath(FIT),
                 "reference_checkpoint": os.path.abspath(G1555),
                 "scale_per_channel": [float(x) for x in ratio],
                 "mean_incident_rgb_fit": [float(x) for x in M_fit],
                 "mean_incident_rgb_g1555": [float(x) for x in M_g]})
    o["meta"] = meta
    torch.save(o, SCALED)
    print("wrote", SCALED)
    json.dump({"scale": [float(x) for x in ratio], "M_fit": M_fit.tolist(),
               "M_g1555": M_g.tolist(), "n_paths": int(n_all),
               "unweighted": {"fit": (unw["fit"] / n_all).tolist(),
                              "g": (unw["g"] / n_all).tolist()}},
              open(os.path.join(OUT, "fit_scale.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
