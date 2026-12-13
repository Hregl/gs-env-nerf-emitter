"""§3.1 quantify the moved Gaussians' contribution to the teapot shading.

Evaluates light A on the training surface paths saved by teapot_depth_build.py,
then repeats with the 16 moved Gaussians removed (opacity -> 0) and with light B
(the same Gaussians at the measured depths).  Reports the path-weighted mean
incident RGB and the lamp's share of it, plus the per-pixel foreground change
between A and B on the held-out renders saved by teapot_depth_forward.py.

Usage: python experiments/teapot_depth_contribution.py
"""
import json
import os

import numpy as np
import torch
import yaml
from pathlib import Path

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/sdf-nerfacto/v1/config.yml"
CKPTS = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/sdf-nerfacto/v1/nerfstudio_models"
SHELL_A = r"D:/projPaperNew/results/teapot_env_gs_near4k.pt"
SHELL_B = r"D:/projPaperNew/results/teapot_gs_near4k_depthB.pt"
BUILD = r"D:/projPaperNew/results/teapot_depth_build"
FWD = r"D:/projPaperNew/results/teapot_depth_forward"
OUT = r"D:/projPaperNew/results/teapot_depth_contribution"
VIEWS = (0, 1, 2, 3, 4)


def main():
    import drjit as dr
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    os.makedirs(OUT, exist_ok=True)
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex

    build = json.load(open(os.path.join(BUILD, "build.json")))
    moved = build["moved_index"]

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(CKPTS); cfg.load_step = 1999
    cfg.pipeline.env_map_path = None; cfg.pipeline.gs_env_checkpoint = None
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment()
    env.set_guiding_weight(mi.Float(1.0))
    cams = pipeline.datamanager.mi_train_dataset.cameras
    s = float(pipeline.scene_scale)

    def load(path):
        c = torch.load(path, map_location="cpu", weights_only=False)
        return GaussianEnv(*(c[k].double().to("cuda") for k in
                             ("centers", "scales", "quats", "opacities", "sh"))), c

    A, Ack = load(SHELL_A)
    B, _ = load(SHELL_B)

    def make_q(gs):
        ix = AngularIndex(gs, (0.0, 0.0, 0.0), 1.5, 0.6, support="sigma3")
        qc = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                         candidate_k=min(ix.k_bin, max(64, ix.k_req)))
        return qc, ix
    qa, ia = make_q(A)
    qb, ib = make_q(B)

    # A with the moved Gaussians removed
    ck0 = dict(Ack)
    op = Ack["opacities"].clone(); op[moved] = 0.0
    ck0["opacities"] = op
    A0 = GaussianEnv(*(ck0[k].double().to("cuda") for k in
                       ("centers", "scales", "quats", "opacities", "sh")))

    # rebuild the training surface paths (same seeds as the build script)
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
        paths.append((P[ins], W[ins], WT[ins]))
    os.environ.pop("HL_DUMP", None)

    def eval_light(shell, qc, ix, P, W):
        env.set_gs(shell, qc, s, ix)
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

    tot = 0.0
    num = {k: np.zeros(3) for k in ("A", "B", "A0")}
    for P, W, WT in paths:
        w = WT.mean(1)
        LA = eval_light(A, qa, ia, P, W)
        LB = eval_light(B, qb, ib, P, W)
        L0 = eval_light(A0, qa, ia, P, W)
        num["A"] += (w[:, None] * LA).sum(0)
        num["B"] += (w[:, None] * LB).sum(0)
        num["A0"] += (w[:, None] * L0).sum(0)
        tot += float(w.sum())
    M = {k: v / tot for k, v in num.items()}
    print("weighted mean incident RGB A     ", np.round(M["A"], 6))
    print("weighted mean incident RGB B     ", np.round(M["B"], 6))
    print("weighted mean incident RGB A-lamp", np.round(M["A0"], 6))
    share = (M["A"] - M["A0"]) / np.maximum(M["A"], 1e-12)
    print("moved-Gaussian share of incident RGB (A - A0)/A:", np.round(share, 4))
    print("B/A - 1:", np.round(M["B"] / M["A"] - 1, 5))

    # per-pixel A vs B differences on the saved held-out renders
    pix = {}
    for seed in (0, 12345):
        for name in ("0009", "0019", "0029", "0039", "0049"):
            pa = os.path.join(FWD, f"{name}_A_s{seed}.npy")
            pb = os.path.join(FWD, f"{name}_B_s{seed}.npy")
            if not (os.path.exists(pa) and os.path.exists(pb)):
                continue
            a = np.load(pa).astype(np.float64); b = np.load(pb).astype(np.float64)
            d = np.abs(a - b).mean(-1)
            pix[f"{name}_s{seed}"] = {"mean": float(d.mean()), "max": float(d.max()),
                                      "n_gt_0p01": int((d > 0.01).sum()),
                                      "n_pixels": int(d.size)}
    json.dump({"mean_incident_A": M["A"].tolist(), "mean_incident_B": M["B"].tolist(),
               "mean_incident_A_without_moved": M["A0"].tolist(),
               "share_of_incident_rgb": share.tolist(), "relative_B_vs_A": (M["B"] / M["A"] - 1).tolist(),
               "n_paths": int(sum(len(p[0]) for p in paths)), "pixel_diff": pix},
              open(os.path.join(OUT, "contribution.json"), "w"), indent=2)
    print("wrote", os.path.join(OUT, "contribution.json"))


if __name__ == "__main__":
    main()
