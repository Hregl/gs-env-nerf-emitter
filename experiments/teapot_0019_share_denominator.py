"""§3.3 audit of the 0019 moved-Gaussian share and the +29.4% denominator.

The earlier +29.4% was computed as
    sum_p w_p * L_subset_B(p) / sum_p w_p * L_subset_A(p) - 1
on the same 2,930 lamp-region background paths (the A dump's weights), where
L_subset is the query of the 16-Gaussian subset ALONE (paths that hit none of
them contribute zero; it is not a mean over hit paths).

Here we also compute the exact full-shell marginal contribution
    L_full - L_zero   (the 16 Gaussians' opacities set to zero)
and report:
  * share_A = sum w (L_A - L_A0) / sum w L_A, share_B likewise;
  * the moved-contribution sum ratio (should be ~1.921 * 0.9917 / 0.9699 = 1.964
    if the share and total figures are consistent);
  * the hit fraction and the per-hit-path mean of the subset query for each arm;
  * the subset-query ratio over the common path set (the old +29.4%) and over
    each arm's own hit set.

Usage: python experiments/teapot_0019_share_denominator.py
"""
import json
import os

import cv2
import numpy as np
import torch

DATA = r"D:/projPaperNew/third_party/nerf-emitter-main/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
SHELL_A = r"D:/projPaperNew/results/teapot_env_gs_near4k.pt"
SHELL_B = r"D:/projPaperNew/results/teapot_gs_near4k_depthB.pt"
BUILD = r"D:/projPaperNew/results/teapot_depth_build/build.json"
DUMP = r"D:/projPaperNew/results/teapot_0019_lamp"
OUT = r"D:/projPaperNew/results/teapot_0019_lamp/share_audit.json"


def main():
    import drjit as dr
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import glob
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex

    b = json.load(open(BUILD))
    moved = np.array(b["moved_index"], dtype=np.int64)

    o = cv2.imread(os.path.join(DATA, "images", "0019.exr"), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1]
    obs = o.astype(np.float64).mean(-1)
    m = cv2.imread(os.path.join(DATA, "masks", "0019.png"), cv2.IMREAD_UNCHANGED)[..., 0] > 128
    lamp = (~m) & (obs > 20.0)

    zs = [np.load(f) for f in sorted(glob.glob(os.path.join(DUMP, "dump_*.npz")))]
    P = np.concatenate([z["p"] for z in zs], 0).astype(np.float64)
    W = np.concatenate([z["wi"] for z in zs], 0).astype(np.float64)
    WT = np.concatenate([z["w"] for z in zs], 0).astype(np.float64)
    PX = np.concatenate([z["px"] for z in zs], 0).astype(np.int64)
    PY = np.concatenate([z["py"] for z in zs], 0).astype(np.int64)
    ST = np.concatenate([z["strategy"] for z in zs], 0).astype(np.int64)
    w = WT.mean(1)
    ok = (PX >= 0) & (PX < 512) & (PY >= 0) & (PY < 512)
    sel = (ST == 4) & ok
    inl = np.zeros(len(P), bool); inl[ok] = lamp[PY[ok], PX[ok]]
    idx = np.nonzero(sel & inl)[0]
    print(f"lamp-region paths {len(idx)}")

    def load(path):
        c = torch.load(path, map_location="cpu", weights_only=False)
        return c

    ckA, ckB = load(SHELL_A), load(SHELL_B)

    def gs(ck):
        return GaussianEnv(*(ck[k].double().to("cuda") for k in
                             ("centers", "scales", "quats", "opacities", "sh")))

    def sub(ck):
        o = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in ck.items()}
        for k in ("centers", "scales", "quats", "opacities", "sh"):
            o[k] = o[k][moved]
        return o

    def zero(ck):
        o = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in ck.items()}
        op = o["opacities"].clone(); op[moved] = 0.0; o["opacities"] = op
        return o

    shells = {"A": gs(ckA), "A_zero": gs(zero(ckA)), "A_sub": gs(sub(ckA)),
              "B": gs(ckB), "B_zero": gs(zero(ckB)), "B_sub": gs(sub(ckB))}
    q = {}
    for k, g in shells.items():
        ix = AngularIndex(g, (0.0, 0.0, 0.0), 1.5, 0.6, support="sigma3")
        q[k] = (ix, QueryConfig(max_depth=2, support="sigma3", chunk_size=8192,
                                fast_topk=True,
                                candidate_k=min(ix.k_bin, max(64, ix.k_req))))
    # build one env to evaluate on: create a bare emitter is hard; use the
    # pipeline's env via eval_setup
    import yaml
    from pathlib import Path
    from nerfstudio.utils.eval_utils import eval_setup
    CFG = r"D:/projPaperNew/third_party/nerf-emitter-main/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/sdf-nerfacto/v1/config.yml"
    CKPTS = r"D:/projPaperNew/third_party/nerf-emitter-main/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/sdf-nerfacto/v1/nerfstudio_models"
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(CKPTS); cfg.load_step = 1999
    cfg.pipeline.env_map_path = None; cfg.pipeline.gs_env_checkpoint = None
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    env = pipeline.sdf_scene.environment()
    s = float(pipeline.scene_scale)

    Pz, Wz = P[idx], W[idx]
    out = {"n_paths": int(len(idx)), "w_sum": float(w[idx].sum())}
    L = {}
    for k, g in shells.items():
        ix, qc = q[k]
        env.set_gs(g, qc, s, ix)
        vals = []
        for st in range(0, len(Pz), 50000):
            en = min(st + 50000, len(Pz))
            si = mi.SurfaceInteraction3f()
            si.wi = mi.Vector3f(*[Wz[st:en, c].astype(np.float32) for c in range(3)])
            si.p = mi.Point3f(*[Pz[st:en, c].astype(np.float32) for c in range(3)])
            with torch.no_grad():
                vals.append(np.asarray(dr.migrate(dr.detach(env.eval(si)),
                                                  dr.AllocType.Host)).reshape(-1, 3))
        L[k] = np.concatenate(vals, 0)
    ww = w[idx][:, None]
    def S(k):
        return float((ww * L[k]).sum())
    totA, totB = S("A"), S("B")
    cA = np.maximum(L["A"] - L["A_zero"], 0).mean(-1)
    cB = np.maximum(L["B"] - L["B_zero"], 0).mean(-1)
    share_A = float((w[idx] * cA).sum() / max((w[idx] * L["A"].mean(-1)).sum(), 1e-12))
    share_B = float((w[idx] * cB).sum() / max((w[idx] * L["B"].mean(-1)).sum(), 1e-12))
    moved_ratio_full = float((w[idx] * cB).sum() / max((w[idx] * cA).sum(), 1e-12))
    subA = L["A_sub"].mean(-1); subB = L["B_sub"].mean(-1)
    hitA = subA > 0; hitB = subB > 0
    common = float((w[idx] * subB).sum() / max((w[idx] * subA).sum(), 1e-12))
    own_hit_ratio = float((w[idx][hitB] * subB[hitB]).mean() /
                          max((w[idx][hitA] * subA[hitA]).mean(), 1e-12))
    out.update({
        "total_rel_change": float(totB / totA - 1),
        "share_A": share_A, "share_B": share_B,
        "moved_contribution_ratio_fullshell": moved_ratio_full,
        "moved_contribution_rel_change_fullshell": moved_ratio_full - 1,
        "implied_from_share_and_total": float((totB / totA) * share_B / share_A),
        "subset_ratio_common_paths": common,
        "subset_rel_change_common_paths": common - 1,
        "hit_fraction_A": float(hitA.mean()), "hit_fraction_B": float(hitB.mean()),
        "subset_mean_per_hit_path_A": float((w[idx][hitA] * subA[hitA]).sum() /
                                            max(w[idx][hitA].sum(), 1e-12)),
        "subset_mean_per_hit_path_B": float((w[idx][hitB] * subB[hitB]).sum() /
                                            max(w[idx][hitB].sum(), 1e-12)),
        "subset_ratio_weighted_per_hit_path": own_hit_ratio,
        "subset_mean_over_all_paths_A": float(subA.mean()),
        "subset_mean_over_all_paths_B": float(subB.mean()),
    })
    json.dump(out, open(OUT, "w"), indent=2)
    print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
