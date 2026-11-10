"""old16 vs the corrected near lamp on the *common init* (the TSDF SDF and
the flat 0.50 albedo saved in pair_nerf_s0), with the canonical-frame MIS
evaluation.  Same 20 eval frames as the paired run.

Run:
    EVAL_CFG=...config_pair_nerf_s0.yml python experiments/eval_old16_common_init.py
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:/projPaperNew/experiments")
sys.path.insert(0, r"D:/projPaperNew")
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main")
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python")

import head_phase2b_mis as P2M
import head_phase2b_lamp as P2
import head_depth_phase1 as H

OUT = r"D:/projPaperNew/results/head_old16_vs_near_common_init.json"


def main():
    from gs_env import QueryConfig
    cfg = QueryConfig(max_depth=16, support="sigma3")
    Ms, rots = H.load_frames()
    fit = P2.train_fit(Ms, rots)
    P = np.array(fit["P"])
    u_true = P / np.linalg.norm(P)
    core = P2.build_core(Ms, rots, P)
    old16 = P2.load_shell()
    ck = torch.load(r"D:/projPaperNew/results/head_env_final_near.pt", weights_only=False)
    near = {k: ck[k] for k in ("centers", "scales", "quats", "opacities", "sh")}
    envs = {"old16": old16, "near": near}
    res = P2M.shade_mis(envs, core, u_true, cfg)
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=2)
    for k, v in res["agg"].items():
        print(f"{k}: psnr {v['psnr']:.2f} by_rot "
              f"{({r: round(x,2) for r,x in v['by_rotation'].items()})} "
              f"pred/obs {v['pred_over_obs']:.3f}", flush=True)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
