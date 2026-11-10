"""Build and save the final GS light for the paired reconstruction:
background shell (source cone removed) + the corrected chandelier at its
recovered distance (0.7596 GL), scales x 0.07596.

The saved checkpoint has the background Gaussians first (the far shell,
radius 10) and the near lamp last, so the pipeline can build the angular
index on the far part and always include the near part.

Run from D:/projPaperNew:
    OPENCV_IO_ENABLE_OPENEXR=1 python experiments/build_gs_light_final.py
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:/projPaperNew/experiments")
sys.path.insert(0, r"D:/projPaperNew")
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main")
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python")

import head_phase2b_lamp as P2
import head_depth_phase1 as H

OUT = r"D:/projPaperNew/results/head_env_final_near.pt"


def main():
    Ms, rots = H.load_frames()
    fit = P2.train_fit(Ms, rots)
    P = np.array(fit["P"])
    r_gl = fit["radius"] * P2.SCENE_SCALE
    u_true = P / np.linalg.norm(P)
    core = P2.build_core(Ms, rots, P)
    shell = P2.load_shell()
    bg, n_src, prior, L = P2.background_shell(shell, u_true, max_deg=25.0)
    near_c = P2.core_env(core["bins"], r_gl, core["bin_deg"])
    n_far = len(bg["centers"])
    n_near = len(near_c[0])
    env = {
        "centers": torch.cat([bg["centers"], torch.tensor(near_c[0])], 0),
        "scales": torch.cat([bg["scales"], torch.tensor(near_c[1])], 0),
        "quats": torch.cat([bg["quats"], torch.tensor(near_c[2])], 0),
        "opacities": torch.cat([bg["opacities"], torch.tensor(near_c[3])], 0),
        "sh": torch.cat([bg["sh"], torch.tensor(near_c[4])], 0),
        "meta": {"n_far": int(n_far), "n_near": int(n_near),
                 "removed_bins": int(n_src), "prior": float(prior),
                 "r_gl": float(r_gl), "u_true": u_true.tolist(),
                 "fit": fit, "core_flux": core["total_flux"],
                 "core_bins": core["n_bins"]},
    }
    torch.save(env, OUT)
    print(json.dumps(env["meta"], indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
