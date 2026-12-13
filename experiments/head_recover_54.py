"""§5.4 §1.4: A -> C -> A light-switch recovery on continuous rays.

Each candidate is loaded into a *fresh* GaussianEnv with its own caches
(gs._shell_cuda / gs._fast cleared), exactly the deployment path, and the
same rays are queried.  Checks: A->A bit equality after save/reload, the
expected change under C, unchanged hits and occlusion, agreement with the
independent brute-force operator, and the centre-specific response.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:/projPaperNew")
sys.path.insert(0, r"D:/projPaperNew/experiments")
sys.path.insert(0, r"D:/projPaperNew/tools")

OUT = r"D:/projPaperNew/results/head_radial_54"
LIGHTS = {k: os.path.join(OUT, "lights", f"{k}.pt") for k in "ABCL"}


def load_env(path):
    from gs_env.gaussians import GaussianEnv
    ck = torch.load(path, map_location="cpu", weights_only=False)
    gs = GaussianEnv(*(ck[k].cuda() for k in
                       ("centers", "scales", "quats", "opacities", "sh")))
    return gs, ck


def main():
    from gs_env.shell_cuda import ShellCuda
    import gs_env.fast_query as fq
    from gs_env.nearfield_50 import load_light
    from gs_env.query import QueryConfig
    from bench_52 import boundary_tensors
    from gs_env.angular import AngularIndex

    light = load_light(r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt")
    B = {k: v.double() for k, v in boundary_tensors(light["meta"]).items()}
    fq.set_boundary(B)
    cfg = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192,
                      fast_topk=True, candidate_k=305, alpha_clamp=0.9999,
                      transmittance_cutoff=0.01)
    z = np.load(r"D:/projPaperNew/results/head_support_51/rays_obj_gs.npz")
    sel = np.random.default_rng(0).choice(len(z["frame"]), 60000, replace=False)
    O = torch.tensor(np.stack([z["ox"][sel], z["oy"][sel], z["oz"][sel]], 1))
    D = torch.tensor(np.stack([z["dx"][sel], z["dy"][sel], z["dz"][sel]], 1))
    rep = {}
    L = {}
    ids = {}
    for tag in ("A", "C", "A2"):
        p = LIGHTS["A"] if tag == "A2" else LIGHTS[tag]
        gs, _ = load_env(p)
        gs._shell_cuda = None
        gs._fast = None
        qc = ShellCuda(gs, B, 1.5, 0.6, 128, 64, mode="exit")
        out, aux = qc.forward(O, D, cfg)
        L[tag] = out.detach()
        ids[tag] = aux["ids"].detach()
        rep[tag] = {"mean": float(out.mean()), "nonzero": float((out.max(-1).values > 0).float().mean())}
        print(tag, rep[tag], flush=True)
    d = (L["A"] - L["A2"]).abs()
    rep["A_recovery"] = {"max_abs": float(d.max()), "rel_l1": float(d.sum() / L["A"].abs().sum()),
                         "id_equal": float((ids["A"] == ids["A2"]).double().mean())}
    dC = (L["C"] - L["A"]).abs()
    rep["C_vs_A"] = {"max_abs": float(dC.max()), "rel_l1": float(dC.sum() / L["A"].abs().sum()),
                     "id_equal": float((ids["C"] == ids["A"]).double().mean()),
                     "changed_rays": float((dC.max(-1).values > 1e-9).float().mean())}
    # independent brute force on a subsample
    from head_comp50_audit import Deployed
    dep = Deployed(light)
    sub = slice(0, 4096)
    q1 = dep.q1(O[sub], D[sub], K=2).detach()
    for tag in ("A", "C"):
        dd = (L[tag][sub] - q1).abs()
        rep[f"{tag}_vs_q1"] = {"max_abs": float(dd.max()),
                               "rel_l1": float(dd.sum() / q1.abs().sum())}
    # centre-specific response: rays whose first local hit is 4612
    first = ids["A"][:, 0]
    centre_rays = first == 4612
    rep["centre_first_rays"] = {"n": int(centre_rays.sum()),
                                "mean_A": float(L["A"][centre_rays].mean()) if centre_rays.any() else None,
                                "mean_C": float(L["C"][centre_rays].mean()) if centre_rays.any() else None}
    json.dump(rep, open(os.path.join(OUT, "recover.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "centre_first_rays"}, indent=1))
    print("centre", rep["centre_first_rays"])
    print("DONE")


if __name__ == "__main__":
    main()
