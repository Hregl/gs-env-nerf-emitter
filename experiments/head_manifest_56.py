"""§5.6 manifest: configs, checkpoints, light files, fixed-tensor equality."""
import hashlib
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:/projPaperNew/experiments")
import head56 as ref

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
OUT = r"D:/projPaperNew/results/head_attribution_56"
FILES = {
    "eval_config_gs": REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml",
    "eval_config_nerf": REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml",
    "ckpt_gs": REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/nerfstudio_models/step-000002319.ckpt",
    "ckpt_nerf": REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/nerfstudio_models/step-000002319.ckpt",
}
LIGHTS = {
    "A": r"D:/projPaperNew/results/head_capacity_55/lights/A.pt",
    "B": r"D:/projPaperNew/results/head_capacity_55/lights/B.pt",
    "F": r"D:/projPaperNew/results/head_capacity_55/lights/F.pt",
    "P": r"D:/projPaperNew/results/head_capacity_55/lights/P.pt",
    "Gn": OUT + "/lights/Gn.pt", "Un": OUT + "/lights/Un.pt",
    "H": OUT + "/lights/H.pt", "S": OUT + "/lights/S.pt",
}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    rep = {"files": {}, "lights": {}, "fixed_tensors": {}}
    for k, p in FILES.items():
        rep["files"][k] = {"path": p, "sha256": sha(p), "size": os.path.getsize(p)}
    cks = {k: torch.load(p, map_location="cpu", weights_only=False) for k, p in LIGHTS.items()}
    a = cks["A"]
    for k, c in cks.items():
        ent = {"path": LIGHTS[k], "sha256": sha(LIGHTS[k])}
        for t in ("centers", "scales", "quats", "opacities"):
            ent[t + "_equal_A"] = bool(torch.equal(c[t], a[t]))
        ent["meta_equal_A"] = bool(c["meta"] == a["meta"])
        ent["nonDC_sh_equal_A"] = bool(torch.equal(c["sh"][:, 1:], a["sh"][:, 1:]))
        rep["lights"][k] = ent
    for t in ("centers", "scales", "quats", "opacities"):
        rep["fixed_tensors"][t] = {"shape": list(a[t].shape),
                                   "sha256_numpy": hashlib.sha256(
                                       np.ascontiguousarray(a[t].numpy()).tobytes()).hexdigest()[:16]}
    json.dump(rep, open(os.path.join(OUT, "manifest56.json"), "w"), indent=1)
    print(json.dumps(rep["lights"], indent=1)[:1200])
    print("WROTE manifest56.json")


if __name__ == "__main__":
    main()
