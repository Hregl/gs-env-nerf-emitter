"""Summary of the native-map vs same-map-GS 24-update pair."""
import glob
import hashlib
import json
import os
import re
import sys

import numpy as np
import torch

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
ENVS = ("lythwood", "ballroom", "cathedral_prerotate")
ARMS = ("map", "gsmap")
SHARED = len(sys.argv) > 1 and sys.argv[1] == "shared"
SUFFIX = "_mappair_shared_" if SHARED else "_mappair_"
OUT = (r"D:/projPaperNew/results/teapot_mappair_shared_summary.json" if SHARED
       else r"D:/projPaperNew/results/teapot_mappair_summary.json")


def ckpt_materials(exp):
    d = os.path.join(REPO, "outputs/synthetic", exp, "sdf-nerfacto/v1/nerfstudio_models")
    cks = sorted(glob.glob(os.path.join(d, "step-*.ckpt")))
    if not cks:
        return None
    latest = cks[-1]
    sd = torch.load(latest, map_location="cpu", weights_only=False)["pipeline"]
    rough = float(sd["principled-bsdf.roughness.volume.data"].numpy().reshape(-1)[0])
    sdf = sd["SamplingIntegrator.sdf.data"].numpy()[..., 0]
    alb = sd["principled-bsdf.base_color.volume.data"].numpy()
    band = alb[np.abs(sdf) < 0.02].mean(0).tolist()
    return {"ckpt": os.path.basename(latest), "rough": rough, "alb": band}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    rep = {}
    for arm in ARMS:
        exp = f"teapot-unirough-0.2_bedroom_v2{SUFFIX}{arm}"
        res = os.path.join(REPO, "results/synthetic", exp, "sdf-nerfacto/v1")
        ps = {}
        for e in ENVS:
            p = os.path.join(res, e, "metric.json")
            if os.path.exists(p):
                ps[e] = float(json.load(open(p))["results"]["psnr"])
        mat = ckpt_materials(exp)
        step2000 = (os.path.join(REPO, "outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init",
                                 "sdf-nerfacto/v1/nerfstudio_models/step-000001999.ckpt") if SHARED
                    else os.path.join(REPO, "outputs/synthetic", exp,
                                      "sdf-nerfacto/v1/nerfstudio_models/step-000002000.ckpt"))
        rep[arm] = {"relight": ps,
                    "relight_mean": float(np.mean(list(ps.values()))) if ps else None,
                    "materials": mat,
                    "step2000_sha256": sha(step2000) if os.path.exists(step2000) else None}
    init_shared = (rep["map"]["step2000_sha256"] is not None
                   and rep["map"]["step2000_sha256"] == rep["gsmap"]["step2000_sha256"])
    if SHARED:
        rep["shared_init_checkpoint"] = {
            "path": "outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/"
                    "sdf-nerfacto/v1/nerfstudio_models/step-000001999.ckpt",
            "sha256": rep["map"]["step2000_sha256"],
            "note": "both arms loaded this file with --load-dir/--load-step 1999"}
    rep["shared_init_at_step2000"] = bool(init_shared)
    for arm in ARMS:
        r = rep[arm]
        print(f"{arm:6s} relight "
              + " ".join(f"{e} {r['relight'].get(e, float('nan')):.3f}" for e in ENVS)
              + f" mean {r['relight_mean'] or float('nan'):.3f}"
              + (f" | rough {r['materials']['rough']:.4f} alb "
                 + "/".join(f"{x:.3f}" for x in r["materials"]["alb"])
                 if r["materials"] else " | no ckpt"))
    print("shared init (step-2000 hashes equal):", init_shared,
          rep["map"]["step2000_sha256"], rep["gsmap"]["step2000_sha256"])
    json.dump(rep, open(OUT, "w"), indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
