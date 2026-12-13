"""Zero-training roughness variants of the Teapot GS u320 checkpoint.

The unirough-0.2 scene optimises one global roughness value stored at
`principled-bsdf.roughness.volume.data` (1x1x1x1).  This script writes copies
of the step-2319 checkpoint with that value replaced, plus an eval config per
variant (experiment_name updated, load_dir/load_step cleared), leaving SDF,
base colour, cameras, sampling and evaluation untouched.

Usage: python tools/make_rough_variants.py
"""
import hashlib
import json
import os
import shutil

import torch

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
SRC = (REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320"
       "/sdf-nerfacto/v1")
VARIANTS = {"_r2436": 0.2436, "_r2000": 0.2000}
KEY = "principled-bsdf.roughness.volume.data"


def main():
    cfg_src = os.path.join(SRC, "eval_config.yml")
    ck_src = os.path.join(SRC, "nerfstudio_models", "step-000002319.ckpt")
    base_exp = "teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320"
    meta = {"source_checkpoint": ck_src,
            "source_sha256": hashlib.sha256(open(ck_src, "rb").read()).hexdigest(),
            "variants": {}}
    for suffix, value in VARIANTS.items():
        exp = base_exp + suffix
        out = os.path.join(REPO, "outputs/synthetic", exp, "sdf-nerfacto/v1")
        os.makedirs(os.path.join(out, "nerfstudio_models"), exist_ok=True)
        d = torch.load(ck_src, map_location="cpu", weights_only=False)
        old = float(d["pipeline"][KEY].reshape(-1)[0])
        d["pipeline"][KEY] = torch.full_like(d["pipeline"][KEY], value)
        dst = os.path.join(out, "nerfstudio_models", "step-000002319.ckpt")
        torch.save(d, dst)
        # eval config: same as the source, new experiment name
        lines = open(cfg_src, encoding="utf-8").read().splitlines()
        lines = [l.replace("experiment_name: " + base_exp, "experiment_name: " + exp)
                 for l in lines]
        txt = "\n".join(lines) + "\n"
        txt = txt.replace("load_step: 2159", "load_step: null")
        open(os.path.join(out, "eval_config.yml"), "w", encoding="utf-8").write(txt)
        meta["variants"][suffix] = {"experiment": exp, "roughness": value,
                                    "previous": old,
                                    "checkpoint": dst,
                                    "sha256": hashlib.sha256(open(dst, "rb").read()).hexdigest()}
        print(f"{suffix}: roughness {old:.4f} -> {value:.4f}; wrote {dst}", flush=True)
    json.dump(meta, open(os.path.join(SRC, "roughness_variants.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
