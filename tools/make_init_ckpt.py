"""Build a checkpoint of the exact pre-first-step common init.

The step-0 checkpoints saved by the trainer are already one optimiser step
past the init.  The tensors dumped by PAIR_DUMP_INIT=1 are the true pre-step
SDF and albedo; this script puts them back into a copy of the saved step-0
checkpoint so the init can be rendered for the relight protocol.
"""
import os

import numpy as np
import torch

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
INIT = r"D:/projPaperNew/results/pair_init_nerf"
KS = "SamplingIntegrator.sdf.data"
KA = "diffuse-bsdf.reflectance.volume.data"
SRC = (f"{REPO}/outputs/synthetic/pair_nerf/sdf-nerfacto/pair_anneal"
       f"/nerfstudio_models/step-000000000.ckpt")
OUT = (f"{REPO}/outputs/synthetic/pair_init_exact/sdf-nerfacto/pair_anneal"
       f"/nerfstudio_models")


def main() -> None:
    ck = torch.load(SRC, map_location="cpu", weights_only=False)
    sdf = torch.from_numpy(np.load(os.path.join(INIT, "SamplingIntegrator_sdf_data.npy")))
    alb = torch.from_numpy(np.load(os.path.join(INIT, "diffuse-bsdf_reflectance_volume_data.npy")))
    assert sdf.shape == ck["pipeline"][KS].shape, (sdf.shape, ck["pipeline"][KS].shape)
    assert alb.shape == ck["pipeline"][KA].shape, (alb.shape, ck["pipeline"][KA].shape)
    ck["pipeline"][KS] = sdf.float()
    ck["pipeline"][KA] = alb.float()
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "step-000000000.ckpt")
    torch.save(ck, p)
    print(f"wrote {p}: sdf mean {float(sdf.mean()):+.6f}, albedo mean {float(alb.mean()):.6f}")


if __name__ == "__main__":
    main()
