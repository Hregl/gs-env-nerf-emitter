"""Build the cross-relight checkpoints for the paired reconstructions.

Creates two checkpoints at step 239 that swap one component between the two
arms, leaving everything else on the base arm:

    nerf_sdf_gs_alb : NeRF arm's SDF   + GS arm's albedo
    gs_sdf_nerf_alb : GS arm's SDF     + NeRF arm's albedo

Used by the cross-relight evaluation (same frames/seed/official env maps as
the original relight evals), so the loss can be attributed to the material or
to the geometry.
"""
import os

import torch

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
KS = "SamplingIntegrator.sdf.data"
KA = "diffuse-bsdf.reflectance.volume.data"
STEP = 239


def ckpt(arm: str) -> str:
    return (f"{REPO}/outputs/synthetic/pair_{arm}/sdf-nerfacto/pair_anneal"
            f"/nerfstudio_models/step-{STEP:09d}.ckpt")


def out_dir(name: str) -> str:
    p = (f"{REPO}/outputs/synthetic/{name}/sdf-nerfacto/pair_anneal"
         f"/nerfstudio_models")
    os.makedirs(p, exist_ok=True)
    return p


def main() -> None:
    nerf = torch.load(ckpt("nerf"), map_location="cpu", weights_only=False)
    gs = torch.load(ckpt("gs"), map_location="cpu", weights_only=False)
    assert set(nerf["pipeline"]) == set(gs["pipeline"]), "pipeline key mismatch"
    for k in (KS, KA):
        assert nerf["pipeline"][k].shape == gs["pipeline"][k].shape, (k, "shape")

    # A: NeRF base, GS albedo
    mix_a = {k: (v.clone() if torch.is_tensor(v) else v)
             for k, v in nerf.items()}
    mix_a["pipeline"] = {k: (v.clone() if torch.is_tensor(v) else v)
                         for k, v in nerf["pipeline"].items()}
    mix_a["pipeline"][KA] = gs["pipeline"][KA].clone()
    pa = os.path.join(out_dir("pair_mix_nerf_sdf_gs_alb"),
                      f"step-{STEP:09d}.ckpt")
    torch.save(mix_a, pa)

    # B: GS base, NeRF albedo
    mix_b = {k: (v.clone() if torch.is_tensor(v) else v)
             for k, v in gs.items()}
    mix_b["pipeline"] = {k: (v.clone() if torch.is_tensor(v) else v)
                         for k, v in gs["pipeline"].items()}
    mix_b["pipeline"][KA] = nerf["pipeline"][KA].clone()
    pb = os.path.join(out_dir("pair_mix_gs_sdf_nerf_alb"),
                      f"step-{STEP:09d}.ckpt")
    torch.save(mix_b, pb)

    for name, d in (("nerf_sdf_gs_alb", mix_a), ("gs_sdf_nerf_alb", mix_b)):
        s = d["pipeline"][KS]
        a = d["pipeline"][KA]
        print(f"{name}: sdf mean {float(s.mean()):+.6f} | albedo mean "
              f"{float(a.mean()):.4f}  ->  {pa if name.startswith('nerf') else pb}")


if __name__ == "__main__":
    main()
