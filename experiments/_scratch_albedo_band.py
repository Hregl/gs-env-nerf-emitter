import torch, numpy as np
CK = r"D:/projPaperNew/third_party/nerf-emitter-main/outputs/synthetic/teapot_alb_srgb_a_u320/sdf-nerfacto/v1/nerfstudio_models/step-000002319.ckpt"
ck = torch.load(CK, map_location="cpu", weights_only=False)["pipeline"]
sdf = np.asarray(ck["SamplingIntegrator.sdf.data"], dtype=np.float32)[..., 0]
base = np.asarray(ck["principled-bsdf.base_color.volume.data"], dtype=np.float32)[..., :3]
print("shapes", sdf.shape, base.shape, "sdf range", sdf.min(), sdf.max(), "base range", base.min(), base.max())
for b in (1, 2, 4, 8):
    band = np.abs(sdf) < b / 256.0
    print(f"band {b}/256 n={band.sum()} mean={np.round(base[band].mean(0),4)} std={np.round(base[band].std(0),4)}")
out = base[np.abs(sdf) > 0.02]
print("outside |sdf|>0.02 mean", np.round(out.mean(0), 4), "std", np.round(out.std(0), 4),
      "unique-ish", np.round(np.percentile(out, [5, 50, 95], axis=0), 4))
