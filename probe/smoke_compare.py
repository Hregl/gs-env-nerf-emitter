"""Quick end-to-end smoke: our query vs naive reference vs real backend."""
import numpy as np
import torch

from gs_env import GaussianEnv, QueryConfig, query, reference_query
from gs_env.mitsuba_oracle import MitsubaOracle

env = GaussianEnv.single(center=(0, 0, 0), scale=(0.1, 0.1, 0.1),
                         opacity=0.5, sh_dc=(0, 0, 0), degree=0)

# Same rays as probe 1: axial + varying impact parameter.
b = np.array([0.0, 0.05, 0.09, 0.10, 0.15, 0.25, 0.35])
origins = np.stack([b, np.zeros_like(b), -np.ones_like(b)], axis=1)
dirs = np.tile([0.0, 0.0, 1.0], (len(b), 1))

cfg = QueryConfig(max_depth=8, srgb_primitives=False, support="icosphere")

L_ours = query(env, torch.tensor(origins), torch.tensor(dirs), cfg=cfg).numpy()
L_ref = reference_query(env, origins, dirs, max_depth=8, support="icosphere")
L_mi = MitsubaOracle(env, max_depth=8).trace(origins, dirs)

print(f"{'b':>6} {'ours':>12} {'reference':>12} {'mitsuba':>12} {'ours-ref':>10} {'ours-mi':>10}")
for i, bi in enumerate(b):
    print(f"{bi:6.2f} {L_ours[i,0]:12.6f} {L_ref[i,0]:12.6f} {L_mi[i,0]:12.6f} "
          f"{abs(L_ours[i,0]-L_ref[i,0]):10.2e} {abs(L_ours[i,0]-L_mi[i,0]):10.2e}")

# Multi-Gaussian overlap, random rays.
torch.manual_seed(0)
n = 12
env2 = GaussianEnv(
    centers=torch.randn(n, 3, dtype=torch.float64) * 0.5,
    scales=torch.rand(n, 3, dtype=torch.float64) * 0.25 + 0.05,
    quats=torch.nn.functional.normalize(torch.randn(n, 4, dtype=torch.float64), dim=-1),
    opacities=torch.rand(n, dtype=torch.float64) * 0.9 + 0.05,
    sh=torch.randn(n, 16, 3, dtype=torch.float64) * 0.3,
)
M = 64
o2 = torch.randn(M, 3, dtype=torch.float64) * 1.5
d2 = torch.nn.functional.normalize(torch.randn(M, 3, dtype=torch.float64), dim=-1)

for support in ("icosphere", "sigma3"):
    cfg2 = QueryConfig(max_depth=16, support=support)
    a = query(env2, o2, d2, cfg=cfg2).numpy()
    r = reference_query(env2, o2.numpy(), d2.numpy(), max_depth=16, support=support)
    mi = MitsubaOracle(env2, max_depth=16).trace(o2.numpy(), d2.numpy())
    scale = np.maximum(np.abs(mi), 1e-3)
    print(f"\nsupport={support}")
    print(f"  ours vs reference : max rel {np.max(np.abs(a-r)/scale):.3e}")
    print(f"  ours vs mitsuba   : max rel {np.max(np.abs(a-mi)/scale):.3e}")
    print(f"  reference vs mitsuba: max rel {np.max(np.abs(r-mi)/scale):.3e}")
    print(f"  mean |mitsuba|     : {np.mean(np.abs(mi)):.4f}")
    nz = np.abs(mi).max(axis=1) > 1e-6
    print(f"  hit rays: {nz.sum()}/{M}")
