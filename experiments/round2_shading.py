"""Round 2 / item 3: final shading on a fixed receiver plane.

For each P3 environment we shade a plane with a diffuse and a rough GGX
conductor, using one shared area-sampling estimator:

    L_o = (A/N) sum_k f(wi_k, wo) * cos_i * L(wi_k) * cos_e / r^2

Three error sources are separated by swapping exactly one component:

  interface      our query vs the real Mitsuba backend (same environment, rays)
  sampling       N=16 vs N=64 samples (same query)
  representation GS environment vs the analytic area-light scene

Run:
    PYTHONPATH=. .venv/Scripts/python.exe experiments/round2_shading.py
"""
from __future__ import annotations

import json
import os

import torch

from gs_env import QueryConfig, query
from gs_env.shading import eval_ggx
from experiments.p3_nearfield import (_blocked, emitter_samples, scene_a,
                                      scene_b, scene_c)

DTYPE = torch.float64
CFG = QueryConfig(max_depth=64, support="sigma3")
CFG_IFACE = QueryConfig(max_depth=64, support="icosphere")


def grid_plane(n, z=0.0):
    xs = torch.linspace(-0.5, 0.5, n, dtype=DTYPE)
    gx, gy = torch.meshgrid(xs, xs, indexing="ij")
    return torch.stack([gx.reshape(-1), gy.reshape(-1),
                        torch.full((gx.numel(),), z, dtype=DTYPE)], dim=-1)


def shade(probes, n_r, wo, albedo, roughness, metallic, q, area, L_fn, n_use=None):
    """``L_o`` per probe.  ``L_fn(p, wi, q)`` returns incident radiance."""
    if n_use is None or n_use >= q.shape[0]:
        qq = q
    else:
        g = torch.Generator().manual_seed(1234)
        qq = q[torch.randperm(q.shape[0], generator=g)[:n_use]]
    out = []
    for p in probes:
        d = qq - p
        r2 = (d * d).sum(-1)
        r = torch.sqrt(r2)
        cos_i = torch.clamp((d * n_r).sum(-1) / r, min=0.0)
        cos_e = torch.clamp((d * n_r).sum(-1).abs() / r, min=0.0)
        wi = d / r[:, None]
        L = L_fn(p, wi, qq)
        if roughness is None:
            f_cos = (albedo / torch.pi)[None, :] * cos_i[:, None]
        else:
            n_use_ = wi.shape[0]
            f_cos = eval_ggx(n_r.expand(n_use_, 3), wo.expand(n_use_, 3),
                             wi[:, None, :], albedo, roughness, metallic)[:, 0, :]
        contrib = f_cos * L * (cos_e / r2)[:, None]
        out.append(area / qq.shape[0] * contrib.sum(0))
    return torch.stack(out)


def rel(a, b, floor=1e-6):
    return float((a - b).abs().mean() / b.abs().mean().clamp(min=floor))


def run_scene(name, env, q, area, physical, probes, albedo, wo, n_r):
    from gs_env.mitsuba_oracle import MitsubaOracle
    oracle = MitsubaOracle(env, max_depth=CFG.max_depth)

    def gs(p, wi, q_):
        return query(env, p.expand(wi.shape[0], 3), wi, cfg=CFG)

    def gs_iface(p, wi, q_):
        return query(env, p.expand(wi.shape[0], 3), wi, cfg=CFG_IFACE)

    def backend(p, wi, q_):
        return torch.as_tensor(oracle.trace(p.expand(wi.shape[0], 3).numpy(),
                                            wi.numpy()), dtype=DTYPE)

    rows = {}
    for material, rough, metal in [("diffuse", None, 0.0), ("ggx_r0.4", 0.4, 1.0)]:
        gs_full = shade(probes, n_r, wo, albedo, rough, metal, q, area, gs)
        gs16 = shade(probes, n_r, wo, albedo, rough, metal, q, area, gs, n_use=16)
        ph = shade(probes, n_r, wo, albedo, rough, metal, q, area, physical)
        be = shade(probes, n_r, wo, albedo, rough, metal, q, area, backend, n_use=16)
        rows[material] = {
            "representation_rel": rel(gs_full, ph),
            "sampling_rel": rel(gs16, gs_full),
            "interface_rel": rel(be, gs16),
            "mean_gs": float(gs_full.mean()),
            "mean_physical": float(ph.mean()),
            "spatial_ratio": float(gs_full.max() / gs_full.min().clamp(min=1e-9)),
        }
        r = rows[material]
        print(f"  {material:9s} mean {r['mean_gs']:.5f} vs {r['mean_physical']:.5f}   "
              f"repr {r['representation_rel']:.2e}  samp {r['sampling_rel']:.2e}  "
              f"iface {r['interface_rel']:.2e}  spatial x{r['spatial_ratio']:.2f}")
    return rows


def main():
    probes = grid_plane(5)
    n_r = torch.tensor([0.0, 0.0, 1.0], dtype=DTYPE)
    wo = torch.tensor([0.0, 0.0, 1.0], dtype=DTYPE)
    albedo = torch.tensor([0.7, 0.6, 0.5], dtype=DTYPE)
    out = {}

    print("=" * 72)
    print("Scene A: area light")
    env, _p, _nr, _ne, q, area, L_e, _geo = scene_a()
    phys_a = lambda p, wi, q_: torch.full((wi.shape[0], 3), L_e, dtype=DTYPE)
    out["A"] = run_scene("A", env, q, area, phys_a, probes, albedo, wo, n_r)

    print("=" * 72)
    print("Scene B: blocker")
    env_b, _p, _nr, _ne, q_b, area_b, L_e_b, blocker = scene_b(0.004)

    def phys_b(p, wi, q_):
        vis = _blocked(p, q_, blocker)
        return torch.full((wi.shape[0], 3), L_e_b, dtype=DTYPE) * vis[:, None]

    out["B"] = run_scene("B", env_b, q_b, area_b, phys_b, probes, albedo, wo, n_r)

    print("=" * 72)
    print("Scene C: HDR small source")
    env_c, _p, L_bright, L_dark = scene_c()
    p0 = torch.tensor([[0.0, 0.0, 0.0]], dtype=DTYPE)
    w_b = torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE)
    Lb = query(env_c, p0, w_b, cfg=CFG)[0, 0].item()
    print(f"  L(bright) = {Lb:.4f} (target {L_bright}), "
          f"L(dark) = {L_dark}, ratio {Lb / L_dark:.1f}")
    out["C"] = {"L_bright": Lb, "L_dark": L_dark, "ratio": Lb / L_dark}

    os.makedirs("results", exist_ok=True)
    with open("results/round2_shading.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nwrote results/round2_shading.json")


if __name__ == "__main__":
    main()
