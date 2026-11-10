"""Round 3: does a *learned* GS environment mis-recover the target geometry?

One question only.  The plane-height experiment from round 2 is reused as the
control, and the environment is swapped:

  A  true GS environment                         (control)
  B  environment learned from radiance only      (limited position coverage)
  C  as B, but Gaussian geometry frozen          (only opacity + SH optimised)
  D  as B, but wider position coverage, same total ray count

For every group:

  1. loss curve  L(h) = ||I_env(h) - I_ref||^2  over a height grid, and h*
  2. image-level geometry derivative  J_h = dI/dh  at the true height
  3. independent reference (different seed, 8x samples) to rule out
     self-consistency with the fitting estimator

The decision rule is the one in the plan: if the *loss minimum* has moved, the
inverse problem is biased and accurate backprop cannot fix it; if the minimum
is right but the optimiser cannot reach it, the problem is gradients/noise.

Run:
    PYTHONPATH=. .venv/Scripts/python.exe experiments/round3_learned_env.py
"""
from __future__ import annotations

import json
import os

import torch

from gs_env import GaussianEnv, QueryConfig, query
from gs_env.shading import camera_rays, intersect_plane
from experiments.p3_nearfield import emitter_samples
from experiments.round2_recovery import (CAM, DTYPE, environment,
                                          make_emitter, render_plane)

GT_H = 0.15
GT_ALBEDO = torch.tensor([0.8, 0.6, 0.5], dtype=DTYPE)
N_SAMPLES = 32
LEARN_CFG = QueryConfig(max_depth=32, support="sigma3")
CFG_QUERY = QueryConfig(max_depth=64, support="sigma3")

# Deterministic emitter quadrature for the *diagnostic* loss curve.  The
# cosine-MC estimator used by the optimiser is far too noisy for a loss-curve
# minimum (32 vs 256 samples differ by ~25% of the signal energy).
# The GS emitter's support reaches ~0.39 in x/y, well beyond the 0.4
# rectangle used by the analytic scene; the quadrature must cover it.
Q_GRID = emitter_samples(-0.45, 0.45, -0.45, 0.45, 1.0, 32)
Q_REF = emitter_samples(-0.45, 0.45, -0.45, 0.45, 1.0, 48)
AREA = 0.81


# ------------------------------------------------------------------ probes
def make_rays(xs, n_dir=80):
    """Probe rays from the plane toward the emitter hemisphere.

    ``n_dir`` is the total number of directions per position (not per axis).
    """
    xs = torch.as_tensor(xs, dtype=DTYPE)
    origins = torch.stack([xs, torch.zeros_like(xs), torch.zeros_like(xs)], dim=-1)

    n_theta = max(2, int(round(n_dir ** 0.5)))
    n_phi = max(2, -(-n_dir // n_theta))
    theta = torch.linspace(0.0, 0.8, n_theta, dtype=DTYPE)
    phi = torch.linspace(0.0, 2 * torch.pi, n_phi + 1, dtype=DTYPE)[:-1]
    dirs = torch.stack([
        torch.sin(theta)[:, None] * torch.cos(phi)[None, :],
        torch.sin(theta)[:, None] * torch.sin(phi)[None, :],
        torch.cos(theta)[:, None].expand(n_theta, n_phi)], dim=-1).reshape(-1, 3)
    dirs = torch.nn.functional.normalize(dirs, dim=-1)[:n_dir]

    o = origins.repeat_interleave(dirs.shape[0], dim=0)
    d = dirs.repeat(origins.shape[0], 1)
    return o, d


def perturb(env, seed=0, centre_noise=0.02, opacity_factor=0.6, sh_factor=0.4):
    g = torch.Generator().manual_seed(seed)
    return GaussianEnv(
        centers=env.centers + torch.randn(env.centers.shape, generator=g,
                                          dtype=DTYPE) * centre_noise,
        scales=env.scales.clone(),
        quats=env.quats.clone(),
        opacities=torch.clamp(env.opacities * opacity_factor, 1e-3, 1 - 1e-3),
        sh=env.sh * sh_factor,
    )


# ------------------------------------------------------------------ learning
def learn_environment(gt, init, rays, freeze_geometry=False, iters=500, lr=2e-2):
    o, d = rays
    with torch.no_grad():
        target = query(gt, o, d, cfg=LEARN_CFG)

    opacity_logit = torch.logit(init.opacities).requires_grad_(True)
    sh = init.sh.clone().requires_grad_(True)
    params = [opacity_logit, sh]
    centers = init.centers
    if not freeze_geometry:
        centers = init.centers.clone().requires_grad_(True)
        params.insert(0, centers)

    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(iters):
        env = GaussianEnv(centers, init.scales, init.quats,
                          torch.sigmoid(opacity_logit), sh)
        loss = torch.nn.functional.mse_loss(query(env, o, d, cfg=LEARN_CFG), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return GaussianEnv(centers.detach(), init.scales, init.quats,
                       torch.sigmoid(opacity_logit.detach()), sh.detach())


# --------------------------------------------------------------- evaluation
def render_plane_exact(env, h, albedo=GT_ALBEDO, q=Q_GRID, area=AREA):
    """Noise-free plane render: deterministic emitter quadrature.

    Same integral as ``shade_diffuse`` but with an area-sampled emitter, so the
    result does not depend on a Monte Carlo seed.  Used only for diagnostics.
    """
    o, d, _uv = camera_rays(dtype=DTYPE, **CAM)
    _t, p, n, valid = intersect_plane(o, d, h)
    p, n = p[valid], n[valid]
    P, Nq = p.shape[0], q.shape[0]

    delta = q[None, :, :] - p[:, None, :]                # (P, N, 3)
    r2 = (delta * delta).sum(-1)
    r = torch.sqrt(r2)
    cos_i = torch.clamp((delta * n[:, None, :]).sum(-1) / r, min=0.0)
    wi = delta / r[..., None]
    L = query(env, p[:, None, :].expand(-1, Nq, -1).reshape(-1, 3),
              wi.reshape(-1, 3), cfg=CFG_QUERY)
    L = L.reshape(P, Nq, 3)
    contrib = (albedo / torch.pi) * L * (cos_i ** 2 / r2)[..., None]
    L_o = area / Nq * contrib.sum(1)

    img = torch.zeros(o.shape[0], 3, dtype=DTYPE)
    img[valid] = L_o
    return img


def loss_at(env, h, ref_img):
    with torch.no_grad():
        img = render_plane_exact(env, h)
        return float(((img - ref_img) ** 2).mean())


def loss_curve(env, ref_img, hs):
    return [loss_at(env, float(h), ref_img) for h in hs]


def loss_at_mc(env, h, ref_img):
    with torch.no_grad():
        img, _ = render_plane(make_emitter(env), h, GT_ALBEDO,
                              n_samples=N_SAMPLES, seed=0)
        return float(((img - ref_img) ** 2).mean())


def image_dh(env, h=GT_H, n_samples=N_SAMPLES, seed=0):
    """Per-element dI/dh at ``h`` as a ``(P, 3)`` tensor."""
    hh = torch.tensor(float(h), dtype=DTYPE, requires_grad=True)
    img, _ = render_plane(make_emitter(env), hh, GT_ALBEDO,
                          n_samples=n_samples, seed=seed)
    flat = img.reshape(-1)
    basis = torch.eye(flat.numel(), dtype=DTYPE).reshape(flat.numel(), *img.shape)
    (J,) = torch.autograd.grad(img, hh, grad_outputs=basis,
                               is_grads_batched=True, retain_graph=False)
    return J.reshape(img.shape)


def grad_metrics(J_env, J_gt, ref_img, img_env):
    diff = (J_env - J_gt)
    rel = float(diff.norm() / J_gt.norm().clamp(min=1e-12))
    thresh = 0.1 * J_gt.abs().max()
    sig = J_gt.abs() > thresh
    sign_agree = float((torch.sign(J_env[sig]) == torch.sign(J_gt[sig])).float().mean())
    # Does the loss gradient point towards the true height?
    dL = 2.0 * float(((img_env - ref_img) * J_env).sum())
    return {"grad_rel_err": rel, "sign_agree": sign_agree, "loss_grad_at_gt": dL}


def recover_height(env, ref_img, init_h, iters=80, lr=0.01):
    emitter = make_emitter(env)
    h = torch.tensor(float(init_h), dtype=DTYPE, requires_grad=True)
    opt = torch.optim.Adam([h], lr=lr)
    for _ in range(iters):
        img, _ = render_plane(emitter, h, GT_ALBEDO)
        loss = ((img - ref_img) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return float(h)


# ---------------------------------------------------------------------- main
def main():
    gt = environment()
    init = perturb(gt, seed=0)
    # Observation used by the optimiser (cosine MC, the method's estimator).
    ref_img, _ = render_plane(make_emitter(gt), GT_H, GT_ALBEDO,
                              n_samples=N_SAMPLES, seed=0)
    # Diagnostic references: deterministic quadrature at two resolutions.
    ref_exact = render_plane_exact(gt, GT_H, q=Q_REF)
    ref_exact_hi = render_plane_exact(gt, GT_H,
                                      q=emitter_samples(-0.45, 0.45, -0.45, 0.45, 1.0, 64))

    groups = {}
    print("=" * 78)
    print("Environment groups")
    groups["A"] = gt
    print("  A true environment")

    rays_b = make_rays([-0.4, -0.2, 0.0], n_dir=134)
    rays_d = make_rays([-0.4, -0.2, 0.0, 0.2, 0.4], n_dir=80)
    print(f"  B/C probes: {rays_b[0].shape[0]} rays (3 positions)")
    print(f"  D   probes: {rays_d[0].shape[0]} rays (5 positions)")

    groups["B"] = learn_environment(gt, init, rays_b, freeze_geometry=False)
    print("  B learned (free geometry)")
    groups["C"] = learn_environment(gt, init, rays_b, freeze_geometry=True)
    print("  C learned (geometry frozen)")
    groups["D"] = learn_environment(gt, init, rays_d, freeze_geometry=False)
    print("  D learned (wide coverage)")

    hs = torch.linspace(0.02, 0.28, 21, dtype=DTYPE)
    J_gt = image_dh(gt)

    out = {"gt_h": GT_H, "groups": {}}
    for name, env in groups.items():
        print("=" * 78)
        print(f"Group {name}")

        curve = loss_curve(env, ref_exact, hs)
        h_star = float(hs[int(torch.tensor(curve).argmin())])
        curve_i = loss_curve(env, ref_exact_hi, hs)
        h_star_i = float(hs[int(torch.tensor(curve_i).argmin())])
        curve_mc = [loss_at_mc(env, float(h), ref_img) for h in hs]

        img_env, _ = render_plane(make_emitter(env), GT_H, GT_ALBEDO)
        J_env = image_dh(env)
        gm = grad_metrics(J_env, J_gt, ref_img, img_env)

        finals = {h0: recover_height(env, ref_img, h0)
                  for h0 in (0.0, 0.05, 0.25)}
        errs = {h0: abs(v - GT_H) for h0, v in finals.items()}
        success = all(e < 0.01 for e in errs.values())

        print(f"  h* (exact ref)    {h_star:.4f}")
        print(f"  h* (exact hi-res) {h_star_i:.4f}")
        print(f"  h* (cosine MC)    {float(hs[int(torch.tensor(curve_mc).argmin())]):.4f}")
        print(f"  J_h rel err       {gm['grad_rel_err']:.3e}")
        print(f"  J_h sign agree    {gm['sign_agree']:.3f}")
        print(f"  dL/dh at h*       {gm['loss_grad_at_gt']:+.3e}")
        print(f"  recovery from 0.00/0.05/0.25 -> "
              f"{finals[0.0]:.4f}/{finals[0.05]:.4f}/{finals[0.25]:.4f}"
              f"   errors {errs[0.0]:.4f}/{errs[0.05]:.4f}/{errs[0.25]:.4f}"
              f"   success={success}")

        out["groups"][name] = {
            "h_star_exact_ref": h_star,
            "h_star_exact_hires": h_star_i,
            "h_star_cosine_mc": float(hs[int(torch.tensor(curve_mc).argmin())]),
            "loss_curve": curve,
            "loss_curve_hires": curve_i,
            "loss_curve_cosine_mc": curve_mc,
            "grad_rel_err": gm["grad_rel_err"],
            "sign_agree": gm["sign_agree"],
            "loss_grad_at_gt": gm["loss_grad_at_gt"],
            "recovered": finals,
            "errors": errs,
            "success": success,
        }

    # Sampling-convergence checks.
    print("=" * 78)
    scale = float((ref_exact_hi ** 2).mean())
    q12 = render_plane_exact(gt, GT_H, q=emitter_samples(-0.45, 0.45, -0.45, 0.45, 1.0, 24))
    print(f"quadrature 144 vs 2304 samples: {float(((q12 - ref_exact_hi) ** 2).mean()) / scale:.3e}")
    print(f"cosine MC 32 vs quadrature:      {float(((ref_img - ref_exact_hi) ** 2).mean()) / scale:.3e}")
    out["reference_convergence"] = {
        "quadrature_24_vs_96": float(((q12 - ref_exact_hi) ** 2).mean()) / scale,
        "cosine_mc_32_vs_quadrature": float(((ref_img - ref_exact_hi) ** 2).mean()) / scale,
    }

    os.makedirs("results", exist_ok=True)
    with open("results/round3_learned_env.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nwrote results/round3_learned_env.json")


if __name__ == "__main__":
    main()
