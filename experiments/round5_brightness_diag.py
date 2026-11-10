"""Round 5 diagnostic: is the 38.6% illumination error a brightness scale?

Fit one scalar ``g`` on the training views' target foreground so that
``g * I_fit ~= I_ref``, apply the same ``g`` to held-out views, and split the
corrected residual by the sphere's bright side / dark side / terminator.

True geometry and material are used here *only* for this diagnostic.

Run:
    PYTHONPATH=. .venv/Scripts/python.exe experiments/round5_brightness_diag.py
"""
from __future__ import annotations

import json
import os

import torch

from gs_env.shading import camera_rays, shade_diffuse
from experiments.round5_image_env import (GT_ALBEDO, GT_R, GT_Z0, TRAIN_VIEWS,
                                          TEST_VIEWS, make_emitter,
                                          fit_environment, perturb_env,
                                          shell_env, soft_sphere, DTYPE, RES)

SS = 2
SAMPLES = 24


def render_diag(env, z0, r, albedo, views):
    """Images at ``ss x ss`` plus per-pixel normals at base resolution."""
    emitter = make_emitter(env)
    center = torch.stack([torch.zeros((), dtype=DTYPE),
                          torch.zeros((), dtype=DTYPE),
                          torch.as_tensor(z0, dtype=DTYPE)])
    r = torch.as_tensor(r, dtype=DTYPE)
    imgs, covs, normals = [], [], []
    for i, c in enumerate(views):
        cs = dict(c); cs["width"] *= SS; cs["height"] *= SS
        o, d, _ = camera_rays(dtype=DTYPE, **cs)
        p, n, cov = soft_sphere(o, d, center, r, width=0.03)
        shade = shade_diffuse(emitter, p, n, albedo, n_samples=SAMPLES, seed=i)
        img = cov[:, None] * shade
        w, h = c["width"], c["height"]
        img = img.reshape(w, SS, h, SS, 3).mean(dim=(1, 3)).reshape(-1, 3)
        cov = cov.reshape(w, SS, h, SS).mean(dim=(1, 3)).reshape(-1)

        o0, d0, _ = camera_rays(dtype=DTYPE, **c)
        _p0, n0, cov0 = soft_sphere(o0, d0, center, r, width=0.03)
        imgs.append(img); covs.append(cov); normals.append((n0, cov0))
    return imgs, covs, normals


def rel_l2(a, b, mask):
    num = sum((((x - y) ** 2) * mask[i][:, None]).sum()
              for i, (x, y) in enumerate(zip(a, b)))
    den = sum(((y ** 2) * mask[i][:, None]).sum()
              for i, (y) in enumerate(b))
    return float(num / den.clamp(min=1e-12))


def fit_g(fit_imgs, ref_imgs, masks):
    num = sum((x * y * m[:, None]).sum() for x, y, m in zip(fit_imgs, ref_imgs, masks))
    den = sum(((x ** 2) * m[:, None]).sum() for x, m in zip(fit_imgs, masks))
    return float(num / den.clamp(min=1e-12))


def region_residual(fit_img, ref_img, mask, normal, light_dir):
    cos = (normal * light_dir).sum(-1)
    regions = {
        "bright": (cos > 0.5) & mask,
        "dark": (cos < 0.0) & mask,
        "terminator": (cos.abs() < 0.2) & mask,
    }
    out = {}
    for name, sel in regions.items():
        if int(sel.sum()) == 0:
            out[name] = {"n": 0}
            continue
        a = fit_img[sel]; b = ref_img[sel]
        out[name] = {
            "n": int(sel.sum()),
            "mean_rel_residual": float(((a - b).abs() / b.abs().clamp(min=1e-8)).mean()),
            "weighted_ratio": float(a.sum() / b.sum().clamp(min=1e-12)),
            "mean_abs_residual": float((a - b).abs().mean()),
        }
    return out


def main():
    true_env = shell_env()
    init = perturb_env(true_env, seed=0)
    fitted, hist, fit_time = fit_environment(true_env, init, TRAIN_VIEWS)
    print(f"env fit: {hist[0]:.2e} -> {hist[-1]:.2e} ({fit_time:.0f}s)")

    z0 = torch.tensor(GT_Z0, dtype=DTYPE)
    r = torch.tensor(GT_R, dtype=DTYPE)
    fit_tr, cov_tr, n_tr = render_diag(fitted, z0, r, GT_ALBEDO, TRAIN_VIEWS)
    ref_tr, _, _ = render_diag(true_env, z0, r, GT_ALBEDO, TRAIN_VIEWS)
    fit_te, cov_te, n_te = render_diag(fitted, z0, r, GT_ALBEDO, TEST_VIEWS)
    ref_te, _, _ = render_diag(true_env, z0, r, GT_ALBEDO, TEST_VIEWS)

    m_tr = [c > 0.5 for c in cov_tr]
    m_te = [c > 0.5 for c in cov_te]

    g = fit_g(fit_tr, ref_tr, m_tr)
    print(f"fitted brightness scale g = {g:.4f}  (1/g = {1.0/g:.4f})")

    before_tr = rel_l2(fit_tr, ref_tr, m_tr)
    after_tr = rel_l2([g * x for x in fit_tr], ref_tr, m_tr)
    before_te = rel_l2(fit_te, ref_te, m_te)
    after_te = rel_l2([g * x for x in fit_te], ref_te, m_te)
    print(f"illumination error  train: {before_tr:.4f} -> {after_tr:.4f}")
    print(f"illumination error  test : {before_te:.4f} -> {after_te:.4f}")

    per_view = []
    for i in range(len(TRAIN_VIEWS)):
        gi = fit_g([fit_tr[i]], [ref_tr[i]], [m_tr[i]])
        per_view.append(gi)
    print("per-view g:", [round(x, 4) for x in per_view],
          "spread", round(max(per_view) - min(per_view), 4))

    light_dir = torch.tensor([1.0, 0.0, 0.0], dtype=DTYPE)
    regions = {}
    for i in range(len(TRAIN_VIEWS)):
        corrected = g * fit_tr[i]
        regions[f"train_{i}"] = region_residual(corrected, ref_tr[i], m_tr[i],
                                                n_tr[i][0], light_dir)
    for i in range(len(TEST_VIEWS)):
        corrected = g * fit_te[i]
        regions[f"test_{i}"] = region_residual(corrected, ref_te[i], m_te[i],
                                               n_te[i][0], light_dir)

    print("region residuals after correction:")
    for k, v in regions.items():
        print("  ", k, {r: ({"n": x["n"], "ratio": round(x["weighted_ratio"], 3),
                             "abs": f"{x['mean_abs_residual']:.2e}"}
                            if "weighted_ratio" in x else {"n": x["n"]})
                        for r, x in v.items()})

    out = {
        "g": g, "inv_g": 1.0 / g,
        "illumination": {"train_before": before_tr, "train_after": after_tr,
                         "test_before": before_te, "test_after": after_te},
        "per_view_g": per_view,
        "per_view_g_spread": max(per_view) - min(per_view),
        "regions": regions,
        "note": "true geometry and material used only for this diagnostic",
    }
    os.makedirs("results", exist_ok=True)
    with open("results/round5_brightness_diag.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nwrote results/round5_brightness_diag.json")


if __name__ == "__main__":
    main()
