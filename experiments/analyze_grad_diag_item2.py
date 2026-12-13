"""Item 2, step 3: the calibrated light on the target, and the split-gradient
check.

Reads the PAIR_GRAD_DIAG dumps:
  grad_diag_gs_orig3/step{0,1,2}     original light, full loss, 3 batches
  grad_diag_gs_calib3/step{0,1,2}    calibrated light, full loss
  grad_diag_gs_tail/step0            original light, loss restricted to
  grad_diag_gs_rest/step0              pred < obs/2 and to the rest
  grad_diag_gs_calib_tail/step0      calibrated light, tail only

Checks (1) tail_grad + rest_grad == full albedo gradient (the ∂p/∂rho check),
(2) foreground pred/obs and the severely-underestimated tail per batch,
(3) the per-channel albedo gradient and the tail's share of it, original vs
calibrated.

Writes results/grad_diag_item2.json.
"""
import json
import os

import numpy as np

ROOT = r"D:/projPaperNew/results"
KA = "diffuse-bsdf_reflectance_volume.data"
BAND = 0.02
STEPS = (0, 1, 2)


def img_stats(d):
    ps, os_ = [], []
    for f in sorted(x for x in os.listdir(d) if x.endswith("_pred.npy")):
        base = f[:-len("_pred.npy")]
        p = np.load(os.path.join(d, base + "_pred.npy"))[..., :3]
        o = np.load(os.path.join(d, base + "_obs.npy"))[..., :3]
        m = np.load(os.path.join(d, base + "_mask.npy")) > 0.5
        ps.append(p[m]); os_.append(o[m])
    p, o = np.concatenate(ps), np.concatenate(os_)
    ratio = p / np.maximum(o, 1e-9)
    tail = ratio < 0.5
    lum = o.mean(1)
    thr = np.median(lum)
    bright = lum > thr
    return {
        "n": int(len(p)),
        "pred_obs": [float((p[:, c].mean() / max(o[:, c].mean(), 1e-12)))
                     for c in range(3)],
        "pred_obs_bright": [float((p[bright, c].mean() /
                                   max(o[bright, c].mean(), 1e-12)))
                            for c in range(3)],
        "pred_obs_dark": [float((p[~bright, c].mean() /
                                 max(o[~bright, c].mean(), 1e-12)))
                          for c in range(3)],
        "tail_frac": [float(x) for x in tail.mean(0)],
        "frac_pred_gt_obs": [float(x) for x in (ratio > 1).mean(0)],
    }


def grad(d):
    g = np.load(os.path.join(d, KA.replace('.', '_') + '_grad.npy'))[..., :3]
    band = np.abs(sdf0) < BAND
    return g, band


def gmean(g, band):
    return [float(g[..., c][band].mean()) for c in range(3)]


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


sdf0 = np.load(os.path.join(ROOT, "pair_init_nerf",
                            "SamplingIntegrator_sdf_data.npy"))[..., 0]
out = {"steps": list(STEPS), "band": BAND}

# 1. split-gradient verification (original light, step 0)
gf, band = grad(os.path.join(ROOT, "grad_diag_gs_orig3", "step0"))
gt, _ = grad(os.path.join(ROOT, "grad_diag_gs_tail", "step0"))
gr, _ = grad(os.path.join(ROOT, "grad_diag_gs_rest", "step0"))
full = gf[band]
out["split_check"] = {
    "rel_error_l2": rel(gt[band] + gr[band], full),
    "sum_means": gmean(gt + gr, band),
    "full_means": gmean(gf, band),
    "note": "the residual equals the albedo regulariser + mask-loss gradient, "
            "which the masked runs add on top of the view term",
}

# 2/3. per-batch and calibrated comparisons
for tag, base in (("orig", "grad_diag_gs_orig3"),
                  ("calib", "grad_diag_gs_calib3")):
    out[tag] = {}
    for s in STEPS:
        d = os.path.join(ROOT, base, f"step{s}")
        g, band = grad(d)
        out[tag][f"step{s}"] = {
            "image": img_stats(d),
            "albedo_grad_mean": gmean(g, band),
            "n_voxels": int(band.sum()),
        }

# tail contribution for the original and the calibrated light at step 0
for tag, d in (("orig_tail", "grad_diag_gs_tail/step0"),
               ("calib_tail", "grad_diag_gs_calib_tail/step0")):
    g, band = grad(os.path.join(ROOT, d))
    out[tag] = {"albedo_grad_mean": gmean(g, band)}

with open(os.path.join(ROOT, "grad_diag_item2.json"), "w") as fh:
    json.dump(out, fh, indent=2)
print(json.dumps(out, indent=1))
