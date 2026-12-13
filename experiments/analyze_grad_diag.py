"""First-update diagnostic: what the two lights predict, and which way the
albedo is pushed at step 0.

Reads the PAIR_GRAD_DIAG=1 dumps (`results/grad_diag_{nerf,gs}/`): per-camera
predicted/observed RGB and foreground masks for the same six training cameras
at step 0, plus the accumulated gradient of the loss w.r.t. the SDF and albedo
volumes.  Aggregates

  * pred/obs per channel on the foreground, split by the observed luminance
    median into bright and dark halves;
  * the albedo gradient on the surface band (|SDF_init| < 0.02), per channel;
  * the agreement between -grad (the descent direction) and the actual albedo
    change over 0 -> 120 steps.

Writes results/grad_diag_summary.json.
"""
import json
import os

import numpy as np

ROOT = r"D:/projPaperNew/results"
KS = "SamplingIntegrator.sdf.data"
KA = "diffuse-bsdf.reflectance.volume.data"
BAND = 0.02


def load_ckpt_albedo(arm):
    import torch
    p = (r"D:/projPaperNew/third_party/nerf-emitter-main/outputs/synthetic"
         f"/pair_{arm}/sdf-nerfacto/pair_anneal/nerfstudio_models"
         f"/step-000000120.ckpt")
    return torch.load(p, map_location="cpu", weights_only=False)["pipeline"][KA].numpy()


def _collect(d):
    """Per-channel arrays of pred, obs on the foreground for all cameras."""
    ps, os_, ms = [], [], []
    for f in sorted(x for x in os.listdir(d) if x.endswith("_pred.npy")):
        base = f[:-len("_pred.npy")]
        p = np.load(os.path.join(d, base + "_pred.npy"))[..., :3]
        o = np.load(os.path.join(d, base + "_obs.npy"))[..., :3]
        m = np.load(os.path.join(d, base + "_mask.npy")) > 0.5
        ps.append(p[m]); os_.append(o[m])
    return np.concatenate(ps), np.concatenate(os_)


def ratio_bins(d):
    """Share of foreground samples in each pred/obs bin, per channel."""
    p, o = _collect(d)
    ratio = p / np.maximum(o, 1e-9)
    out = []
    for lo, hi in ((0.0, 0.5), (0.5, 1.0), (1.0, np.inf)):
        sel = (ratio >= lo) & (ratio < hi)
        out.append({"bin": f"{lo}-{hi}",
                    "frac": [float(x) for x in sel.mean(0)],
                    "n": int(sel.sum())})
    return out


def grad_weight_bins(d, eps=1e-3):
    """Signed and absolute dLoss/dpred mass per pred/obs bin and channel."""
    p, o = _collect(d)
    ddp = np.sign(p - o) / (p + eps) - np.abs(p - o) / (p + eps) ** 2
    ratio = p / np.maximum(o, 1e-9)
    out = []
    for lo, hi in ((0.0, 0.5), (0.5, 1.0), (1.0, np.inf)):
        sel = (ratio >= lo) & (ratio < hi)
        out.append({"bin": f"{lo}-{hi}", "n": int(sel.sum(0).sum()),
                    "signed_mass": [float(x) for x in np.where(sel, ddp, 0).sum(0)],
                    "abs_mass": [float(x) for x in np.where(sel, np.abs(ddp), 0).sum(0)]})
    return out


def image_stats(d):
    """Aggregate pred/obs over cameras, per channel, bright/dark halves."""
    files = sorted(f for f in os.listdir(d) if f.endswith("_pred.npy"))
    acc = {h: {"pred": np.zeros(3), "obs": np.zeros(3), "n": 0,
               "over": np.zeros(3)} for h in ("bright", "dark", "all")}
    per_cam = {}
    for f in files:
        base = f[:-len("_pred.npy")]
        pred = np.load(os.path.join(d, base + "_pred.npy"))[..., :3]
        obs = np.load(os.path.join(d, base + "_obs.npy"))[..., :3]
        mask = np.load(os.path.join(d, base + "_mask.npy")) > 0.5
        if not mask.any():
            continue
        lum = obs[mask].mean(axis=1)
        thr = np.median(lum)
        for name, sel in (("bright", mask & (obs.mean(-1) > thr)),
                          ("dark", mask & (obs.mean(-1) <= thr)),
                          ("all", mask)):
            if not sel.any():
                continue
            acc[name]["pred"] += pred[sel].sum(0)
            acc[name]["obs"] += obs[sel].sum(0)
            acc[name]["n"] += int(sel.sum())
            acc[name]["over"] += (pred[sel] > obs[sel]).sum(0)
        per_cam[base] = {"n": int(mask.sum()),
                         "pred_mean": [float(x) for x in pred[mask].mean(0)],
                         "obs_mean": [float(x) for x in obs[mask].mean(0)]}
    out = {}
    for name, a in acc.items():
        if a["n"] == 0:
            continue
        out[name] = {"ratio": [float(p / max(o, 1e-9)) for p, o in zip(a["pred"], a["obs"])],
                     "frac_pred_gt_obs": [float(x / a["n"]) for x in a["over"]],
                     "n": a["n"]}
    return out, per_cam


def volume_stats(arm, sdf0):
    g = np.load(os.path.join(ROOT, f"grad_diag_{arm}",
                             "diffuse-bsdf_reflectance_volume_data_grad.npy"))
    g = g[..., :3]
    band = np.abs(sdf0) < BAND
    a120 = load_ckpt_albedo(arm)[..., :3]
    delta = a120 - 0.5
    upd = -g  # descent direction
    sel = band
    res = {"n_voxels": int(sel.sum())}
    for c, name in enumerate("rgb"):
        gu = upd[..., c][sel]
        dd = delta[..., c][sel]
        # sign agreement between the first descent direction and the 0->120 change
        agree = float(np.mean(np.sign(gu) == np.sign(dd)))
        pos = gu > 0
        res[name] = {
            "grad_mean": float(g[..., c][sel].mean()),
            "descent_mean": float(gu.mean()),
            "descent_pos_frac": float(np.mean(pos)),
            "delta120_mean": float(dd.mean()),
            "delta120_pos_frac": float(np.mean(dd > 0)),
            "sign_agreement": agree,
            "delta120_mean_where_descent_pos": float(dd[pos].mean()) if pos.any() else 0.0,
            "delta120_mean_where_descent_neg": float(dd[~pos].mean()) if (~pos).any() else 0.0,
        }
    # which voxels the first step pushes brightest, and where the 120-step
    # change actually happened
    mag = np.abs(upd).mean(-1)
    res["top10pct_descent_abs_mean_delta120"] = float(
        np.abs(delta).mean(-1)[sel][np.argsort(-mag[sel])[:max(1, int(0.1 * sel.sum()))]].mean())
    res["all_descent_abs_mean_delta120"] = float(np.abs(delta).mean(-1)[sel].mean())
    return res


def main():
    sdf0 = np.load(os.path.join(ROOT, "pair_init_nerf",
                                "SamplingIntegrator_sdf_data.npy"))[..., 0]
    out = {}
    for arm in ("nerf", "gs"):
        d = os.path.join(ROOT, f"grad_diag_{arm}")
        img, per_cam = image_stats(d)
        out[arm] = {"image": img, "ratio_bins": ratio_bins(d),
                    "grad_weight_bins": grad_weight_bins(d),
                    "per_camera": per_cam,
                    "albedo_gradient": volume_stats(arm, sdf0)}
    # same training pixels in both arms?  The ground truth must be identical
    # exactly; the rendered mask may differ by float round-off.
    obs_same = True
    mask_close = True
    for f in sorted(os.listdir(os.path.join(ROOT, "grad_diag_nerf"))):
        if f.endswith("_obs.npy"):
            obs_same = obs_same and np.array_equal(
                np.load(os.path.join(ROOT, "grad_diag_nerf", f)),
                np.load(os.path.join(ROOT, "grad_diag_gs", f)))
        if f.endswith("_mask.npy"):
            a = np.load(os.path.join(ROOT, "grad_diag_nerf", f))
            b = np.load(os.path.join(ROOT, "grad_diag_gs", f))
            mask_close = mask_close and float(np.abs(a - b).max()) < 1e-6
    out["same_training_pixels"] = bool(obs_same and mask_close)
    out["obs_bit_identical"] = bool(obs_same)
    out["mask_max_diff_lt_1e-6"] = bool(mask_close)
    with open(os.path.join(ROOT, "grad_diag_summary.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
