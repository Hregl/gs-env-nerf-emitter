"""§2.41: per-pixel lamp/shell decomposition of the fixed-target foreground.

Uses the same fixed init, cameras (batch 0 = step 0, batch 1 = step 1), masks,
bright/dark split and linear RGB as §2.40.  The four renders per batch differ
only in the emitter's emitted radiance:

    orig      = lamp + shell            (head_env_final_near.pt)
    calib     = g*lamp + shell          (head_env_final_near_calib.pt)
    lamponly  = lamp, shell zeroed      (head_env_final_near_lamponly.pt)
    shellonly = shell, lamp zeroed      (head_env_final_near_shellonly.pt)

Checks the two decomposition identities, then reports
  A. pixels that newly enter the severely-underestimated tail (p<obs/2)
     under the calibrated light: share of the foreground, lamp contribution
     median, linear MAE before/after;
  B. dark-side pixels already over-bright under the original light: shell
     share, fraction still over-bright with the shell only, and the signed
     errors of orig / calib / shell-only.

Writes results/light_decomposition_item3.json.
"""
import json
import os

import numpy as np

ROOT = r"D:/projPaperNew/results"
CAL = json.load(open(os.path.join(ROOT, "gs_light_calibration.json")))
G = np.asarray(CAL["gains_lamp"])[0]      # lamp gains R/G/B (selected model)
STEPS = (0, 1)


def load_cams(tag, step):
    d = os.path.join(ROOT, f"grad_diag_fixed_{tag}", f"step{step}")
    out = {}
    for f in sorted(x for x in os.listdir(d) if x.endswith("_pred.npy")):
        b = f[:-len("_pred.npy")]
        out[b] = (np.load(os.path.join(d, b + "_pred.npy"))[..., :3],
                  np.load(os.path.join(d, b + "_obs.npy"))[..., :3],
                  np.load(os.path.join(d, b + "_mask.npy")) > 0.5)
    return out


def per_camera_groupB(step, thr):
    """Dark-side over-bright pixels under the *global* dark threshold (the
    same mask as the 154-pixel table), with the shell-only behaviour and the
    image region per camera."""
    o = load_cams("orig", step)
    s = load_cams("shellonly", step)
    rows = {}
    for name in sorted(o):
        po, ob, m = o[name]
        ps = s[name][0]
        if not m.any():
            continue
        lum = ob.mean(-1)
        dark = m & (lum <= thr)
        for c, nm in enumerate("rgb"):
            sel = dark & (po[..., c] > ob[..., c])
            if not sel.any():
                continue
            ys, xs = np.nonzero(sel)
            rows.setdefault(name, {})[nm] = {
                "n": int(sel.sum()),
                "shell_still_over": float((ps[..., c][sel] > ob[..., c][sel]).mean()),
                "signed_orig": float((po[..., c][sel] - ob[..., c][sel]).mean()),
                "signed_shell": float((ps[..., c][sel] - ob[..., c][sel]).mean()),
                "centroid_uv": [float(xs.mean() / po.shape[1]),
                                float(ys.mean() / po.shape[0])],
                "u_range": [float(xs.min() / po.shape[1]),
                            float(xs.max() / po.shape[1])],
            }
    return rows


def load(tag, step, masks=None):
    d = os.path.join(ROOT, f"grad_diag_fixed_{tag}", f"step{step}")
    files = sorted(f for f in os.listdir(d) if f.endswith("_pred.npy"))
    P, O, M, names = [], [], [], []
    for f in files:
        b = f[:-len("_pred.npy")]
        P.append(np.load(os.path.join(d, b + "_pred.npy"))[..., :3])
        O.append(np.load(os.path.join(d, b + "_obs.npy"))[..., :3])
        M.append(np.load(os.path.join(d, b + "_mask.npy")) > 0.5)
        names.append(b)
    if masks is None:
        masks = M
    return (np.concatenate([p[m] for p, m in zip(P, masks)]),
            np.concatenate([o[m] for o, m in zip(O, masks)]), names, masks)


def signed_mean(p, o):
    return [float((p[:, c] - o[:, c]).mean()) for c in range(3)]


def mae(p, o):
    return [float(np.abs(p[:, c] - o[:, c]).mean()) for c in range(3)]


out = {"lamp_gains": [float(x) for x in G], "batches": {}}
for step in STEPS:
    orig, obs, names0, masks0 = load("orig", step)
    cal, obs2, names1, _ = load("calib", step, masks0)
    lamp, obs3, names2, _ = load("lamponly", step, masks0)
    shell, obs4, names3, _ = load("shellonly", step, masks0)
    assert np.array_equal(obs, obs2) and np.array_equal(obs, obs3) \
        and np.array_equal(obs, obs4), "observation mismatch between variants"
    assert names0 == names1 == names2 == names3, "camera batch mismatch"
    n = obs.shape[0]
    gthr = float(np.median(obs.mean(1)))
    b = {"cameras": [x.split("_")[1] for x in names0],
         "n_pixels": int(n), "global_dark_threshold": gthr}
    out["batches"][f"step{step}"] = b

    # decomposition identities
    res_a = orig - (lamp + shell)
    res_b = cal - (G[None, :] * lamp + shell)
    b["residual_lamp_shell"] = {
        "mean_abs": [float(x) for x in np.abs(res_a).mean(0)],
        "max_abs": [float(x) for x in np.abs(res_a).max(0)],
        "rel_mean": [float(x) for x in np.abs(res_a).mean(0) / np.abs(orig).mean(0)]}
    b["residual_calibrated"] = {
        "mean_abs": [float(x) for x in np.abs(res_b).mean(0)],
        "max_abs": [float(x) for x in np.abs(res_b).max(0)],
        "rel_mean": [float(x) for x in np.abs(res_b).mean(0) / np.abs(orig).mean(0)]}

    # dark-side reproduction of the §2.40 table (observed-luminance halves)
    lum = obs.mean(1)
    dark = lum <= np.median(lum)
    b["dark_side_pred_obs"] = {
        "orig": [float(orig[dark, c].mean() / obs[dark, c].mean()) for c in range(3)],
        "calib": [float(cal[dark, c].mean() / obs[dark, c].mean()) for c in range(3)]}

    # A. newly entering the severe tail under the calibrated light
    lamp_share = lamp / np.maximum(lamp + shell, 1e-12)
    a = {}
    for c, nm in enumerate("rgb"):
        sel = (orig[:, c] >= 0.5 * obs[:, c]) & (cal[:, c] < 0.5 * obs[:, c])
        a[nm] = {
            "n": int(sel.sum()),
            "frac_fg": float(sel.mean()),
            "lamp_share_median": float(np.median(lamp_share[sel, c])) if sel.any() else None,
            "lamp_share_median_all_fg": float(np.median(lamp_share[:, c])),
            "mae_orig": float(np.abs(orig[sel, c] - obs[sel, c]).mean()) if sel.any() else None,
            "mae_cal": float(np.abs(cal[sel, c] - obs[sel, c]).mean()) if sel.any() else None,
            "signed_orig": float((orig[sel, c] - obs[sel, c]).mean()) if sel.any() else None,
            "signed_cal": float((cal[sel, c] - obs[sel, c]).mean()) if sel.any() else None,
        }
    b["new_tail"] = a

    # B. dark-side pixels already over-bright under the original light
    bb = {}
    for c, nm in enumerate("rgb"):
        sel = dark & (orig[:, c] > obs[:, c])
        bb[nm] = {
            "n": int(sel.sum()),
            "frac_of_dark": float(sel.sum() / max(int(dark.sum()), 1)),
            "frac_shell_still_over": float((shell[sel, c] > obs[sel, c]).mean()) if sel.any() else None,
            "signed_orig": float((orig[sel, c] - obs[sel, c]).mean()) if sel.any() else None,
            "signed_cal": float((cal[sel, c] - obs[sel, c]).mean()) if sel.any() else None,
            "signed_shell": float((shell[sel, c] - obs[sel, c]).mean()) if sel.any() else None,
            "mae_orig": float(np.abs(orig[sel, c] - obs[sel, c]).mean()) if sel.any() else None,
            "mae_cal": float(np.abs(cal[sel, c] - obs[sel, c]).mean()) if sel.any() else None,
            "mae_shell": float(np.abs(shell[sel, c] - obs[sel, c]).mean()) if sel.any() else None,
        }
    b["dark_overbright"] = bb
    b["per_camera_dark_overbright"] = per_camera_groupB(step, gthr)
    print(f"step{step}: n={n}, cameras={b['cameras']}")

out["reproduction_note"] = (
    "batch 0 reproduces §2.40 to 0.01-0.02 in the G/B pred/obs ratio; batch 1 "
    "differs "
    "(fixed-init orig 4.06/5.84 vs §2.40 3.56/5.12) because the §2.40 batch-1 "
    "renders were taken after one Adam step (first-step update up to ~2e-2 on "
    "surface albedo), while §2.41 renders both batches at the true init as "
    "requested. The camera sets, masks and observed pixels are identical.")
out["section_2_40_dark_side_gb"] = {
    "batch0": {"orig": [1.802, 2.341], "calib": [1.784, 2.308]},
    "batch1": {"orig": [3.555, 5.124], "calib": [1.018, 1.117]}}

with open(os.path.join(ROOT, "light_decomposition_item3.json"), "w") as fh:
    json.dump(out, fh, indent=2)
print(json.dumps(out, indent=1))
