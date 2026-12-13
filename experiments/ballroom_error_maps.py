"""Ballroom dual-seed paired error maps (initial vs fitted distribution).

Four float-prediction groups were produced by re-running the same eval protocol
that gave the §2.100 numbers (ballroom relight, 20 frames, effective 64 spp):

  init_s42  brightcal_initscale        ballroom PSNR 21.7126
  fit_s42   mappair_shared_gsfit_fast  ballroom PSNR 22.4628  (fit leads 0.7502)
  init_s43  brightcal_initscale_s43    ballroom PSNR 21.6457
  fit_s43   brightcal_fitraw_s43       ballroom PSNR 22.5881  (fit leads 0.9425)

Per foreground pixel this script computes the sRGB squared error of each arm
(the official metric's linear_to_srgb + GT clamp) and the paired difference

    diff = err_init - err_fit        (> 0 -> the fitted-distribution arm is better)

for both seeds, with one shared colour scale.  It checks the per-frame PSNR
against the official per-frame dump, then measures whether the two seeds agree
on a spatial region (pixel correlation of the diff maps, overlap of the improved
and degraded sets).

Outputs (results/ballroom_maps/maps/): per-view PNGs, mean diff maps per seed,
an agreement map, and summary.json.

Usage: python experiments/ballroom_error_maps.py
"""
import json
import os

import cv2
import numpy as np

DATA = r"D:/projPaperNew/third_party/nerf-emitter-main/data/instant-ngp/relight_evaluate/teapot-unirough-0.2_in_ballroom"
ROOT = r"D:/projPaperNew/results/ballroom_maps"
OUT = os.path.join(ROOT, "maps")
ARMS = {"init_s42": "init_s42", "fit_s42": "fit_s42",
        "init_s43": "init_s43", "fit_s43": "fit_s43"}
N = 20


def linear_to_srgb(x):
    y = np.where(x > 0.0031308, 1.055 * np.power(np.clip(x, 0, None), 1 / 2.4) - 0.055,
                  12.92 * np.clip(x, 0, None))
    y = np.minimum(y, 1.0)
    return y


def load_gt(k):
    o = cv2.imread(os.path.join(DATA, "images", f"{k:04d}.exr"), cv2.IMREAD_UNCHANGED)
    o = o[..., :3][..., ::-1].astype(np.float64)
    m = cv2.imread(os.path.join(DATA, "masks", f"{k:04d}.png"), cv2.IMREAD_UNCHANGED)[..., 0] > 128
    return o, m


def main():
    os.makedirs(OUT, exist_ok=True)
    # ---- per-frame errors
    err = {a: [] for a in ARMS}
    masks = []
    gts = []
    for k in range(N):
        o, m = load_gt(k)
        srgb_gt = np.clip(linear_to_srgb(o), 0, 1)
        masks.append(m); gts.append(srgb_gt)
        for a in ARMS:
            f = os.path.join(ROOT, ARMS[a], "float", f"{k:06d}_rgb.npy")
            p = np.load(f).astype(np.float64)
            fm = os.path.join(ROOT, ARMS[a], "float", f"{k:06d}_mask.npy")
            if os.path.exists(fm):
                mb = np.load(fm)
                if mb.ndim == 3:
                    mb = mb[..., 0]
                if k == 0:
                    inter = ((mb > 0.5) & m).sum(); union = ((mb > 0.5) | m).sum()
                    print(f"mask check {a}: IoU with masks/{k:04d}.png = {inter/max(union,1):.4f}")
            srgb_p = linear_to_srgb(p)
            e = ((srgb_p - srgb_gt) ** 2).mean(-1)
            err[a].append(e)
    masks = np.stack(masks); gts = np.stack(gts)
    for a in ARMS:
        err[a] = np.stack(err[a])

    # ---- reproduce the official per-frame PSNRs
    rep = {"frames": {}, "means": {}}
    for a in ARMS:
        ps = []
        for k in range(N):
            m = masks[k]
            psnr = 10 * np.log10(1.0 / max(err[a][k][m].mean(), 1e-12))
            ps.append(float(psnr))
        rep["frames"][a] = ps
        rep["means"][a] = float(np.mean(ps))
        print(f"{a}: mean per-frame PSNR {np.mean(ps):.4f} (official metric "
              f"{json.load(open(os.path.join(ROOT, ARMS[a], 'metric.json')))['results']['psnr']:.4f})")
    for seed, init, fit in (("42", "init_s42", "fit_s42"), ("43", "init_s43", "fit_s43")):
        rep[f"delta_ball_{seed}"] = rep["means"][fit] - rep["means"][init]
        print(f"seed {seed}: fitted - initial ballroom = {rep[f'delta_ball_{seed}']:+.4f} dB")

    # ---- paired diff maps
    diff = {}
    for seed, init, fit in (("42", "init_s42", "fit_s42"), ("43", "init_s43", "fit_s43")):
        diff[seed] = err[init] - err[fit]
    allv = np.concatenate([np.abs(diff[s][masks]).ravel() for s in diff])
    vmax = float(np.percentile(allv, 99.0))
    print("shared colour scale vmax (|diff| p99):", round(vmax, 5))
    # use a slightly larger scale so most of the map is visible
    scale = max(vmax, 1e-6)

    def colorize(d, m):
        t = np.clip(d / scale, -1, 1)
        img = np.zeros((*t.shape, 3), np.uint8)
        img[..., 1] = 50
        img[..., 2] = (60 * (1 - np.abs(t))).astype(np.uint8) + (195 * np.clip(t, 0, None)).astype(np.uint8)   # red (BGR)
        img[..., 0] = (60 * (1 - np.abs(t))).astype(np.uint8) + (195 * np.clip(-t, 0, None)).astype(np.uint8)  # blue
        img[~m] = (24, 24, 24)
        return img

    for k in range(N):
        m = masks[k]
        rows = []
        for seed in ("42", "43"):
            c = colorize(diff[seed][k], m)
            cv2.putText(c, f"seed {seed}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            rows.append(c)
        cv2.imwrite(os.path.join(OUT, f"pair_{k:04d}.png"), np.concatenate(rows, 1))

    # ---- seed agreement
    inside = masks.astype(bool)
    cor = []
    for k in range(N):
        m = inside[k]
        a = diff["42"][k][m]; b = diff["43"][k][m]
        if a.std() > 1e-12 and b.std() > 1e-12:
            cor.append(float(np.corrcoef(a, b)[0, 1]))
    pos42 = diff["42"] > 0; pos43 = diff["43"] > 0
    deg42 = diff["42"] < 0; deg43 = diff["43"] < 0
    n = max(int(inside.sum()), 1)
    improved_overlap = float(((pos42 & pos43) & inside).sum() / n)
    degraded_overlap = float(((deg42 & deg43) & inside).sum() / n)
    either_imp = float(((pos42 | pos43) & inside).sum() / n)
    either_deg = float(((deg42 | deg43) & inside).sum() / n)
    jacc_imp = float(((pos42 & pos43) & inside).sum() / max(((pos42 | pos43) & inside).sum(), 1))
    jacc_deg = float(((deg42 & deg43) & inside).sum() / max(((deg42 | deg43) & inside).sum(), 1))
    # per-view sign agreement on the mean diff
    view_agree = []
    for k in range(N):
        m = inside[k]
        view_agree.append(float(np.sign(diff["42"][k][m].mean()) == np.sign(diff["43"][k][m].mean())))
    # mean maps
    mean_diff = {s: diff[s].mean(0) for s in ("42", "43")}
    agree = (mean_diff["42"] > 0) & (mean_diff["43"] > 0) & inside.any(0)
    dis = (mean_diff["42"] < 0) & (mean_diff["43"] < 0) & inside.any(0)
    for s in ("42", "43"):
        c = colorize(mean_diff[s], inside.any(0))
        cv2.putText(c, f"mean diff seed {s}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.imwrite(os.path.join(OUT, f"mean_diff_{s}.png"), c)
    ag = np.zeros((512, 512, 3), np.uint8); ag[inside.any(0)] = (40, 40, 40)
    ag[agree] = (0, 0, 255); ag[dis] = (255, 0, 0)
    cv2.putText(ag, "both seeds improved (red) / degraded (blue)", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.imwrite(os.path.join(OUT, "agreement.png"), ag)

    rep.update({"corr_per_frame": cor, "corr_mean": float(np.mean(cor)),
                "improved_both_frac": improved_overlap, "degraded_both_frac": degraded_overlap,
                "improved_either_frac": either_imp, "degraded_either_frac": either_deg,
                "jaccard_improved": jacc_imp, "jaccard_degraded": jacc_deg,
                "view_mean_sign_agree": view_agree,
                "n_improved_both_px": int(((pos42 & pos43) & inside).sum()),
                "n_degraded_both_px": int(((deg42 & deg43) & inside).sum()),
                "n_fg_px": int(inside.sum()),
                "vmax_shared": scale})
    json.dump(rep, open(os.path.join(OUT, "summary.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in rep.items()
                      if k not in ("frames",)}, indent=1)[:3000])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
