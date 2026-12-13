"""Seed-sweep analysis (§2.45): does the severe-underestimate tail survive
sampling averaging, and is the G/B up-push accordingly reduced?

Reads results/seed_sweep/s{0..15}/step{0,1}/ (PAIR_SEED_OFFSET, spp1, fixed
init, original GS light; step 0 = batch 0 cameras, step 1 = batch 1).

Reports per batch and per channel (G/B):
  * tail fraction per single seed (range) and for the 1/4/16-sample mean
    prediction (tail defined on the *averaged* linear prediction);
  * the fraction of pixels that are dark in the mean but not in every seed;
  * writes the averaged-tail pixel masks per camera for the masked-backward
    runs (results/seed_sweep/mask_batch{0,1}/{image_idx}.npy).

Reads the full-gradient dumps from s0 and, when present, the tail gradients
from the masked runs (results/seed_sweep/tail_batch{0,1}).

Writes results/seed_sweep_summary.json.
"""
import json
import os

import numpy as np

ROOT = r"D:/projPaperNew/results"
N_SEEDS = 16
KS = "diffuse-bsdf.reflectance.volume.data"
BAND = 0.02


def load_step(step):
    preds, obss, masks, names = [], [], [], None
    for off in range(N_SEEDS):
        d = os.path.join(ROOT, "seed_sweep", f"s{off}", f"step{step}")
        files = sorted(f for f in os.listdir(d) if f.endswith("_pred.npy"))
        if names is None:
            names = files
        assert files == names, "camera batch mismatch across seeds"
        P, O, M = [], [], []
        for f in files:
            b = f[:-len("_pred.npy")]
            P.append(np.load(os.path.join(d, b + "_pred.npy"))[..., :3])
            O.append(np.load(os.path.join(d, b + "_obs.npy"))[..., :3])
            M.append(np.load(os.path.join(d, b + "_mask.npy")) > 0.5)
        preds.append(P); obss.append(O); masks.append(M)
    # the observation is identical across seeds; the rendered alpha mask is
    # stochastic at spp1 (the ray lands elsewhere in the pixel), so the
    # foreground mask is fixed to seed 0's and used for every seed
    for s in range(1, N_SEEDS):
        for i in range(len(names)):
            assert np.array_equal(obss[0][i], obss[s][i])
    return preds, obss[0], masks[0], names


def grad_stats(path, band):
    g = np.load(os.path.join(path, KS.replace(".", "_") + "_grad.npy"))[..., :3]
    return [float(g[..., c][band].mean()) for c in range(3)]


def main():
    sdf = np.load(os.path.join(ROOT, "pair_init_nerf",
                               "SamplingIntegrator_sdf_data.npy"))[..., 0]
    band = np.abs(sdf) < BAND
    out = {"n_seeds": N_SEEDS, "batches": {}}
    for step, tag in ((0, "batch0"), (1, "batch1")):
        preds, obss, masks, names = load_step(step)
        # per-camera averaged prediction and had-mask
        avg = [[np.mean([preds[s][i] for s in range(N_SEEDS)], axis=0)
                for i in range(len(names))]]
        n_pix = sum(int(m.sum()) for m in masks)
        res = {"cameras": names, "n_fg_pixels": n_pix, "per_channel": {}}
        mask_store = {}
        for c, cn in ((1, "g"), (2, "b")):
            # per-seed tail fraction
            fr = []
            for s in range(N_SEEDS):
                fr.append(float(np.concatenate(
                    [preds[s][i][..., c][masks[i]] < 0.5 * obss[i][..., c][masks[i]]
                     for i in range(len(names))]).mean()))
            # averaged tail fraction for the first 1/4/16 seeds
            def frac(n):
                a = []
                for i in range(len(names)):
                    p = np.mean([preds[s][i][..., c] for s in range(n)], axis=0)
                    a.append(p[masks[i]] < 0.5 * obss[i][..., c][masks[i]])
                return float(np.concatenate(a).mean())
            # stability of the per-pixel tail across seeds
            per_pix = []
            for i in range(len(names)):
                d = np.stack([preds[s][i][..., c][masks[i]] < 0.5 * obss[i][..., c][masks[i]]
                              for s in range(N_SEEDS)], 0)
                per_pix.append(d.mean(0))
            per_pix = np.concatenate(per_pix)
            res["per_channel"][cn] = {
                "tail_frac_per_seed": fr,
                "tail_frac_seed_mean": float(np.mean(fr)),
                "tail_frac_avg1": frac(1), "tail_frac_avg4": frac(4),
                "tail_frac_avg16": frac(16),
                "pixels_dark_always": float((per_pix == 1).mean()),
                "pixels_dark_never": float((per_pix == 0).mean()),
                "pixels_dark_partial": float(((per_pix > 0) & (per_pix < 1)).mean()),
                "mean_dark_probability": float(per_pix.mean())}
            # accumulate the averaged-tail mask per camera (G and B channels)
            for i, f in enumerate(names):
                img_idx = f.split("_")[1]
                p = avg[0][i][..., c]
                m = (p < 0.5 * obss[i][..., c]).astype(np.float32)
                if img_idx not in mask_store:
                    mask_store[img_idx] = np.zeros_like(avg[0][i], np.float32)
                mask_store[img_idx][..., c] = m
        mdir = os.path.join(ROOT, "seed_sweep", f"mask_{tag}")
        os.makedirs(mdir, exist_ok=True)
        for img_idx, m in mask_store.items():
            np.save(os.path.join(mdir, f"{img_idx}.npy"), m)
        # full gradients from seed offset 0
        gpath = os.path.join(ROOT, "seed_sweep", "s0", f"step{step}")
        res["full_grad_gb"] = [grad_stats(gpath, band)[1], grad_stats(gpath, band)[2]]
        tpath = os.path.join(ROOT, "seed_sweep", f"tail_{tag}", f"step{step}")
        if os.path.isdir(tpath):
            res["tail_grad_gb"] = [grad_stats(tpath, band)[1], grad_stats(tpath, band)[2]]
        out["batches"][tag] = res
    json.dump(out, open(os.path.join(ROOT, "seed_sweep_summary.json"), "w"), indent=2)
    for tag, r in out["batches"].items():
        print(tag, "n", r["n_fg_pixels"])
        for cn in ("g", "b"):
            x = r["per_channel"][cn]
            print(f"  {cn}: tail single-seed {min(x['tail_frac_per_seed']):.3f}-"
                  f"{max(x['tail_frac_per_seed']):.3f} (mean {x['tail_frac_seed_mean']:.3f}) | "
                  f"avg 1/4/16 {x['tail_frac_avg1']:.3f}/{x['tail_frac_avg4']:.3f}/{x['tail_frac_avg16']:.3f} | "
                  f"dark always/never/partial {x['pixels_dark_always']:.3f}/"
                  f"{x['pixels_dark_never']:.3f}/{x['pixels_dark_partial']:.3f}")
        print("  full grad G/B", [f"{v:+.2e}" for v in r["full_grad_gb"]],
              "tail grad G/B", [f"{v:+.2e}" for v in r.get("tail_grad_gb", [])])


if __name__ == "__main__":
    main()
