"""§2.52: implementation equivalence at the fixed u48 checkpoint.

Compares the K-render mode (16 x (4 x 1-spp) renders) with the fast mode
(one 64-spp pass) on the same checkpoint, cameras and pixels, at three seed
offsets per implementation.  Reports, per batch:
  * the linear-RGB prediction difference (per-pixel) relative to the
    within-implementation seed spread;
  * the linear L1 loss per implementation and the difference vs its seed std;
  * the signed G/B albedo gradient (image-loss only, regulariser skipped).
"""
import json
import os

import numpy as np

ROOT = r"D:/projPaperNew/results"
KA = "diffuse-bsdf.reflectance.volume.data"
KS = "SamplingIntegrator.sdf.data"
BAND = 0.02
STEPS = {"batchA": 48, "batchB": 49}
IMPLS = ("A", "B")


def load(impl, off, step, masks=None):
    d = os.path.join(ROOT, "eqtest", f"{impl}_s{off}", f"step{step}")
    files = sorted(f for f in os.listdir(d) if f.endswith("_pred.npy"))
    P, O, M = [], [], []
    for f in files:
        b = f[:-len("_pred.npy")]
        P.append(np.load(os.path.join(d, b + "_pred.npy"))[..., :3])
        O.append(np.load(os.path.join(d, b + "_obs.npy"))[..., :3])
        M.append(np.load(os.path.join(d, b + "_mask.npy")) > 0.5)
    if masks is None:
        masks = M
    pred = np.concatenate([p[m] for p, m in zip(P, masks)])
    obs = np.concatenate([o[m] for o, m in zip(O, masks)])
    g = np.load(os.path.join(d, KA.replace('.', '_') + '_grad.npy'))[..., :3]
    sdf = np.load(os.path.join(ROOT, "pair_init_nerf",
                               "SamplingIntegrator_sdf_data.npy"))[..., 0]
    band = np.abs(sdf) < BAND
    grad = [float(g[..., c][band].mean()) for c in range(3)]
    return pred, obs, grad, [f.split('_')[1] for f in files]


def main():
    out = {}
    for bname, step in STEPS.items():
        # fixed foreground mask: seed 0 of implementation A, applied to every
        # run (the rendered alpha is stochastic per seed/implementation)
        ref = load("A", 0, step)
        # rebuild the mask list from the reference run
        rd = os.path.join(ROOT, "eqtest", "A_s0", f"step{step}")
        mfiles = sorted(f for f in os.listdir(rd) if f.endswith("_mask.npy"))
        ref_masks = [np.load(os.path.join(rd, f)) > 0.5 for f in mfiles]
        data = {im: [load(im, off, step, ref_masks) for off in range(3)]
                for im in IMPLS}
        cams = [d[3] for im in IMPLS for d in data[im]]
        assert all(c == cams[0] for c in cams), "camera batch mismatch"
        res = {"cameras": cams[0], "step": step}
        # predictions: A vs B, compared to within-implementation seed spread
        pa = np.mean([d[0] for d in data["A"]], 0)
        pb = np.mean([d[0] for d in data["B"]], 0)
        sa = np.std([d[0] for d in data["A"]], 0)
        sb = np.std([d[0] for d in data["B"]], 0)
        obs = data["A"][0][1]
        fg = np.ones(len(obs), bool)  # already the foreground pixels
        res["pred"] = {
            "mean_abs_A_minus_B": float(np.abs(pa - pb).mean()),
            "mean_pred_A": float(np.abs(pa).mean()),
            "rel_diff": float(np.abs(pa - pb).mean() / max(np.abs(pa).mean(), 1e-12)),
            "mean_seed_std_A": float(np.mean(sa)),
            "mean_seed_std_B": float(np.mean(sb)),
            "diff_over_seed_std_A": float(np.abs(pa - pb).mean() /
                                          max(np.mean(sa), 1e-12)),
            "diff_over_seed_std_B": float(np.abs(pa - pb).mean() /
                                          max(np.mean(sb), 1e-12)),
        }
        # linear L1 loss per seed
        loss = {}
        for im in IMPLS:
            ls = [float(np.abs(d[0] - d[1]).mean()) for d in data[im]]
            loss[im] = {"per_seed": ls, "mean": float(np.mean(ls)),
                        "std": float(np.std(ls))}
        res["linear_l1"] = {"A": loss["A"], "B": loss["B"],
                           "mean_diff": loss["B"]["mean"] - loss["A"]["mean"],
                           "diff_over_pooled_std": float(
                               (loss["B"]["mean"] - loss["A"]["mean"]) /
                               max(np.sqrt((loss["A"]["std"] ** 2 +
                                            loss["B"]["std"] ** 2) / 2), 1e-12))}
        # gradients G/B
        grads = {im: np.array([d[2] for d in data[im]]) for im in IMPLS}
        res["grad_gb"] = {}
        for c, cn in ((1, "g"), (2, "b")):
            a = grads["A"][:, c]; b = grads["B"][:, c]
            pooled = float(np.sqrt((a.std() ** 2 + b.std() ** 2) / 2))
            res["grad_gb"][cn] = {
                "A_mean": float(a.mean()), "A_std": float(a.std()),
                "B_mean": float(b.mean()), "B_std": float(b.std()),
                "diff": float(b.mean() - a.mean()),
                "diff_over_pooled_std": float((b.mean() - a.mean()) /
                                              max(pooled, 1e-12))}
        out[bname] = res
    json.dump(out, open(os.path.join(ROOT, "impl_equiv.json"), "w"), indent=2)
    for bname, r in out.items():
        print(bname, "cameras", r["cameras"])
        print("  pred diff %.3g (%.1f%% of |pred|), seed std A/B %.2g/%.2g -> diff/std %.2f/%.2f"
              % (r["pred"]["mean_abs_A_minus_B"], 100 * r["pred"]["rel_diff"],
                 r["pred"]["mean_seed_std_A"], r["pred"]["mean_seed_std_B"],
                 r["pred"]["diff_over_seed_std_A"], r["pred"]["diff_over_seed_std_B"]))
        print("  linear L1 A/B %.5f/%.5f (diff %.2g, %.1f pooled std)"
              % (r["linear_l1"]["A"]["mean"], r["linear_l1"]["B"]["mean"],
                 r["linear_l1"]["mean_diff"], r["linear_l1"]["diff_over_pooled_std"]))
        for cn in ("g", "b"):
            x = r["grad_gb"][cn]
            print("  grad %s: A %.3g±%.2g  B %.3g±%.2g  diff %.2g (%.1f pooled std)"
                  % (cn, x["A_mean"], x["A_std"], x["B_mean"], x["B_std"],
                     x["diff"], x["diff_over_pooled_std"]))


if __name__ == "__main__":
    main()
