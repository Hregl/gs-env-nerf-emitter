"""§2.46: compare the gradient of the loss on the *averaged prediction* with
the average of the per-seed loss gradients.

    g_per_seed_loss(K) = mean_{s=1..K} grad_rho l(p_s, o)
    g_avg_pred(K)      = grad_rho l(mean_{s=1..K} p_s, o)

g_per_seed_loss comes from the existing per-seed full gradients
(results/seed_sweep/s{0..15}/step{0,1}); g_avg_pred from the K-average
differentiable renders (results/avg_pred_k{K}/step{0,1}).
The averaged-prediction tail fraction uses the same first-K seeds.

Writes results/avg_pred_grad_comparison.json.
"""
import json
import os

import numpy as np

ROOT = r"D:/projPaperNew/results"
KA = "diffuse-bsdf.reflectance.volume.data"
KS = "SamplingIntegrator.sdf.data"
BAND = 0.02
SEEDS = list(range(16))


def grad_mean(path):
    g = np.load(os.path.join(path, KA.replace('.', '_') + '_grad.npy'))[..., :3]
    sdf = np.load(os.path.join(ROOT, "pair_init_nerf",
                               "SamplingIntegrator_sdf_data.npy"))[..., 0]
    band = np.abs(sdf) < BAND
    return [float(g[..., c][band].mean()) for c in range(3)]


def seed_grads(step):
    out = []
    for off in range(16):
        out.append(grad_mean(os.path.join(ROOT, "seed_sweep", f"s{off}",
                                          f"step{step}")))
    return out


def avg_pred_tail(step, K):
    preds, obss, masks, names = [], [], [], None
    for off in range(K):
        d = os.path.join(ROOT, "seed_sweep", f"s{off}", f"step{step}")
        files = sorted(f for f in os.listdir(d) if f.endswith("_pred.npy"))
        if names is None:
            names = files
        P, O, M = [], [], []
        for f in files:
            b = f[:-len("_pred.npy")]
            P.append(np.load(os.path.join(d, b + "_pred.npy"))[..., :3])
            O.append(np.load(os.path.join(d, b + "_obs.npy"))[..., :3])
            M.append(np.load(os.path.join(d, b + "_mask.npy")) > 0.5)
        preds.append(P); obss.append(O); masks.append(M)
    masks = masks[0]
    res = {}
    for c, cn in ((1, "g"), (2, "b")):
        sel = []
        for i in range(len(names)):
            p = np.mean([preds[s][i] for s in range(K)], axis=0)[..., c]
            o = obss[0][i][..., c][masks[i]]
            sel.append(p[masks[i]] < 0.5 * o)
        res[cn] = float(np.concatenate(sel).mean())
    return res


def main():
    out = {"batches": {}}
    for step, tag in ((0, "batch0"), (1, "batch1")):
        sg = seed_grads(step)
        row = {}
        for K in (1, 4, 16):
            g_avg = grad_mean(os.path.join(ROOT, f"avg_pred_k{K}", f"step{step}"))
            g_seed = np.mean(np.asarray(sg[:K]), axis=0).tolist()
            tail = avg_pred_tail(step, K)
            row[f"K{K}"] = {
                "avg_pred_tail_g": tail["g"], "avg_pred_tail_b": tail["b"],
                "g_avg_pred_g": g_avg[1], "g_avg_pred_b": g_avg[2],
                "g_per_seed_loss_g": g_seed[1], "g_per_seed_loss_b": g_seed[2],
                "ratio_g": (g_avg[1] / g_seed[1]) if abs(g_seed[1]) > 1e-30 else None,
                "ratio_b": (g_avg[2] / g_seed[2]) if abs(g_seed[2]) > 1e-30 else None,
            }
        out["batches"][tag] = row
    json.dump(out, open(os.path.join(ROOT, "avg_pred_grad_comparison.json"), "w"),
              indent=2)
    for tag, row in out["batches"].items():
        print(tag)
        for K in ("K1", "K4", "K16"):
            r = row[K]
            print(f"  {K}: tail G/B {r['avg_pred_tail_g']:.3f}/{r['avg_pred_tail_b']:.3f} | "
                  f"g_avg G/B {r['g_avg_pred_g']:+.2e}/{r['g_avg_pred_b']:+.2e} | "
                  f"g_seed G/B {r['g_per_seed_loss_g']:+.2e}/{r['g_per_seed_loss_b']:+.2e} | "
                  f"ratio {r['ratio_g']:.2f}/{r['ratio_b']:.2f}")


if __name__ == "__main__":
    main()
