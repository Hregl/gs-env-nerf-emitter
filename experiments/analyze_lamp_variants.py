"""§2.62: fixed-target forward comparison of the near-lamp variants A/B/C.

Reads the PAIR_GRAD_DIAG dumps of results/lamp_variants/{A,B,C}_s{0,1}/step{0,1}
(the u48 target, lr=1e-12, steps 0/1 = the earlier batch-0/1 camera sets).
For each variant and step: foreground linear error, pred/obs, G/B severe
under-estimate fraction, and the cross-seed spread.  Also reads the centre
stats of results/lamp_variants_center.json and the compact C's fine-grid
stats for the lamp-integral check.

Writes results/lamp_variants_summary.json.
"""
import json
import os

import numpy as np

ROOT = r"D:/projPaperNew/results"
VARIANTS = ("A", "B", "C", "F")
SEEDS = (0, 1)
STEPS = {0: "batch0", 1: "batch1"}


def load(var, seed, step, masks=None):
    d = os.path.join(ROOT, "lamp_variants", f"{var}_s{seed}", f"step{step}")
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
    return pred, obs, [f.split("_")[1] for f in files], masks


def stats(pred, obs):
    out = {"n": int(len(pred)),
           "linear_mae": float(np.abs(pred - obs).mean()),
           "pred_over_obs": [float(pred[:, c].mean() / max(obs[:, c].mean(), 1e-12))
                             for c in range(3)]}
    for c, cn in ((1, "g"), (2, "b")):
        out[f"tail_frac_{cn}"] = float((pred[:, c] < 0.5 * obs[:, c]).mean())
    return out


def main():
    out = {"variants": {}}
    for step, bname in STEPS.items():
        ref_masks = None
        rows = {}
        for v in VARIANTS:
            per_seed = []
            for s in SEEDS:
                pred, obs, cams, masks = load(v, s, step, ref_masks)
                if ref_masks is None:
                    ref_masks = masks
                per_seed.append(stats(pred, obs))
            rows[v] = {"per_seed": per_seed,
                       "mean_linear_mae": float(np.mean([x["linear_mae"] for x in per_seed])),
                       "seed_spread_mae": float(abs(per_seed[0]["linear_mae"] - per_seed[1]["linear_mae"])),
                       "mean_tail_g": float(np.mean([x["tail_frac_g"] for x in per_seed])),
                       "mean_tail_b": float(np.mean([x["tail_frac_b"] for x in per_seed]))}
        out["variants"][bname] = {"cameras": cams, "variants": rows}
    out["center"] = json.load(open(os.path.join(ROOT, "lamp_variants_center.json")))
    # expected lamp-core shading rays for the compact C (order of magnitude)
    q = json.load(open(os.path.join(ROOT, "gs_query_reconcile.json")))
    rays = 192000
    out["core_hit_estimate"] = {"core_solid_angle_sr": out["center"]["ref_fullres"].get("n") and None}
    try:
        fine = np.load(os.path.join(ROOT, "lamp_C_fine_grid.npz"))
        core = fine["core"]
        dw = fine["dw"]
        omega = float(dw[core].sum())
        out["core_hit_estimate"] = {"core_solid_angle_sr": omega,
                                    "expected_shading_rays_per_192k": omega / (2 * np.pi) * rays}
    except Exception:
        pass
    json.dump(out, open(os.path.join(ROOT, "lamp_variants_summary.json"), "w"), indent=2)
    for bname, r in out["variants"].items():
        print(bname, "cameras", r["cameras"])
        for v, x in r["variants"].items():
            print(f"  {v}: lin MAE {x['mean_linear_mae']:.4f} (seed spread {x['seed_spread_mae']:.4f}) "
                  f"pred/obs {np.round([np.mean([s['pred_over_obs'][c] for s in x['per_seed']]) for c in range(3)], 3)} "
                  f"tail G/B {x['mean_tail_g']:.3f}/{x['mean_tail_b']:.3f}")
    print("core hit estimate", out.get("core_hit_estimate"))


if __name__ == "__main__":
    main()
