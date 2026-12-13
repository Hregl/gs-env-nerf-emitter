"""§2.53: NeRF control vs GS arm at u24 / u48 under the same protocol.

Reads:
  results/nerf_ctrl_eval/{u24,u48}/            held-out renders (NeRF light)
  results/nerf_ctrl_eval/{u24,u48}_{env}/metric.json
  results/nerf_ctrl_eval/{u24,u48}_{env}/perimage.json   (PAIR_EVAL_DUMP)
  results/k24_eval/{k16_u24,l1lin_u48}/        GS held-out renders (GS light)
  results/k24_eval/{k16_u24,l1lin_u48}_{env}/metric.json
  results/nerf_vs_gs/{gs_u24,gs_u48}_{env}_perimage.json (re-run with the dump)

Reports per arm/state: mean relight per env/mean, held-out fg, gain vs the
22.50 init, gap to the 23.50 bar; and the per-frame paired GS - NeRF
distribution at u48 (and u24).
"""
import glob
import json
import os

import cv2
import numpy as np

ROOT = r"D:/projPaperNew/results"
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/head_in_staircase_v2_rotated"
ENVS = ("ballroom", "cathedral_prerotate", "lythwood")
INIT = 22.50
BAR = 23.50


def heldout(tag_dir):
    ps = []
    for f in sorted(glob.glob(os.path.join(tag_dir, "*.exr"))):
        n = os.path.basename(f)
        a = cv2.imread(f, cv2.IMREAD_UNCHANGED)
        b = cv2.imread(os.path.join(DATA, "images", n), cv2.IMREAD_UNCHANGED)
        m = cv2.imread(os.path.join(DATA, "masks", n.replace(".exr", ".png")),
                       cv2.IMREAD_UNCHANGED)
        if a is None or b is None or m is None:
            continue
        a = a[..., ::-1].astype(np.float64)
        b = b[..., ::-1].astype(np.float64)
        m = cv2.resize(m[..., 0], (64, 64), interpolation=cv2.INTER_NEAREST) > 128
        a = cv2.resize(a, (64, 64), interpolation=cv2.INTER_AREA)
        b = cv2.resize(b, (64, 64), interpolation=cv2.INTER_AREA)
        ta = a / (1 + a); tb = b / (1 + b)
        if m.any():
            ps.append(10 * np.log10(1 / max(float(((ta[m] - tb[m]) ** 2).mean()), 1e-12)))
    return float(np.mean(ps)), float(np.std(ps) / np.sqrt(len(ps)))


def relight(prefix):
    out = {}
    for e in ENVS:
        p = os.path.join(ROOT, f"{prefix}_{e}", "metric.json")
        r = json.load(open(p))["results"]
        out[e] = r["psnr"]
    out["mean"] = float(np.mean([out[e] for e in ENVS]))
    return out


def perimage(path):
    return {int(x["image_idx"]): float(x["psnr"]) for x in json.load(open(path))}


def paired(a_prefix, b_prefix, label):
    res = {}
    all_d = []
    for e in ENVS:
        pa = os.path.join(ROOT, a_prefix + "_" + e + "_perimage.json")
        pb = os.path.join(ROOT, b_prefix + "_" + e + "_perimage.json")
        if not (os.path.exists(pa) and os.path.exists(pb)):
            continue
        A, B = perimage(pa), perimage(pb)
        keys = sorted(set(A) & set(B))
        d = np.array([A[k] - B[k] for k in keys])
        all_d.extend(d.tolist())
        res[e] = {"n": len(d), "mean": float(d.mean()), "std": float(d.std()),
                  "min": float(d.min()), "max": float(d.max()),
                  "frac_positive": float((d > 0).mean())}
    if all_d:
        d = np.array(all_d)
        res["all"] = {"n": len(d), "mean": float(d.mean()),
                      "std": float(d.std()), "frac_positive": float((d > 0).mean())}
    return {label: res}


def main():
    out = {}
    # states: (relight prefix, held-out dir)
    states = {
        "nerf_u24": ("nerf_ctrl_eval/u24", ROOT + "/nerf_ctrl_eval/u24"),
        "nerf_u48": ("nerf_ctrl_eval/u48", ROOT + "/nerf_ctrl_eval/u48"),
        "gs_u24": ("k24_eval/k16_u24", ROOT + "/k24_eval/k16_u24"),
        "gs_u48": ("k24_eval/l1lin_u48", ROOT + "/k24_eval/l1lin_u48"),
    }
    for name, (rp, hd) in states.items():
        if not os.path.isdir(hd):
            print("missing", name)
            continue
        rel = relight(rp)
        h, hse = heldout(hd)
        out[name] = {"relight": rel, "heldout_fg": h, "heldout_se": hse,
                     "gain_vs_init": rel["mean"] - INIT,
                     "gap_to_bar": rel["mean"] - BAR}
    out["paired"] = {}
    out["paired"].update(paired("nerf_vs_gs/gs_u24", "nerf_vs_gs/nerf_u24", "gs_minus_nerf_u24"))
    out["paired"].update(paired("nerf_vs_gs/gs_u48", "nerf_vs_gs/nerf_u48", "gs_minus_nerf_u48"))
    json.dump(out, open(os.path.join(ROOT, "nerf_vs_gs.json"), "w"), indent=2)
    for name in ("nerf_u24", "gs_u24", "nerf_u48", "gs_u48"):
        if name in out:
            r = out[name]
            print(f"{name}: relight {np.round([r['relight'][e] for e in ENVS],2)} "
                  f"mean {r['relight']['mean']:.2f} (gain {r['gain_vs_init']:+.2f}, "
                  f"bar {r['gap_to_bar']:+.2f}) heldout {r['heldout_fg']:.2f}")
    for k, v in out["paired"].items():
        if "all" in v:
            a = v["all"]
            print(f"{k}: mean {a['mean']:+.2f} std {a['std']:.2f} n={a['n']} "
                  f"frac GS>NeRF {a['frac_positive']:.2f}")


if __name__ == "__main__":
    main()
