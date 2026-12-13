"""§4.55 analysis: near-lamp vs shell contributions to the foreground error change."""
import json, os
import numpy as np

OUT = r"D:/projPaperNew/results/teapot_fg_decomp_55"
NOLAMP = ["0016", "0041", "0054", "0091", "0141"]
LAMP = ["0004", "0028", "0066"]


def load(tag, stem):
    return np.load(os.path.join(OUT, f"{tag}_{stem}.npz"))


def lum(a):
    return a.mean(-1)


def stats(a, b, gt):
    d = a - b
    elem = {
        "n": int(len(d)),
        "d_mean": float(d.mean()), "d_abs_mean": float(np.abs(d).mean()),
        "d_rms": float(np.sqrt((d * d).mean())),
        "corr": float(np.corrcoef(d, a - gt)[0, 1]) if len(d) > 2 else None,
    }
    return elem


def main():
    rep = {}
    all_d = {"near": [], "shell": [], "pred": [], "render": [], "obs": [], "frame": []}
    for stem in NOLAMP + LAMP:
        o = load("original", stem); c = load("candidate", stem)
        assert len(o["obs"]) == len(c["obs"]) and np.array_equal(o["xs"], c["xs"])
        gt = lum(o["obs"])
        near_d = lum(c["pred_near"] - o["pred_near"])
        shell_d = lum(c["pred_shell"] - o["pred_shell"])
        pred_d = lum(c["pred"] - o["pred"])
        rend_d = lum(c["render"] - o["render"])
        err_d = pred_d  # GT is common
        # closure of the direct near+shell change against the full render change
        closure = {
            "corr_pred_render": float(np.corrcoef(pred_d, rend_d)[0, 1]),
            "slope_pred_render": float((pred_d * rend_d).sum() / max((rend_d * rend_d).sum(), 1e-12)),
            "rms_pred_render": float(np.sqrt(((pred_d - rend_d) ** 2).mean())),
            "rms_render": float(np.sqrt((rend_d * rend_d).mean())),
            "sum_closure": float(np.abs(pred_d - (near_d + shell_d)).max()),
        }
        # attribution of the error change
        attribution = {
            "err_d_mean": float(err_d.mean()),
            "near_d_mean": float(near_d.mean()), "shell_d_mean": float(shell_d.mean()),
            "near_abs_mean": float(np.abs(near_d).mean()),
            "shell_abs_mean": float(np.abs(shell_d).mean()),
            "corr_err_near": float(np.corrcoef(err_d, near_d)[0, 1]),
            "corr_err_shell": float(np.corrcoef(err_d, shell_d)[0, 1]),
            "cov_near": float(np.cov(err_d, near_d)[0, 1]),
            "cov_shell": float(np.cov(err_d, shell_d)[0, 1]),
        }
        # which term moves the prediction away from GT per pixel (sign agreement)
        attribution["sign_agree_near"] = float(np.mean(np.sign(err_d) == np.sign(near_d)))
        attribution["sign_agree_shell"] = float(np.mean(np.sign(err_d) == np.sign(shell_d)))
        rep[stem] = {"closure": closure, "attribution": attribution,
                     "group": "nolamp" if stem in NOLAMP else "lamp"}
        all_d["near"].append(near_d); all_d["shell"].append(shell_d)
        all_d["pred"].append(pred_d); all_d["render"].append(rend_d)
        all_d["obs"].append(gt); all_d["frame"].append(stem)
        print(stem, "err_d", round(err_d.mean(), 5),
              "near", round(near_d.mean(), 5), "shell", round(shell_d.mean(), 5),
              "corr err/near %.2f err/shell %.2f" % (attribution["corr_err_near"], attribution["corr_err_shell"]),
              "closure corr %.2f slope %.2f" % (closure["corr_pred_render"], closure["slope_pred_render"]),
              flush=True)
    # grouped means over pixels
    groups = {}
    for gname, stems in (("nolamp", NOLAMP), ("lamp", LAMP), ("all", NOLAMP + LAMP)):
        idx = [i for i, f in enumerate(all_d["frame"]) if f in stems]
        near = np.concatenate([all_d["near"][i] for i in idx])
        shell = np.concatenate([all_d["shell"][i] for i in idx])
        pred = np.concatenate([all_d["pred"][i] for i in idx])
        rend = np.concatenate([all_d["render"][i] for i in idx])
        groups[gname] = {
            "n_px": int(len(pred)),
            "err_d_mean": float(pred.mean()),
            "near_d_mean": float(near.mean()), "shell_d_mean": float(shell.mean()),
            "near_abs_mean": float(np.abs(near).mean()),
            "shell_abs_mean": float(np.abs(shell).mean()),
            "corr_err_near": float(np.corrcoef(pred, near)[0, 1]),
            "corr_err_shell": float(np.corrcoef(pred, shell)[0, 1]),
            "cov_near": float(np.cov(pred, near)[0, 1]),
            "cov_shell": float(np.cov(pred, shell)[0, 1]),
            "closure_corr": float(np.corrcoef(pred, rend)[0, 1]),
            "closure_slope": float((pred * rend).sum() / max((rend * rend).sum(), 1e-12)),
            "rms_pred": float(np.sqrt((pred * pred).mean())),
            "rms_render": float(np.sqrt((rend * rend).mean())),
            "sign_agree_near": float(np.mean(np.sign(pred) == np.sign(near))),
            "sign_agree_shell": float(np.mean(np.sign(pred) == np.sign(shell))),
        }
        print(gname, json.dumps({k: (round(v, 5) if isinstance(v, float) else v)
                                 for k, v in groups[gname].items()}), flush=True)
    rep["groups"] = groups
    json.dump(rep, open(os.path.join(OUT, "analysis.json"), "w"), indent=2)
    print("wrote analysis")


if __name__ == "__main__":
    main()
