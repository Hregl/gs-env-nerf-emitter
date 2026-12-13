"""§4.58 analysis: the 51-Gaussian near-direction candidate vs the original rule."""
import json, os
import numpy as np
import torch

FWD = r"D:/projPaperNew/results/teapot_bounded_forward_54"
DEC = r"D:/projPaperNew/results/teapot_fg_decomp_55"
DIR = r"D:/projPaperNew/results/teapot_near_direction_58"
NOLAMP = ["0016", "0041", "0054", "0091", "0141"]
LAMP = ["0004", "0028", "0066"]
C0 = 0.28209479177387814


def main():
    o = json.load(open(os.path.join(FWD, "original.json")))
    n = json.load(open(os.path.join(FWD, "neardir.json")))
    out = {}
    for tag, r in (("original", o), ("neardir", n)):
        a = r["aggregate"]; f = r["frames"]
        out[tag] = {"core": a["core_ratio_mean"], "ring": a["ring_ratio_mean"],
                    "fg_valid": a["fg_psnr_mean"], "fg_all": a["fg_psnr_all"],
                    "mae_valid": a["fg_mae_mean"], "mae_all": a["fg_mae_all"]}
        d = {s: f[s]["fg_psnr"] - o["frames"][s]["fg_psnr"] for s in f}
        out[tag]["d_fg"] = d
        out[tag]["d_mean"] = float(np.mean(list(d.values())))
        out[tag]["d_nolamp5"] = float(np.mean([d[s] for s in NOLAMP]))
        out[tag]["d_lamp3"] = float(np.mean([d[s] for s in LAMP]))
        out[tag]["fg_nolamp5"] = float(np.mean([f[s]["fg_psnr"] for s in NOLAMP]))
        out[tag]["fg_lamp11"] = float(np.mean([f[s]["fg_psnr"] for s in f if s not in NOLAMP]))
        print(tag, "core %.3f ring %.3f fg_valid %.3f fg_all %.3f mae_valid %.5f mae_all %.5f" % (
            a["core_ratio_mean"], a["ring_ratio_mean"], a["fg_psnr_mean"], a["fg_psnr_all"],
            a["fg_mae_mean"], a["fg_mae_all"]))
        print("   vs original: mean %+.3f nolamp5 %+.3f lamp3 %+.3f" % (
            out[tag]["d_mean"], out[tag]["d_nolamp5"], out[tag]["d_lamp3"]), flush=True)
    print("neardir per-frame", {s: round(v, 3) for s, v in out["neardir"]["d_fg"].items()})
    # near multipliers
    ck = torch.load(os.path.join(DIR, "teapot_light_neardir.pt"), map_location="cpu", weights_only=False)
    m = ck["meta"].get("multipliers")
    if m is not None:
        m = np.array(m)
        out["multipliers"] = {"n": len(m), "min": float(m.min()), "max": float(m.max()),
                              "abs_mean": float(np.abs(m - 1).mean()),
                              "n_up": int((m > 1).sum()), "n_down": int((m < 1).sum())}
        print("multipliers", out["multipliers"])
    # linear errors on the 8-frame subset
    print("linear render error vs GT (8-frame subset)")
    for stems, name in ((NOLAMP, "nolamp5"), (LAMP, "lamp3"), (NOLAMP + LAMP, "all8")):
        for tag in ("original", "neardir"):
            ss = 0.0; sa = 0.0; npx = 0
            for s in stems:
                d = np.load(os.path.join(DEC, f"{tag}_{s}.npz"))
                e = d["render"] - d["obs"]
                ss += float((e * e).mean(-1).sum()); sa += float(np.abs(e).mean(-1).sum()); npx += len(e)
            out.setdefault("mse_" + name, {})[tag] = ss / npx
            out.setdefault("mae_" + name, {})[tag] = sa / npx
        print(name, "MSE", {k: round(v, 6) for k, v in out["mse_" + name].items()},
              "MAE", {k: round(v, 6) for k, v in out["mae_" + name].items()}, flush=True)
    # decision
    rows = out
    both = (rows["neardir"]["fg_nolamp5"] >= rows["original"]["fg_nolamp5"] and
            rows["neardir"]["fg_lamp11"] >= rows["original"]["fg_lamp11"])
    ring_ok = rows["neardir"]["ring"] <= rows["original"]["ring"] + 0.05
    out["decision"] = {"both_groups_hold": bool(both), "ring_ok": bool(ring_ok),
                       "fg_valid_delta": rows["neardir"]["fg_valid"] - rows["original"]["fg_valid"],
                       "fg_all_delta": rows["neardir"]["fg_all"] - rows["original"]["fg_all"]}
    print("decision", out["decision"])
    json.dump(out, open(os.path.join(DIR, "analysis.json"), "w"), indent=2)
    print("wrote analysis")


if __name__ == "__main__":
    main()
