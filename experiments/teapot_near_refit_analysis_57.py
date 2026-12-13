"""§4.57 analysis: original vs direct shell swap vs frozen-shell near refit."""
import json, os
import numpy as np

FWD = r"D:/projPaperNew/results/teapot_bounded_forward_54"
DEC = r"D:/projPaperNew/results/teapot_fg_decomp_55"
LIGHT = r"D:/projPaperNew/results/teapot_bounded_light_54"
NOLAMP = ["0016", "0041", "0054", "0091", "0141"]
LAMP = ["0004", "0028", "0066"]


def fwd(tag):
    return json.load(open(os.path.join(FWD, f"{tag}.json")))


def main():
    tags = {"original": "original", "swap": "shellswap", "nearrefit": "nearrefit"}
    rows = {k: fwd(v) for k, v in tags.items()}
    out = {}
    base_frames = rows["original"]["frames"]
    print("forward rows")
    for k, r in rows.items():
        a = r["aggregate"]
        f = r["frames"]
        nl = [f[s]["fg_psnr"] for s in NOLAMP]
        lm = [f[s]["fg_psnr"] for s in LAMP]
        d = {s: f[s]["fg_psnr"] - base_frames[s]["fg_psnr"] for s in f}
        out[k] = {"core": a["core_ratio_mean"], "ring": a["ring_ratio_mean"],
                  "fg_valid": a["fg_psnr_mean"], "fg_all": a["fg_psnr_all"],
                  "mae_valid": a["fg_mae_mean"], "mae_all": a["fg_mae_all"],
                  "fg_nolamp5": float(np.mean(nl)), "fg_lamp3": float(np.mean(lm)),
                  "d_fg_mean": float(np.mean(list(d.values()))),
                  "d_fg_nolamp5": float(np.mean([d[s] for s in NOLAMP])),
                  "d_fg_lamp3": float(np.mean([d[s] for s in LAMP])),
                  "d_fg": d}
        print(k, "core %.3f ring %.3f fg_valid %.3f fg_all %.3f mae_valid %.5f mae_all %.5f" % (
            a["core_ratio_mean"], a["ring_ratio_mean"], a["fg_psnr_mean"], a["fg_psnr_all"],
            a["fg_mae_mean"], a["fg_mae_all"]))
        print("   d vs original: mean %+.3f nolamp5 %+.3f lamp3 %+.3f" % (
            out[k]["d_fg_mean"], out[k]["d_fg_nolamp5"], out[k]["d_fg_lamp3"]), flush=True)
    # near emission stats
    import torch
    C0 = 0.28209479177387814
    def e_near(tag):
        ck = torch.load(os.path.join(LIGHT, f"teapot_light_{tag}.pt"), map_location="cpu", weights_only=False)
        n = int(ck["meta"]["n_shell"])
        e = torch.clamp(0.5 + C0 * ck["sh"][n:, 0, :], min=0)
        return e
    ec = e_near("bounded"); er = e_near("nearrefit")
    out["near_emission"] = {"candidate_mean": float(ec.mean()), "refit_mean": float(er.mean()),
                            "candidate_max": float(ec.max()), "refit_max": float(er.max()),
                            "mean_abs_diff": float((er - ec).abs().mean()),
                            "max_abs_diff": float((er - ec).abs().max())}
    print("near emission", out["near_emission"])
    # per-pixel linear MSE vs GT (8 frames)
    print("linear render MSE vs GT (8-frame subset)")
    for group, stems in (("nolamp5", NOLAMP), ("lamp3", LAMP), ("all8", NOLAMP + LAMP)):
        errs = {}
        for tag in ("original", "candidate", "shellswap", "nearrefit"):
            ss = 0.0; n = 0
            for s in stems:
                d = np.load(os.path.join(DEC, f"{tag}_{s}.npz"))
                e = ((d["render"] - d["obs"]) ** 2).mean(-1)
                ss += float(e.sum()); n += len(e)
            errs[tag] = ss / n
        out["mse_" + group] = errs
        print(group, {k: round(v, 6) for k, v in errs.items()},
              "refit-orig", round(errs["nearrefit"] - errs["original"], 6),
              "refit-swap", round(errs["nearrefit"] - errs["shellswap"], 6), flush=True)
    # build walls
    orig_meta = torch.load(os.path.join(LIGHT, "teapot_light_original.pt"), map_location="cpu", weights_only=False)["meta"]
    ref_meta = torch.load(os.path.join(LIGHT, "teapot_light_nearrefit.pt"), map_location="cpu", weights_only=False)["meta"]
    out["build_wall"] = {"original_shell_s": orig_meta.get("build_wall_s"),
                         "near_refit_s": ref_meta.get("build_wall_s"),
                         "two_stage_total_s": (orig_meta.get("build_wall_s") or 0) + (ref_meta.get("build_wall_s") or 0)}
    print("build wall", out["build_wall"])
    json.dump(out, open(r"D:/projPaperNew/results/teapot_nearrefit_analysis.json", "w"), indent=2)
    print("wrote analysis")


if __name__ == "__main__":
    main()
