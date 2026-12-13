"""§4.63 analysis: light-entry identity and the 2x2 forward comparison."""
import json, os, sys
import numpy as np

OUT = r"D:/projPaperNew/results/head_light_swap_63"
NOLAMP = ["0004", "0028", "0066", "0104", "0141", "0154", "0166", "0191"]
LAMP = ["0016", "0041", "0054", "0078", "0091", "0116", "0128", "0178"]


def probe_identity(a, b):
    da = np.load(os.path.join(OUT, f"probe_{a}.npz"))["radiance"]
    db = np.load(os.path.join(OUT, f"probe_{b}.npz"))["radiance"]
    m = np.isfinite(da) & np.isfinite(db)
    denom = np.abs(da) + np.abs(db) + 1e-12
    rel = np.abs(da - db)[m] / denom[m]
    return {"pair": [a, b], "n": int(m.sum()),
            "max_abs": float(np.abs(da - db)[m].max()),
            "max_rel": float(rel.max()), "mean_rel": float(rel.mean())}


def paired(tag_a, tag_b):
    """Foreground PSNR of b minus a, per seed, per frame (Gaussian-light row)."""
    A = json.load(open(os.path.join(OUT, f"{tag_a}.json")))
    B = json.load(open(os.path.join(OUT, f"{tag_b}.json")))
    out = {}
    stems = sorted(A["frames"])
    for s in ("1", "2"):
        d = {st: B["frames"][st]["seeds"][s]["fg_psnr"] - A["frames"][st]["seeds"][s]["fg_psnr"] for st in stems}
        out[s] = {"per_frame": d,
                  "mean": float(np.mean(list(d.values()))),
                  "lamp8": float(np.mean([d[x] for x in LAMP])),
                  "nolamp8": float(np.mean([d[x] for x in NOLAMP])),
                  "wins": int(sum(1 for v in d.values() if v > 0)), "n": len(d)}
    return out


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "probe"
    if mode == "probe":
        res = {"gs_light": probe_identity("gs_gs", "nerf_gs"),
               "nerf_light": probe_identity("gs_nerf", "nerf_nerf")}
        for k, v in res.items():
            print(k, json.dumps(v))
        json.dump(res, open(os.path.join(OUT, "probe_identity.json"), "w"), indent=2)
        return
    # renders
    res = {"rows": {}}
    # row GS object: A=gs_gs, B=gs_nerf ; row NeRF object: A=nerf_gs, B=nerf_nerf
    res["rows"]["gs_object"] = paired("gs_gs", "gs_nerf")
    res["rows"]["nerf_object"] = paired("nerf_gs", "nerf_nerf")
    for row, r in res["rows"].items():
        print("row", row)
        for s in ("1", "2"):
            print("  seed %s  Delta(NeRF light - GS light) all %+.4f  lamp8 %+.4f  nolamp8 %+.4f  frames better %d/%d" % (
                s, r[s]["mean"], r[s]["lamp8"], r[s]["nolamp8"], r[s]["wins"], r[s]["n"]))
            print("    per-frame", {k: round(v, 3) for k, v in sorted(r[s]["per_frame"].items())})
    # native pairs
    for tag in ("gs_gs", "nerf_nerf"):
        A = json.load(open(os.path.join(OUT, f"{tag}.json")))
        print("native", tag, json.dumps(A["aggregate"]))
    # decision
    ds = {}
    for row in ("gs_object", "nerf_object"):
        r = res["rows"][row]
        ds[row] = {"mean_seed1": r["1"]["mean"], "mean_seed2": r["2"]["mean"],
                   "seedmean": float(np.mean([r["1"]["mean"], r["2"]["mean"]])),
                   "signs_agree": bool(np.sign(r["1"]["mean"]) == np.sign(r["2"]["mean"])),
                   "nolamp_ok_seed1": r["1"]["nolamp8"] >= 0, "nolamp_ok_seed2": r["2"]["nolamp8"] >= 0}
    dg = ds["gs_object"]["seedmean"]; dn = ds["nerf_object"]["seedmean"]
    both_ne = (dg >= 0.10 and dn >= 0.10 and ds["gs_object"]["signs_agree"] and ds["nerf_object"]["signs_agree"]
               and all(ds[r][f"nolamp_ok_seed{s}"] for r in ds for s in (1, 2)))
    own = (dg <= -0.10 and dn >= 0.10
           and ds["gs_object"]["signs_agree"] and ds["nerf_object"]["signs_agree"])
    res["decision"] = {"rows": ds, "both_prefer_nerf_light": bool(both_ne),
                       "each_prefers_own_light": bool(own),
                       "category": ("both_prefer_nerf_light" if both_ne else
                                    "each_prefers_own_light" if own else "small_or_mixed")}
    print("decision", json.dumps(res["decision"]))
    json.dump(res, open(os.path.join(OUT, "analysis.json"), "w"), indent=2)
    print("wrote analysis")


if __name__ == "__main__":
    main()
