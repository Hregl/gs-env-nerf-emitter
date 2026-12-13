"""§4.64 analysis: lamp-face vs rest shares of the NeRF-light gain."""
import json, os, sys
import numpy as np

OUT = r"D:/projPaperNew/results/head_mixed_light_64"
NOLAMP = ["0004", "0028", "0066", "0104", "0141", "0154", "0166", "0191"]
LAMP = ["0016", "0041", "0054", "0078", "0091", "0116", "0128", "0178"]
MODES = ["base", "full", "lamp_nerf", "rest_nerf"]


def group(stems):
    return stems


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    tags = {"gs_object": "gs64", "nerf_object": "nerf64"}
    if mode in ("all", "additivity"):
        res_add = {}
        for obj, tag in tags.items():
            f = os.path.join(OUT, f"linear_{tag}.npz")
            if not os.path.exists(f):
                print("missing", f); continue
            d = np.load(f)
            need = [f"{m}_s{s}" for m in MODES for s in (1, 2)]
            if not all(k in d for k in need):
                print("linear npz incomplete", f, list(d.keys())); continue
            resid = (d["lamp_nerf_s1"] + d["rest_nerf_s1"]) - (d["base_s1"] + d["full_s1"])
            n = lambda m: float(np.sqrt(np.mean(((d[f"{m}_s1"] - d[f"{m}_s2"]) / np.sqrt(2)) ** 2)))
            nb, nf, nl, nr = n("base"), n("full"), n("lamp_nerf"), n("rest_nerf")
            scale = float(np.sqrt(nb ** 2 + nf ** 2 + nl ** 2 + nr ** 2))
            res_add[obj] = {"resid_rms": float(np.sqrt(np.mean(resid ** 2))),
                            "noise_rms": scale, "ratio": float(np.sqrt(np.mean(resid ** 2)) / max(scale, 1e-12)),
                            "per_mode_seed_noise": {"base": nb, "full": nf, "lamp_nerf": nl, "rest_nerf": nr},
                            "n_px": int(resid.size)}
            print(obj, json.dumps(res_add[obj]))
        json.dump(res_add, open(os.path.join(OUT, "additivity.json"), "w"), indent=2)
        if mode == "additivity":
            return
    out = {"rows": {}}
    for obj, tag in tags.items():
        R = json.load(open(os.path.join(OUT, f"{tag}.json")))
        frames = sorted(R["frames"])
        row = {"seeds": {}, "lamp_frac": {}}
        for s in ("1", "2"):
            g = {}
            for name, stems in (("all", frames), ("lamp8", LAMP), ("nolamp8", NOLAMP)):
                ps = {m: float(np.mean([R["frames"][x]["modes"][m]["seeds"][s]["fg_psnr"] for x in stems])) for m in MODES}
                ss = {m: float(np.mean([R["frames"][x]["modes"][m]["seeds"][s]["fg_sse_linear"] for x in stems])) for m in MODES}
                d_full = ss["base"] - ss["full"]
                d_a = ss["base"] - ss["lamp_nerf"]
                d_b = ss["base"] - ss["rest_nerf"]
                denom = d_full if abs(d_full) > 1e-18 else 1e-18
                rec = {"psnr": ps, "sse": ss, "dA": d_a, "dB": d_b, "d_full": d_full,
                       "s_A": d_a / denom, "s_B": d_b / denom,
                       "r_A": (ps["lamp_nerf"] - ps["base"]) / (ps["full"] - ps["base"]) if ps["full"] != ps["base"] else None,
                       "r_B": (ps["rest_nerf"] - ps["base"]) / (ps["full"] - ps["base"]) if ps["full"] != ps["base"] else None}
                g[name] = rec
            row["seeds"][s] = g
        row["lamp_frac"] = {x: R["frames"][x]["modes"]["lamp_nerf"]["lamp_frac"] for x in frames}
        out["rows"][obj] = row
        print("row", obj)
        for s in ("1", "2"):
            for name in ("all", "lamp8", "nolamp8"):
                r = row["seeds"][s][name]
                print(" seed %s %-8s PSNR base/full/A/B %.2f/%.2f/%.2f/%.2f  s_A %+.3f s_B %+.3f  r_A %+.3f r_B %+.3f" % (
                    s, name, r["psnr"]["base"], r["psnr"]["full"], r["psnr"]["lamp_nerf"], r["psnr"]["rest_nerf"],
                    r["s_A"], r["s_B"], r["r_A"] if r["r_A"] is not None else float("nan"),
                    r["r_B"] if r["r_B"] is not None else float("nan")))
    # decision
    def sm(obj, name, key):
        return float(np.mean([out["rows"][obj]["seeds"][s][name][key] for s in ("1", "2")]))
    d = {}
    for obj in tags:
        d[obj] = {"s_A_all": sm(obj, "all", "s_A"), "s_B_all": sm(obj, "all", "s_B"),
                  "s_A_nolamp": sm(obj, "nolamp8", "s_A"), "s_B_nolamp": sm(obj, "nolamp8", "s_B"),
                  "s_A_lamp": sm(obj, "lamp8", "s_A"), "s_B_lamp": sm(obj, "lamp8", "s_B")}
    a_ok = all(d[o]["s_A_all"] >= 0.5 and d[o]["s_A_nolamp"] >= 0.5 for o in d)
    b_ok = all(d[o]["s_B_all"] >= 0.5 and d[o]["s_B_nolamp"] >= 0.5 for o in d)
    mixed = (any(d[o]["s_A_all"] >= 0.5 for o in d) and any(d[o]["s_B_all"] >= 0.5 for o in d)
             and not (a_ok or b_ok))
    cat = ("lamp_face_main" if a_ok and not b_ok else
           "rest_main" if b_ok and not a_ok else
           "object_dependent" if mixed else "ambiguous_or_shared")
    out["decision"] = {"per_object": d, "lamp_face_main": bool(a_ok), "rest_main": bool(b_ok),
                       "object_dependent": bool(mixed), "category": cat}
    print("decision", json.dumps(out["decision"]))
    json.dump(out, open(os.path.join(OUT, "analysis.json"), "w"), indent=2)
    print("wrote analysis")


if __name__ == "__main__":
    main()
