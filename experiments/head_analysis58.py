"""§5.8 summary: per-frame V/C/M by spp, decision tables, peak memory.

Reads the six eval JSONs + raw npz per host and scores58.json (produced by
score58.py).  Writes results/head_sampling_58/summary58.json and prints the
two host tables and the decision outcomes.
"""
import json
import os

import numpy as np

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2

ROOT = r"D:/projPaperNew"
EV = ROOT + "/results/head_sampling_58/eval"
OUT = ROOT + "/results/head_sampling_58"
DATA = ROOT + "/third_party/nerf-emitter-main/data/instant-ngp/head_in_staircase_v2_rotated"
FRAMES = "0004 0016 0028 0041 0054 0066 0078 0091 0104 0116 0128 0141 0154 0166 0178 0191".split()
TAGS = ["A256", "O256", "A1024", "O1024", "A4096", "N256"]
SEEDS = ["1", "1001"]
LIT = set("0016 0041 0054 0078 0091 0116 0128 0178".split())


def gt_mask(f):
    obs = cv2.imread(os.path.join(DATA, "images", f + ".exr"),
                     cv2.IMREAD_UNCHANGED)[..., :3]
    obs = obs[..., ::-1].astype(np.float64)
    m = cv2.imread(os.path.join(DATA, "masks", f + ".png"),
                   cv2.IMREAD_GRAYSCALE) > 127
    return obs, m


def two_seed(a, b, t, m):
    r = a[m] - t[m]
    s = b[m] - t[m]
    v = float(np.mean((r - s) ** 2) * 0.5)
    c = float(np.mean(r * s))
    M = float(0.5 * np.mean(r * r + s * s))
    return M, c, v


def vcm(host):
    out = {}
    for tag in TAGS:
        z = np.load(os.path.join(EV, f"{host}_{tag}_lin.npz"))
        f = {}
        for stem in FRAMES:
            obs, m = gt_mask(stem)
            a = z[f"{stem}_1_raw"].astype(np.float64)
            b = z[f"{stem}_1001_raw"].astype(np.float64)
            M, C, V = two_seed(a, b, obs, m)
            f[stem] = dict(M=M, C=C, V=V)
        Ms = np.array([f[s]["M"] for s in FRAMES])
        Vs = np.array([f[s]["V"] for s in FRAMES])
        Cs = np.array([f[s]["C"] for s in FRAMES])
        out[tag] = {"frames": f, "sum_V_over_M": float(Vs.sum() / Ms.sum()),
                    "mean_V_over_M": float(np.mean(Vs / Ms)),
                    "median_V_over_M": float(np.median(Vs / Ms)),
                    "sum_M": float(Ms.sum()), "sum_C": float(Cs.sum()),
                    "sum_V": float(Vs.sum())}
    # V drop with the A256 denominator
    for b, s in (("A256", "A1024"), ("O256", "O1024")):
        dv = []
        for stem in FRAMES:
            dv.append(out[b]["frames"][stem]["V"] - out[s]["frames"][stem]["V"])
        out[f"Vdrop_{b}"] = {"abs": np.sum(dv),
                             "norm_M_A256_per_frame": float(np.mean(
                                 [x / out["A256"]["frames"][f]["M"]
                                  for x, f in zip(dv, FRAMES)])),
                             "per_frame": dv}
    # V(1024)/V(256)
    for b, s in (("A256", "A1024"), ("O256", "O1024")):
        rr = [out[s]["frames"][f]["V"] / out[b]["frames"][f]["V"]
              for f in FRAMES]
        out[f"Vratio_{s}"] = {"mean": float(np.mean(rr)),
                              "median": float(np.median(rr)),
                              "q25": float(np.percentile(rr, 25)),
                              "q75": float(np.percentile(rr, 75)),
                              "min": float(np.min(rr)), "max": float(np.max(rr)),
                              "per_frame": rr}
    # fixed A256 denominator: mean_f[(M_A-M_X)/M_A] = C part + V part
    dec = {}
    for tag in TAGS:
        dm_ = []
        dc_ = []
        dv_ = []
        for f in FRAMES:
            MA = out["A256"]["frames"][f]["M"]
            dm_.append((MA - out[tag]["frames"][f]["M"]) / MA)
            dc_.append((out["A256"]["frames"][f]["C"]
                        - out[tag]["frames"][f]["C"]) / MA)
            dv_.append((out["A256"]["frames"][f]["V"]
                        - out[tag]["frames"][f]["V"]) / MA)
        dec[tag] = {"mean_drop_M": float(np.mean(dm_)),
                    "mean_drop_C": float(np.mean(dc_)),
                    "mean_drop_V": float(np.mean(dv_)),
                    "closure_max_abs": float(np.max(np.abs(
                        np.array(dm_) - np.array(dc_) - np.array(dv_))))}
    out["A_denominator"] = dec
    return out


def main():
    scores = json.load(open(os.path.join(OUT, "scores58.json")))
    rep = {"modes": {}, "decisions": {}, "scores": scores}
    for host in ("gs", "nerf"):
        v = vcm(host)
        rep["modes"][host] = v
    print("=" * 78)
    print("TABLE 1  per-mode quality / time / memory (mean over 16 frames x 2 seeds)")
    print("=" * 78)
    for host in ("gs", "nerf"):
        s = scores[host]
        print(f"\n[{host}]")
        print(f"{'mode':6s} {'PSNR':>8s} {'fgPSNR':>8s} {'fgMAE':>8s} "
              f"{'SSIM':>7s} {'LPIPS':>7s} {'wall_s':>8s} {'med':>6s} "
              f"{'p90':>6s} {'peakMiB':>7s}")
        for tag in TAGS:
            a = s["absolute_mean"][tag]
            t = s["times_s"][tag]
            peaks = [json.load(open(os.path.join(EV, f"{host}_{tag}.json")))
                     ["frames"][f]["seeds"][sd].get("peak_mib", 0)
                     for f in FRAMES for sd in SEEDS]
            print(f"{tag:6s} {a['psnr']:8.4f} {a['fg_srgb_psnr']:8.4f} "
                  f"{a['fg_srgb_mae']:8.5f} {a['ssim']:7.4f} {a['lpips']:7.4f} "
                  f"{t['mean']:8.2f} {t['median']:6.2f} {t['p90']:6.2f} "
                  f"{max(peaks):7d}")
        v = rep["modes"][host]
        print(f"  A V/M sum {v['A256']['sum_V_over_M']*100:.3f}% "
              f"mean {v['A256']['mean_V_over_M']*100:.2f}%  "
              f"O V/M sum {v['O256']['sum_V_over_M']*100:.3f}% "
              f"mean {v['O256']['mean_V_over_M']*100:.2f}%")
        print(f"  V1024/V256 A {v['Vratio_A1024']['mean']:.3f} "
              f"(median {v['Vratio_A1024']['median']:.3f})  "
              f"O {v['Vratio_O1024']['mean']:.3f} "
              f"(median {v['Vratio_O1024']['median']:.3f})")
        print("  fixed-A256 denominator mean drop M/C/V %:")
        for tag in TAGS:
            d = v["A_denominator"][tag]
            print(f"    {tag:6s} M {d['mean_drop_M']*100:+7.2f}  "
                  f"C {d['mean_drop_C']*100:+7.2f}  "
                  f"V {d['mean_drop_V']*100:+7.2f}  "
                  f"closure {d['closure_max_abs']:.1e}")
    print()
    print("=" * 78)
    print("TABLE 2  G256, G1024, D, A4096-N256")
    print("=" * 78)
    for host in ("gs", "nerf"):
        s = scores[host]
        g256 = s["O256-A256"]
        g1024 = s["O1024-A1024"]
        gap = s["gap_shrink"]
        a4n = s["A4096-N256"]
        a2n = s["A256-N256"]
        print(f"\n[{host}]")
        print(f"  G256  {g256['mean']['psnr']:+.4f} dB  CI {ci(g256)}  "
              f"seeds {r2(g256['seed_db'])}  groups {r2(g256['group_db'])}")
        print(f"  G1024 {g1024['mean']['psnr']:+.4f} dB  CI {ci(g1024)}  "
              f"seeds {r2(g1024['seed_db'])}  groups {r2(g1024['group_db'])}")
        print(f"  D     {gap['mean']['psnr']:+.4f} dB  CI {ci(gap)}  "
              f"seeds {r2(gap['seed_db'])}  shrink {s['shrink_fraction']}")
        print(f"  A4096-N256 {a4n['mean']['psnr']:+.4f} dB  CI {ci(a4n)}  "
              f"seeds {r2(a4n['seed_db'])}  groups {r2(a4n['group_db'])}  "
              f"MAE {a4n['mean']['fg_srgb_mae']:+.5f}  "
              f"LPIPS {a4n['mean']['lpips']:+.5f}  "
              f"SSIM {a4n['mean']['ssim']:+.5f}")
        print(f"  A256-N256  {a2n['mean']['psnr']:+.4f} dB  CI {ci(a2n)}")
        worst = sorted(zip(FRAMES, a4n["frame_db"].values()),
                       key=lambda x: x[1])[:3]
        print("  worst frames " + ", ".join(f"{f} {d:+.2f}" for f, d in worst))
        print(f"  time N256/A4096 {s['N256_over_A_time']['A4096']:.2f}x  "
              f"N256/A256 {s['N256_over_A_time']['A256']:.2f}x")
        # decisions
        d_ok = (gap["mean"]["psnr"] >= 0.20 and gap["ci_db"][0] > 0
                and all(x > 0 for x in gap["seed_db"]))
        v = rep["modes"][host]
        v_ok = (v["Vdrop_A256"]["norm_M_A256_per_frame"]
                > v["Vdrop_O256"]["norm_M_A256_per_frame"])
        g_ok = (g1024["mean"]["psnr"] >= 0.20 and g1024["ci_db"][0] > 0
                and all(x > 0 for x in g1024["seed_db"])
                and sum(1 for x in g1024["group_db"] if x > 0) >= 3)
        d2_ok = (a4n["mean"]["psnr"] >= 0.20 and a4n["ci_db"][0] > 0
                 and all(x > 0 for x in a4n["seed_db"])
                 and all(x >= -0.10 for x in a4n["group_db"])
                 and a4n["mean"]["fg_srgb_mae"] < 0
                 and a4n["mean"]["lpips"] <= 0
                 and s["N256_over_A_time"]["A4096"] >= 1.5)
        rep["decisions"][host] = {
            "D_ge_0.20": bool(gap["mean"]["psnr"] >= 0.20),
            "D_ci_lower_gt0": bool(gap["ci_db"][0] > 0),
            "D_seeds_same_positive": bool(all(x > 0 for x in gap["seed_db"])),
            "A_V_drop_exceeds_O": bool(v_ok),
            "decision1_sampling_effect": bool(d_ok and v_ok),
            "shrink_fraction": s["shrink_fraction"],
            "G1024_ge_0.20": bool(g1024["mean"]["psnr"] >= 0.20),
            "G1024_residual_stable": bool(g_ok),
            "A4096_minus_N256_ge_0.20": bool(a4n["mean"]["psnr"] >= 0.20),
            "A4096_ci_lower_gt0": bool(a4n["ci_db"][0] > 0),
            "A4096_seeds_positive": bool(all(x > 0 for x in a4n["seed_db"])),
            "A4096_groups_ok": bool(all(x >= -0.10 for x in a4n["group_db"])),
            "fg_MAE_down": bool(a4n["mean"]["fg_srgb_mae"] < 0),
            "LPIPS_not_up": bool(a4n["mean"]["lpips"] <= 0),
            "speedup_ge_1.5": bool(s["N256_over_A_time"]["A4096"] >= 1.5),
            "decision2_gs_faster_better": bool(d2_ok),
        }
    rep["decision2_both_hosts"] = bool(
        rep["decisions"]["gs"]["decision2_gs_faster_better"]
        and rep["decisions"]["nerf"]["decision2_gs_faster_better"])
    rep["decision1_both_hosts"] = bool(
        rep["decisions"]["gs"]["decision1_sampling_effect"]
        and rep["decisions"]["nerf"]["decision1_sampling_effect"])
    print()
    print("=" * 78)
    print("DECISIONS")
    for host in ("gs", "nerf"):
        print(f"[{host}]", json.dumps(rep["decisions"][host], indent=None))
    print("decision1 both hosts:", rep["decision1_both_hosts"])
    print("decision2 both hosts:", rep["decision2_both_hosts"])
    json.dump(rep, open(os.path.join(OUT, "summary58.json"), "w"), indent=1)
    print("wrote summary58.json")


def ci(d):
    return f"[{d['ci_db'][0]:+.3f},{d['ci_db'][1]:+.3f}]"


def r2(a):
    return "[" + ",".join(f"{x:+.2f}" for x in a) + "]"


if __name__ == "__main__":
    main()
