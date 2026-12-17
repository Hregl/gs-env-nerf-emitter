"""§5.10 baseline reuse verification.

Verifies old §5.9 A/O/N/D/S/J records (protocol, assets, direction keys, stored
images, scores) against fresh reproductions on the four verification frames
(0004,0104,0128,0166) seed 1 in repro_baseline/ (raw rel L1 <= 1e-4, official
PSNR diff <= 0.001 dB, LPIPS diff <= 1e-5) and fresh same-caliber pure timing
runs (pure A and Q in clean processes; fresh N timing from the four frames).
Copies verified old files byte-identically into results/head_coverage_510/eval.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys

import numpy as np

ROOT = r"D:/projPaperNew"
sys.path.insert(0, ROOT + "/Head_5_9/Head_5_9")
sys.path.insert(0, ROOT + "/experiments")
import audit59
import head_light59 as HL

OLD = ROOT + "/results/head_direction_59/eval"
NEW = ROOT + "/results/head_coverage_510"
REPRO = NEW + "/repro_baseline"
TIMING = NEW + "/timing510"
TAGS = ["A256", "O256", "N256", "D256", "S256", "J256"]
FRAMES = ["0004", "0104", "0128", "0166"]
SEED = 1


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rel_l1(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    den = np.abs(b).sum()
    return float(np.abs(a - b).sum() / den) if den > 0 else None


MIX_ALIAS = {"gs": "A", "mix57": "O", "full": "N", "dirD": "D",
             "dirS": "S", "dirJ": "J", "mix": "M"}


def cfg_diff_ok(old, new):
    keys = ["light", "mode", "spp", "spp_per_batch", "filter",
            "primal_spp_mult", "power_of_two", "denoise", "eval_use_mask",
            "light_sha256"]
    diffs = {k: [old.get(k), new.get(k)] for k in keys if old.get(k) != new.get(k)}
    om, nm = old.get("mix"), new.get("mix")
    mix_ok = (MIX_ALIAS.get(om, om) == MIX_ALIAS.get(nm, nm)) or om == nm
    if not mix_ok:
        diffs["mix"] = [om, nm]
    return len(diffs) == 0 and mix_ok, diffs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-copy", action="store_true")
    args = ap.parse_args()
    rep = {"old_dir": OLD, "new_dir": NEW, "protocol": {}, "assets": {},
           "reproductions": {}, "timing": {}, "copied": {}, "checks": {}}
    plan = json.load(open(NEW + "/plan510.json"))
    lock59 = json.load(open(ROOT + "/results/head_direction_59/lights.lock.json"))
    # asset hashes unchanged
    for k in ("light_A", "table57", "gs_checkpoint", "nerf_checkpoint",
              "gs_eval_config", "nerf_eval_config"):
        p = plan["inputs"][k]["path"]
        got = sha256(os.path.join(ROOT, p))
        ok = got == plan["inputs"][k]["sha256"]
        rep["assets"][k] = {"path": p, "sha256": got, "ok": bool(ok)}
        if not ok:
            raise SystemExit("asset changed " + k)
    # old protocol and image presence
    for h in ("gs", "nerf"):
        for t in TAGS:
            jp = os.path.join(OLD, f"{h}_{t}.json")
            old = audit59.read(jp)
            npz = np.load(os.path.join(OLD, f"{h}_{t}_lin.npz"))
            keys = [f"{f}_{s}_{kind}" for f in audit59.FRAMES for s in (1, 1001)
                    for kind in ("raw", "den")]
            missing = [k for k in keys if k not in npz.files]
            prot_ok = (old.get("host") == h and old.get("light") == t and
                       old.get("mode") == "eval" and old.get("spp") == 256 and
                       old.get("spp_per_batch") == 64 and old.get("filter") == "box" and
                       old.get("primal_spp_mult") == 1 and old.get("power_of_two") is False and
                       old.get("denoise") == "optix_plain_no_gbuffer" and
                       old.get("eval_use_mask") is True and
                       old.get("seeds") == [1, 1001] and
                       old.get("light_sha256") == HL.LIGHT_SHA and
                       len(old.get("frames", {})) == 16)
            dkey_ok = True
            if t in ("D256", "S256", "J256"):
                kind = t[0]
                want = lock59["lights"][kind]["coeff_key"]
                for f, rec in old["frames"].items():
                    for s in ("1", "1001"):
                        got = rec["seeds"][s].get("stats", {}).get("shell_dir_key")
                        if got != want:
                            dkey_ok = False
            rep["protocol"][f"{h}_{t}"] = {
                "json_sha256": sha256(jp),
                "npz_sha256": sha256(os.path.join(OLD, f"{h}_{t}_lin.npz")),
                "protocol_ok": bool(prot_ok), "npz_keys": len(npz.files),
                "npz_missing": missing[:4], "direction_key_ok": bool(dkey_ok),
                "old_source": ("§5.9/§5.8" if t in ("A256", "O256", "N256") else "§5.9"),
            }
            if not prot_ok or missing or not dkey_ok:
                raise SystemExit(f"old protocol gate failed {h} {t}")
    # reproductions
    for h in ("gs", "nerf"):
        for t in TAGS:
            rp = os.path.join(REPRO, f"{h}_{t}.json")
            if not os.path.exists(rp):
                raise SystemExit("missing reproduction " + rp)
            new = audit59.read(rp)
            old = audit59.read(os.path.join(OLD, f"{h}_{t}.json"))
            okcfg, diffs = cfg_diff_ok(old, new)
            oldz = np.load(os.path.join(OLD, f"{h}_{t}_lin.npz"))
            newz = np.load(os.path.join(REPRO, f"{h}_{t}_lin.npz"))
            rec = {"config_ok": bool(okcfg), "config_diffs": diffs, "frames": {},
                   "raw_rel_l1_max": 0.0, "den_rel_l1_max": 0.0,
                   "psnr_diff_max_db": 0.0, "lpips_diff_max": 0.0,
                   "metric_diff_max": 0.0}
            for stem in FRAMES:
                kraw = f"{stem}_{SEED}_raw"
                kden = f"{stem}_{SEED}_den"
                ra = new["frames"][stem]["seeds"][str(SEED)]
                oa = old["frames"][stem]["seeds"][str(SEED)]
                mdiff = {k: abs(float(ra[k]) - float(oa[k])) for k in audit59.MET}
                rec["metric_diff_max"] = max(rec["metric_diff_max"], max(mdiff.values()))
                rec["psnr_diff_max_db"] = max(rec["psnr_diff_max_db"], mdiff["psnr"])
                rec["lpips_diff_max"] = max(rec["lpips_diff_max"], mdiff["lpips"])
                if kraw in newz.files and kraw in oldz.files:
                    rl = rel_l1(newz[kraw], oldz[kraw])
                    dl = rel_l1(newz[kden], oldz[kden])
                    rec["raw_rel_l1_max"] = max(rec["raw_rel_l1_max"], rl)
                    rec["den_rel_l1_max"] = max(rec["den_rel_l1_max"], dl)
                    rec["frames"][stem] = {"raw_rel_l1": rl, "den_rel_l1": dl,
                                           "raw_maxabs": float(np.abs(
                                               newz[kraw].astype(np.float64) -
                                               oldz[kraw].astype(np.float64)).max()),
                                           "metric_diff": mdiff}
                else:
                    rec["frames"][stem] = {"missing_npz_key": True}
            gates = {
                "config_ok": bool(okcfg),
                "raw_rel_l1_le_1e4": bool(rec["raw_rel_l1_max"] <= 1e-4),
                "psnr_diff_le_0p001": bool(rec["psnr_diff_max_db"] <= 0.001),
                "lpips_diff_le_1e5": bool(rec["lpips_diff_max"] <= 1e-5),
            }
            rec["gates"] = gates
            rep["reproductions"][f"{h}_{t}"] = rec
            rep["checks"][f"repro_{h}_{t}"] = bool(all(gates.values()))
            print(f"[reuse510] repro {h} {t}: raw {rec['raw_rel_l1_max']:.2e} "
                  f"psnr {rec['psnr_diff_max_db']:.2e} lpips {rec['lpips_diff_max']:.2e} "
                  f"ok {all(gates.values())}", flush=True)
    # copy verified old files into eval/ (byte identical)
    all_ok = all(rep["checks"].values())
    if all_ok and not args.no_copy:
        os.makedirs(NEW + "/eval", exist_ok=True)
        for h in ("gs", "nerf"):
            for t in TAGS:
                for suf in (".json", "_lin.npz"):
                    src = os.path.join(OLD, f"{h}_{t}{suf}")
                    dst = os.path.join(NEW, "eval", f"{h}_{t}{suf}")
                    if not os.path.exists(dst):
                        shutil.copy2(src, dst)
                    if sha256(src) != sha256(dst):
                        raise SystemExit(f"copy hash mismatch {dst}")
                    rep["copied"][dst] = sha256(dst)
    # fresh timing runs
    def read_timing_dir(d, h, t):
        p = os.path.join(d, f"{h}_{t}.json")
        if not os.path.exists(p):
            return None
        j = audit59.read(p)
        wall, hot, pf, pm = [], [], [], []
        for f, rec in j["frames"].items():
            for s, it in rec["seeds"].items():
                wall.append(float(it["wall_s"]))
                hot.append(float(it.get("hot_total_s", it["wall_s"])))
                if "peak_full_mib" in it:
                    pf.append(float(it["peak_full_mib"]))
                pm.append(float(it.get("peak_mib", 0.0)))
        return {"n": len(wall), "wall_mean_s": float(np.mean(wall)),
                "wall_sum_s": float(np.sum(wall)),
                "hot_total_mean_s": float(np.mean(hot)),
                "peak_mib_mean": float(np.mean(pm)),
                "peak_full_mib_mean": float(np.mean(pf)) if pf else None,
                "peak_full_mib_max": float(np.max(pf)) if pf else None,
                "frames": sorted(j["frames"].keys())}
    for h in ("gs", "nerf"):
        ia = read_timing_dir(os.path.join(TIMING, f"pureA_{h}"), h, "A256")
        iq = read_timing_dir(os.path.join(TIMING, f"pureQ_{h}"), h, "Q256")
        inew = read_timing_dir(REPRO, h, "N256")
        rep["timing"][h] = {"pure_A": ia, "pure_Q": iq, "repro_N": inew}
        if ia and iq and inew:
            rep["timing"][h]["ratios"] = {
                "Q_wall_over_A": iq["wall_mean_s"] / ia["wall_mean_s"],
                "Q_hot_over_A": iq["hot_total_mean_s"] / ia["hot_total_mean_s"],
                "N_wall_over_Q": inew["wall_mean_s"] / iq["wall_mean_s"],
                "N_hot_over_Q": inew["hot_total_mean_s"] / iq["hot_total_mean_s"],
            }
        # old timing reference
        oa = read_timing_dir(OLD, h, "A256")
        on = read_timing_dir(OLD, h, "N256")
        oj = read_timing_dir(OLD, h, "J256")
        rep["timing"][h]["old"] = {"A256": oa, "N256": on, "J256": oj}
    with open(NEW + "/reuse510.json", "w") as fh:
        json.dump(rep, fh, indent=1)
    print("[reuse510] all_ok", all_ok, "checks", rep["checks"], flush=True)


if __name__ == "__main__":
    main()
