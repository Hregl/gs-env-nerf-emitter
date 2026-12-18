"""§5.12 reuse verification for old §5.11 formal A/S/N/J/JC records.

Checks old protocol/hash provenance, verifies fresh 4-frame seed-1 dual-host
replays (pure direct process for A/S/J; mixed process for N/JC) against old
raw/den and official metrics, confirms J direct fast entry equals the old
captured entry, then copies verified old JSON/NPZ byte-identically into
results/head_shared_512/eval.
"""
import argparse, hashlib, json, os, shutil, sys
import cv2
import numpy as np

ROOT = r"D:/projPaperNew"
NEW = ROOT + "/results/head_shared_512"
OLD = ROOT + "/results/head_partition_511/eval"
OLD59 = ROOT + "/results/head_direction_59/eval"
PURE_REPRO = NEW + "/repro512_pure"
MIX_REPRO = NEW + "/repro512_mixed"
DATA = ROOT + "/third_party/nerf-emitter-main/data/instant-ngp/head_in_staircase_v2_rotated"
TAGS = ["A256", "S256", "N256", "J256", "JC256"]
FRAMES = ["0004", "0104", "0116", "0128"]
SEED = 1
MET = ["psnr", "ssim", "lpips", "mape", "fg_srgb_psnr", "fg_srgb_mae",
       "fg_srgb_psnr_raw"]
A_SHA = "83de9c91d70ed1a4590ae1653ea216425f1b790ce7e10b8c7c7cc1b42d2c9163"
JKEY = "6b498afb5eaae0c8411f0a3b12bc5bad2449e9863ea86480a16dc44b82bc7887"
SKEY = "851f4e90b909dee1b173ffd6c7d9d203df157f7bb3143aedc54d2e29ab0222cf"
MIX_ALIAS = {"gs": {"A"}, "dirS": {"S"}, "full": {"N"},
             "dirJ": {"J"}, "JC": {"JC"}, "A": {"A"}, "S": {"S"},
             "N": {"N"}, "J": {"J"}}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rel_l1(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    den = np.abs(b).sum()
    return float(np.abs(a - b).sum() / den) if den > 0 else None


def mix_compatible(oldmix, newmix, base):
    return (oldmix == newmix) or (base in MIX_ALIAS.get(oldmix, set()) and newmix == base)


def cfg_diff_ok(old, new, base):
    keys = ["light", "mode", "spp", "spp_per_batch", "filter",
            "primal_spp_mult", "power_of_two", "denoise", "eval_use_mask",
            "light_sha256"]
    diffs = {k: [old.get(k), new.get(k)] for k in keys if old.get(k) != new.get(k)}
    om, nm = old.get("mix"), new.get("mix")
    if not mix_compatible(om, nm, base):
        diffs["mix"] = [om, nm]
    return len(diffs) == 0, diffs, {"old_mix": om, "new_mix": nm}


def replay_path(host, tag):
    base = tag[:-3]
    sub = PURE_REPRO if base in ("A", "S", "J") else MIX_REPRO
    return os.path.join(sub, f"{host}_{tag}.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-copy", action="store_true")
    args = ap.parse_args()
    plan = json.load(open(NEW + "/plan512.json", encoding="utf-8"))
    rep = {"old_dir": OLD, "old59_dir": OLD59, "new_dir": NEW,
           "pure_repro": PURE_REPRO, "mixed_repro": MIX_REPRO,
           "protocol": {}, "assets": {}, "reproductions": {}, "copied": {},
           "checks": {}}
    for k in ("light_A", "table57", "light_J", "coeff59", "calib59",
              "gs_checkpoint", "nerf_checkpoint", "gs_eval_config",
              "nerf_eval_config"):
        pth = plan["inputs"][k]["path"]
        got = sha256(ROOT + "/" + pth)
        ok = got == plan["inputs"][k]["sha256"]
        rep["assets"][k] = {"path": pth, "sha256": got, "ok": bool(ok)}
        if not ok:
            raise SystemExit("asset changed " + k)
    # old protocol/hash checks
    for h in ("gs", "nerf"):
        for t in TAGS:
            jp = os.path.join(OLD, f"{h}_{t}.json")
            zp = os.path.join(OLD, f"{h}_{t}_lin.npz")
            old = json.load(open(jp, encoding="utf-8"))
            npz = np.load(zp)
            keys = [f"{f}_{s}_{kind}" for f in FRAMES
                    for s in (1, 1001) for kind in ("raw", "den")]
            # full 16-frame key check too
            allkeys = [f"{f}_{s}_{kind}" for f in plan["protocol"]["frames"]
                       for s in (1, 1001) for kind in ("raw", "den")]
            missing = [k for k in allkeys if k not in npz.files]
            prot_ok = (
                old.get("host") == h and old.get("light") == t and
                old.get("mode") == "eval" and old.get("spp") == 256 and
                old.get("spp_per_batch") == 64 and old.get("filter") == "box" and
                old.get("primal_spp_mult") == 1 and old.get("power_of_two") is False and
                old.get("denoise") == "optix_plain_no_gbuffer" and
                old.get("eval_use_mask") is True and old.get("seeds") == [1, 1001] and
                old.get("light_sha256") == A_SHA and len(old.get("frames", {})) == 16 and
                old.get("direction_model") is None if t in ("A256", "N256") else
                (old.get("host") == h and old.get("light") == t and
                 old.get("mode") == "eval" and old.get("spp") == 256 and
                 old.get("spp_per_batch") == 64 and old.get("filter") == "box" and
                 old.get("primal_spp_mult") == 1 and old.get("power_of_two") is False and
                 old.get("denoise") == "optix_plain_no_gbuffer" and
                 old.get("eval_use_mask") is True and old.get("seeds") == [1, 1001] and
                 old.get("light_sha256") == A_SHA and len(old.get("frames", {})) == 16 and
                 isinstance(old.get("direction_model"), dict) and
                 old["direction_model"].get("kind") == ("S" if t == "S256" else "J") and
                 old["direction_model"].get("key") == (SKEY if t == "S256" else JKEY)))
            prot_ok = bool(prot_ok and not missing)
            prov = None
            if t in ("A256", "S256", "N256", "J256"):
                p59j = os.path.join(OLD59, f"{h}_{t}.json")
                p59z = os.path.join(OLD59, f"{h}_{t}_lin.npz")
                prov = {"direction59_json_sha256": sha256(p59j),
                        "direction59_npz_sha256": sha256(p59z),
                        "identical_to_direction59": bool(
                            sha256(jp) == sha256(p59j) and sha256(zp) == sha256(p59z))}
            rec = {"json_sha256": sha256(jp), "npz_sha256": sha256(zp),
                   "protocol_ok": prot_ok, "npz_keys": len(npz.files),
                   "missing_keys": missing[:4], "provenance": prov}
            rep["protocol"][f"{h}_{t}"] = rec
            rep["checks"][f"protocol_{h}_{t}"] = bool(
                prot_ok and (prov is None or prov["identical_to_direction59"]))
            if not rep["checks"][f"protocol_{h}_{t}"]:
                raise SystemExit(f"old protocol/provenance failed {h} {t}")

    # mask loader (training masks; independent of host import)
    def mask_for(stem):
        m = cv2.imread(os.path.join(DATA, "masks", stem + ".png"),
                       cv2.IMREAD_GRAYSCALE)
        if m.shape[:2] != (512, 512):
            m = cv2.resize(m, (512, 512), interpolation=cv2.INTER_AREA)
        return m > 127

    for h in ("gs", "nerf"):
        for t in TAGS:
            base = t[:-3]
            rp = replay_path(h, t)
            if not os.path.exists(rp):
                raise SystemExit("missing replay " + rp)
            new = json.load(open(rp, encoding="utf-8"))
            old = json.load(open(os.path.join(OLD, f"{h}_{t}.json"), encoding="utf-8"))
            okcfg, diffs, mixinfo = cfg_diff_ok(old, new, base)
            newz = np.load(rp[:-5] + "_lin.npz")
            oldz = np.load(os.path.join(OLD, f"{h}_{t}_lin.npz"))
            rec = {"config_ok": bool(okcfg), "config_diffs": diffs,
                   "mix_alias": mixinfo, "frames": {},
                   "raw_rel_l1_full_max": 0.0, "raw_rel_l1_fg_max": 0.0,
                   "den_rel_l1_full_max": 0.0, "den_rel_l1_fg_max": 0.0,
                   "psnr_diff_max_db": 0.0, "lpips_diff_max": 0.0,
                   "metric_diff_max": 0.0, "new_protocol_sha16": new.get("protocol_sha16"),
                   "old_protocol_sha16": old.get("protocol_sha16"),
                   "new_pure_direct": new.get("pure_direct"),
                   "new_direction_kind": (new.get("direction_model") or {}).get("kind"),
                   "new_direction_key": (new.get("direction_model") or {}).get("key"),
                   "new_nerf_queries": {}}
            expected_kind = {"A256": None, "N256": None, "S256": "S",
                             "J256": "J", "JC256": "J"}[t]
            expected_key = {"A256": None, "N256": None, "S256": SKEY,
                            "J256": JKEY, "JC256": JKEY}[t]
            cfg_ok2 = (rec["new_direction_kind"] == expected_kind and
                       rec["new_direction_key"] == expected_key)
            if base in ("A", "S", "J"):
                cfg_ok2 = cfg_ok2 and bool(new.get("pure_direct")) and True
            for stem in FRAMES:
                kraw = f"{stem}_{SEED}_raw"
                kden = f"{stem}_{SEED}_den"
                ra = new["frames"][stem]["seeds"][str(SEED)]
                oa = old["frames"][stem]["seeds"][str(SEED)]
                mdiff = {k: abs(float(ra[k]) - float(oa[k])) for k in MET}
                rec["metric_diff_max"] = max(rec["metric_diff_max"], max(mdiff.values()))
                rec["psnr_diff_max_db"] = max(rec["psnr_diff_max_db"], mdiff["psnr"])
                rec["lpips_diff_max"] = max(rec["lpips_diff_max"], mdiff["lpips"])
                rec["new_nerf_queries"][stem] = int(ra.get("nerf_queries", 0))
                if base in ("A", "S", "J") and int(ra.get("nerf_queries", 0)) != 0:
                    cfg_ok2 = False
                if not (kraw in newz.files and kraw in oldz.files):
                    raise SystemExit("missing npz key " + kraw)
                if newz[kraw].shape != oldz[kraw].shape:
                    raise SystemExit("npz shape mismatch")
                fr = {
                    "raw_rel_l1_full": rel_l1(newz[kraw], oldz[kraw]),
                    "den_rel_l1_full": rel_l1(newz[kden], oldz[kden]),
                    "raw_maxabs_full": float(np.abs(
                        newz[kraw].astype(np.float64) - oldz[kraw].astype(np.float64)).max()),
                    "den_maxabs_full": float(np.abs(
                        newz[kden].astype(np.float64) - oldz[kden].astype(np.float64)).max()),
                    "metric_diff": mdiff,
                }
                m = mask_for(stem)
                fr["raw_rel_l1_fg"] = rel_l1(newz[kraw][m], oldz[kraw][m])
                fr["den_rel_l1_fg"] = rel_l1(newz[kden][m], oldz[kden][m])
                for k in ("raw_rel_l1_full", "raw_rel_l1_fg", "den_rel_l1_full",
                          "den_rel_l1_fg"):
                    rec[k + "_max"] = max(rec[k + "_max"], fr[k])
                rec["frames"][stem] = fr
            rec["config_ok"] = bool(rec["config_ok"] and cfg_ok2)
            gates = {
                "config_ok": bool(rec["config_ok"]),
                "raw_full_le_1e4": bool(rec["raw_rel_l1_full_max"] <= 1e-4),
                "raw_fg_le_1e4": bool(rec["raw_rel_l1_fg_max"] <= 1e-4),
                "den_full_le_1e4": bool(rec["den_rel_l1_full_max"] <= 1e-4),
                "den_fg_le_1e4": bool(rec["den_rel_l1_fg_max"] <= 1e-4),
                "psnr_diff_le_0p001": bool(rec["psnr_diff_max_db"] <= 0.001),
                "lpips_diff_le_1e5": bool(rec["lpips_diff_max"] <= 1e-5),
            }
            rec["gates"] = gates
            if t == "J256":
                rec["direct_fast_vs_old_capture_entry"] = {
                    "new_pure_direct": bool(new.get("pure_direct")),
                    "old_direction_model_key": (old.get("direction_model") or {}).get("key"),
                    "new_direction_model_key": rec["new_direction_key"],
                    "note": "new pure direct J fast process (no mix hook) vs old §5.11 J capture entry",
                    "same_within_gates": bool(all(gates.values())),
                }
                gates["direct_fast_eq_old_capture"] = bool(all(gates.values()))
            rep["reproductions"][f"{h}_{t}"] = rec
            rep["checks"][f"repro_{h}_{t}"] = bool(all(gates.values()))
            print(f"[reuse512] repro {h} {t} rawF {rec['raw_rel_l1_full_max']:.2e} "
                  f"rawFG {rec['raw_rel_l1_fg_max']:.2e} "
                  f"denF {rec['den_rel_l1_full_max']:.2e} "
                  f"psnr {rec['psnr_diff_max_db']:.2e} "
                  f"lpips {rec['lpips_diff_max']:.2e} ok {all(gates.values())}",
                  flush=True)
    all_ok = bool(all(rep["checks"].values()))
    if all_ok and not args.no_copy:
        os.makedirs(NEW + "/eval", exist_ok=True)
        for h in ("gs", "nerf"):
            for t in TAGS:
                for suf in (".json", "_lin.npz"):
                    src = os.path.join(OLD, f"{h}_{t}{suf}")
                    dst = os.path.join(NEW + "/eval", f"{h}_{t}{suf}")
                    if not os.path.exists(dst):
                        shutil.copy2(src, dst)
                    if sha256(src) != sha256(dst):
                        raise SystemExit("copy hash mismatch " + dst)
                    rep["copied"][dst] = sha256(dst)
    rep["all_ok"] = all_ok
    with open(NEW + "/reuse512.json", "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=1)
    print("[reuse512] all_ok", all_ok, "checks", rep["checks"], flush=True)


if __name__ == "__main__":
    main()
