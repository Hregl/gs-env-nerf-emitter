"""§5.11 reuse verification for old A/S/N/J/JE/JC/JEC records.

Verifies old §5.10/§5.9 eval protocol, assets and hashes, fresh replays of J,
JE, JC, JEC on frames 0004/0104/0116/0128 seed 1 in repro_baseline (raw/den
full and foreground rel L1 <=1e-4, PSNR diff <=0.001 dB, LPIPS diff <=1e-5),
checks A/S/N old protocol/hash provenance, then copies verified old JSON/npz
byte-identically into results/head_partition_511/eval.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys

import cv2
import numpy as np

ROOT = r"D:/projPaperNew"
NEW = ROOT + "/results/head_partition_511"
OLD = ROOT + "/results/head_coverage_510/eval"
OLD59 = ROOT + "/results/head_direction_59/eval"
REPRO = NEW + "/repro_baseline"
TAGS = ["A256", "S256", "N256", "J256", "JE256", "JC256", "JEC256"]
REPLAY_TAGS = ["J256", "JE256", "JC256", "JEC256"]
FRAMES = ["0004", "0104", "0116", "0128"]
SEED = 1
MET = ["psnr", "ssim", "lpips", "mape", "fg_srgb_psnr", "fg_srgb_mae",
       "fg_srgb_psnr_raw"]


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


def cfg_diff_ok(old, new):
    keys = ["light", "mode", "spp", "spp_per_batch", "filter",
            "primal_spp_mult", "power_of_two", "denoise", "eval_use_mask",
            "light_sha256"]
    diffs = {k: [old.get(k), new.get(k)] for k in keys if old.get(k) != new.get(k)}
    om, nm = old.get("mix"), new.get("mix")
    mix_ok = (om == nm) or (om == "dirJ" and nm == "J")
    if not mix_ok:
        diffs["mix"] = [om, nm]
    return len(diffs) == 0, diffs


def masks_for_host(host, stems):
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import head_light59 as HL
    from nerfstudio.data.datasets.base_dataset import InputDataset
    InputDataset.exclude_batch_keys_from_device = ["image", "mask"]
    d = HL.setup_host(host, HL.LIGHT, attach_nerf=False)
    dm = d["dm"]
    stem2j, files = HL.frame_index_map(dm)
    out = {}
    for stem in stems:
        j = stem2j[stem]
        batch = dm.cached_train[j]
        H_, W_ = batch["image"].shape[:2]
        pth = __import__("pathlib").Path(
            str(dm.mi_train_dataparser_outputs.image_filenames[j]))
        m = cv2.imread(str(pth.parent.parent / "masks" / (pth.stem + ".png")),
                       cv2.IMREAD_GRAYSCALE)
        if m.shape[:2] != (H_, W_):
            m = cv2.resize(m, (W_, H_), interpolation=cv2.INTER_AREA)
        out[stem] = m > 127
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-copy", action="store_true")
    args = ap.parse_args()
    plan = json.load(open(NEW + "/plan511.json"))
    rep = {"old_dir": OLD, "old59_dir": OLD59, "new_dir": NEW,
           "protocol": {}, "assets": {}, "reproductions": {}, "copied": {},
           "checks": {}}
    # assets unchanged vs plan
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
            old = json.load(open(jp))
            npz = np.load(zp)
            keys = [f"{f}_{s}_{kind}" for f in plan["protocol"]["frames"]
                    for s in (1, 1001) for kind in ("raw", "den")]
            missing = [k for k in keys if k not in npz.files]
            prot_ok = (
                old.get("host") == h and old.get("light") == t and
                old.get("mode") == "eval" and old.get("spp") == 256 and
                old.get("spp_per_batch") == 64 and old.get("filter") == "box" and
                old.get("primal_spp_mult") == 1 and old.get("power_of_two") is False and
                old.get("denoise") == "optix_plain_no_gbuffer" and
                old.get("eval_use_mask") is True and old.get("seeds") == [1, 1001] and
                old.get("light_sha256") ==
                "83de9c91d70ed1a4590ae1653ea216425f1b790ce7e10b8c7c7cc1b42d2c9163" and
                len(old.get("frames", {})) == 16)
            prot_ok = bool(prot_ok and not missing)
            prov = None
            if t in ("A256", "S256", "N256", "J256"):
                p59j = os.path.join(OLD59, f"{h}_{t}.json")
                p59z = os.path.join(OLD59, f"{h}_{t}_lin.npz")
                prov = {
                    "direction59_json_sha256": sha256(p59j),
                    "direction59_npz_sha256": sha256(p59z),
                    "identical_to_direction59": bool(
                        sha256(jp) == sha256(p59j) and sha256(zp) == sha256(p59z)),
                }
            rec = {
                "json_sha256": sha256(jp), "npz_sha256": sha256(zp),
                "protocol_ok": prot_ok, "npz_keys": len(npz.files),
                "missing_keys": missing[:4], "provenance": prov,
            }
            rep["protocol"][f"{h}_{t}"] = rec
            rep["checks"][f"protocol_{h}_{t}"] = bool(prot_ok and
                (prov is None or prov["identical_to_direction59"]))
            if not rep["checks"][f"protocol_{h}_{t}"]:
                raise SystemExit(f"old protocol/provenance failed {h} {t}")

    # fresh replay J/JE/JC/JEC
    for h in ("gs", "nerf"):
        msk = masks_for_host(h, FRAMES)
        for t in REPLAY_TAGS:
            rp = os.path.join(REPRO, f"{h}_{t}.json")
            if not os.path.exists(rp):
                raise SystemExit("missing replay " + rp)
            new = json.load(open(rp))
            old = json.load(open(os.path.join(OLD, f"{h}_{t}.json")))
            okcfg, diffs = cfg_diff_ok(old, new)
            oldz = np.load(os.path.join(OLD, f"{h}_{t}_lin.npz"))
            newz = np.load(os.path.join(REPRO, f"{h}_{t}_lin.npz"))
            rec = {"config_ok": bool(okcfg), "config_diffs": diffs, "frames": {},
                   "raw_rel_l1_full_max": 0.0, "raw_rel_l1_fg_max": 0.0,
                   "den_rel_l1_full_max": 0.0, "den_rel_l1_fg_max": 0.0,
                   "psnr_diff_max_db": 0.0, "lpips_diff_max": 0.0,
                   "metric_diff_max": 0.0}
            for stem in FRAMES:
                kraw = f"{stem}_{SEED}_raw"
                kden = f"{stem}_{SEED}_den"
                ra = new["frames"][stem]["seeds"][str(SEED)]
                oa = old["frames"][stem]["seeds"][str(SEED)]
                mdiff = {k: abs(float(ra[k]) - float(oa[k])) for k in MET}
                rec["metric_diff_max"] = max(rec["metric_diff_max"], max(mdiff.values()))
                rec["psnr_diff_max_db"] = max(rec["psnr_diff_max_db"], mdiff["psnr"])
                rec["lpips_diff_max"] = max(rec["lpips_diff_max"], mdiff["lpips"])
                if not (kraw in newz.files and kraw in oldz.files):
                    raise SystemExit("missing npz key " + kraw)
                fr = {
                    "raw_rel_l1_full": rel_l1(newz[kraw], oldz[kraw]),
                    "den_rel_l1_full": rel_l1(newz[kden], oldz[kden]),
                    "raw_maxabs_full": float(np.abs(newz[kraw].astype(np.float64) -
                                                    oldz[kraw].astype(np.float64)).max()),
                    "den_maxabs_full": float(np.abs(newz[kden].astype(np.float64) -
                                                    oldz[kden].astype(np.float64)).max()),
                    "metric_diff": mdiff,
                }
                m = msk[stem]
                fr["raw_rel_l1_fg"] = rel_l1(newz[kraw][m], oldz[kraw][m])
                fr["den_rel_l1_fg"] = rel_l1(newz[kden][m], oldz[kden][m])
                for k in ("raw_rel_l1_full", "raw_rel_l1_fg", "den_rel_l1_full",
                          "den_rel_l1_fg"):
                    rec.setdefault(k + "_max", 0.0)
                    rec[k + "_max"] = max(rec[k + "_max"], fr[k])
                rec["frames"][stem] = fr
            gates = {
                "config_ok": bool(okcfg),
                "raw_full_le_1e4": bool(rec["raw_rel_l1_full_max"] <= 1e-4),
                "raw_fg_le_1e4": bool(rec["raw_rel_l1_fg_max"] <= 1e-4),
                "den_full_le_1e4": bool(rec["den_rel_l1_full_max"] <= 1e-4),
                "den_fg_le_1e4": bool(rec["den_rel_l1_fg_max"] <= 1e-4),
                "psnr_diff_le_0p001": bool(rec["psnr_diff_max_db"] <= 0.001),
                "lpips_diff_le_1e5": bool(rec["lpips_diff_max"] <= 1e-5),
            }
            rec["gates"] = gates
            rep["reproductions"][f"{h}_{t}"] = rec
            rep["checks"][f"repro_{h}_{t}"] = bool(all(gates.values()))
            print(f"[reuse511] repro {h} {t} rawF {rec['raw_rel_l1_full_max']:.2e} "
                  f"rawFG {rec['raw_rel_l1_fg_max']:.2e} "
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
    with open(NEW + "/reuse511.json", "w") as fh:
        json.dump(rep, fh, indent=1)
    print("[reuse511] all_ok", all_ok, "checks", rep["checks"], flush=True)


if __name__ == "__main__":
    main()
