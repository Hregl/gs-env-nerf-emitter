"""Freeze results/head_shared_512/plan512.json before any new formal scoring."""
import hashlib, json, os, platform, sys, time
from pathlib import Path

ROOT = Path(r"D:/projPaperNew")
OUT = ROOT / "results/head_shared_512"
BASE = "d0b613b10cc915acc1083b746b9c93cb4ff49f4a"
TRAIN = "0002 0008 0014 0021 0027 0034 0040 0046 0052 0058 0064 0071 0077 0084 0090 0096 0102 0108 0114 0121 0127 0134 0140 0146 0152 0158 0164 0171 0177 0184 0190 0196".split()
FRAMES = "0004 0016 0028 0041 0054 0066 0078 0091 0104 0116 0128 0141 0154 0166 0178 0191".split()
PACKAGE = ["RUN_5_12.md", "audit512.py", "fit512.py", "regions512.py",
           "response512.py", "score512.py", "test512.py", "plot512.py",
           "reference512.json"]
SCRIPTS = ["head_build512.py", "head_closure512.py", "head_lock512.py",
           "head_mix512.py", "head_render512.py", "head_reuse512.py",
           "head_verify512.py", "head_fastcheck512.py", "head_maskcheck512.py",
           "head_pairclosure512.py", "head_reject512.py", "head_calib512.py",
           "head_timing512.py", "head_analyze512.py", "head_decision512.py",
           "head_plot512.py", "head_manifest512.py", "head_plan512.py"]


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def entry(path, root=ROOT):
    p = Path(path)
    if not p.is_absolute():
        p = root / p
    if not p.exists():
        return {"path": str(p.relative_to(root)).replace("\\", "/"),
                "exists": False, "sha256": None, "bytes": None}
    return {"path": str(p.relative_to(root)).replace("\\", "/"),
            "exists": True, "sha256": sha_file(p), "bytes": p.stat().st_size}


def main():
    out_path = OUT / "plan512.json"
    if out_path.exists() and "--force" not in sys.argv:
        raise SystemExit(f"plan already locked: {out_path} (refusing overwrite)")
    # verify training/seed provenance of fit and lock before locking
    fit = json.load(open(OUT / "fit/fit512.json", encoding="utf-8"))
    if fit["train"] != TRAIN or float(fit["ridge"]) != 1e-4:
        raise SystemExit("fit train/ridge mismatch")
    lock = json.load(open(OUT / "lights512.lock.json", encoding="utf-8"))
    if lock["train_frames"] != TRAIN or lock["response_seeds"] != [2001, 3001]:
        raise SystemExit("lock train/seeds mismatch")
    if not lock.get("all_ok"):
        raise SystemExit("lights lock not ok")
    closure = json.load(open(OUT / "closure512.json", encoding="utf-8"))
    inputs = {}
    for f in PACKAGE:
        inputs["pkg_" + f.replace(".", "_")] = entry(ROOT / "Head_5_12" / f)
    for f in SCRIPTS:
        inputs[f.replace(".", "_")] = entry(ROOT / "experiments" / f)
    oldplan = json.load(open(ROOT / "results/head_partition_511/plan511.json",
                             encoding="utf-8"))
    for k in ("light_A", "light_J", "light_S", "light_D", "table57",
              "coeff59", "calib59", "gs_checkpoint", "nerf_checkpoint",
              "gs_eval_config", "nerf_eval_config"):
        if k in oldplan["inputs"]:
            old = oldplan["inputs"][k]
            e = entry(ROOT / old["path"])
            e["matches_plan511_sha256"] = bool(e["sha256"] == old.get("sha256"))
            if not e["matches_plan511_sha256"]:
                raise SystemExit(f"asset changed vs plan511: {k}")
            inputs[k] = e
    # explicit reset of calib59 entries for both seeds
    for seed in (5901, 5902):
        inputs[f"calib59_{seed}"] = entry(
            ROOT / f"results/head_direction_59/calib/calib59_calib_gs_{seed}.npz")
    for k, p in [
            ("blocks512_json", OUT / "blocks512.json"),
            ("e0_npy", OUT / "blocks/e0.npy"),
            ("active_cols_npy", OUT / "blocks/active_cols.npy"),
            ("fit512_json", OUT / "fit/fit512.json"),
            ("lights512_lock", OUT / "lights512.lock.json"),
            ("closure512_json", OUT / "closure512.json")]:
        inputs[k] = entry(p)
    for arm in ("SL", "SB", "SF", "SU"):
        inputs[f"fit_{arm}_npy"] = entry(OUT / f"fit/{arm}.npy")
        inputs[f"light_{arm}_pt"] = entry(OUT / f"lights/{arm}.pt")
        inputs[f"light_{arm}_e_npy"] = entry(OUT / f"lights/{arm}_e.npy")
    try:
        import numpy, scipy, torch, mitsuba, drjit, cv2
        soft = {"python": sys.version, "numpy": numpy.__version__,
                "scipy": scipy.__version__, "torch": torch.__version__,
                "mitsuba": mitsuba.__version__, "drjit": drjit.__version__,
                "cv2": cv2.__version__, "platform": platform.platform()}
    except Exception as exc:
        soft = {"error": repr(exc)}
    plan = {
        "round": "5.12",
        "title": "shared GS shell parameters jointly supervised by background and object illumination",
        "baseline_commit": BASE,
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "written_plus08": time.strftime("%Y-%m-%dT%H:%M:%S+08:00",
                                        time.gmtime(time.time() + 8 * 3600)),
        "software": soft,
        "inputs": inputs,
        "training": {
            "frames": TRAIN, "n_frames": len(TRAIN),
            "seeds": [2001, 3001], "batches_per_seed": 4,
            "spp_batch": 64, "spp_total": 256, "film": "box",
            "host": "gs", "object": "frozen step-2319 GS SDF",
            "light_J": "results/head_direction_59/lights/J.npz + A.pt shell e0",
            "response_definition": "I(e)=I_J + sum_j W[p,j,c](e[j,c]-e0[j,c]); float64 CSR per channel",
            "response_pick_layers": [4096, 2048, 2048, 2048],
            "fit_ridge": 1e-4, "fit_bounds": "-e0/s <= x <= 1",
            "arms": {
                "SL": "per-channel global scalar multiplier over all shell rows",
                "SB": "shell RGB supervised on far background + background side band",
                "SF": "shell RGB supervised on foreground side band + eroded foreground",
                "SU": "shell RGB supervised on all four layers (sole pre-registered candidate)"},
            "forbidden_use": [
                "NeRF light or host responses in fit/exposure/model selection",
                "internal 16-frame results or old probe gains/caches in fit",
                "sealed 20 views never read/rendered/scored",
                "no SDF/material/NeRF training, no directional VJP, no extra SH",
                "no geometry/opacity/K/JClear/sampler/mask/exposure/denoiser changes",
                "no per-frame/rotation models or path-based deployment lights"]},
        "protocol": {
            "frames": FRAMES, "hosts": ["gs", "nerf"], "seeds": [1, 1001],
            "spp": 256, "spp_per_batch": 64, "seed_sequences":
                {str(s): list(range(s, s + 4)) for s in (1, 1001)},
            "resolution": [512, 512], "filter": "box",
            "power_of_two": False, "primal_spp_mult": 1,
            "eval_use_mask": True, "denoise": "optix_plain_no_gbuffer",
            "metrics": ["psnr", "fg_srgb_psnr", "fg_srgb_psnr_raw",
                        "fg_srgb_mae", "ssim", "lpips"],
            "reuse_old_tags": ["A", "S", "N", "J", "JC"],
            "new_tags": ["SL", "SB", "SF", "SU", "CT", "CZ", "UC", "UO"],
            "closure_validation_frames": ["0004", "0078", "0116", "0128"],
            "old_reuse_replay_frames": ["0004", "0104", "0116", "0128"],
            "timing_clean_frames": ["0004", "0078", "0116", "0128"],
            "timing_clean16_frames": FRAMES,
            "bootstrap": {"seed": 512, "resamples": 10000,
                          "scheme": "grouped by 4 rotation groups x 4 frames, paired hosts"}},
        "modes_semantics": {
            "CT": "C rows where any shell weight > 0 and T_pre has a nonzero channel -> N",
            "CZ": "remaining C rows -> N",
            "UC": "all camera-direct rows (~obj, includes inside) -> SU emission delta",
            "UO": "all object rows (obj) -> SU emission delta",
            "closure": "raw J+JC=CT+CZ and J+SU=UC+UO; independently denoised",
            "near_threshold_alt": "1e-12 reported alongside literal zero"},
        "preregistered_thresholds": {
            "rule1_reachability": {
                "both_hosts_CT_minus_J_mean_min_db": 0.20,
                "both_hosts_JC_minus_CZ_mean_min_db": 0.20,
                "both_seeds_positive": True,
                "report_also": ["CZ-J", "JC-CT"]},
            "rule2_main_candidate": {
                "candidate": "SU",
                "hosts": ["gs", "nerf"],
                "vs": ["J", "A"],
                "psnr_mean_min_db": 0.20,
                "psnr_ci95_low_gt": 0.0,
                "both_seeds_positive": True,
                "every_rotation_group_min_db": -0.10,
                "mean_fg_srgb_mae_negative": True,
                "mean_lpips_not_up": True,
                "SU_minus_SL_mean_min_db": 0.10,
                "SU_minus_SL_ci95_low_gt": 0.0,
                "joint_supervision_claim": "both hosts SU-SB and SU-SF mean>0 and ci95_low>0"},
            "rule3_protection": {
                "pure_obj_fg_raw_srgb_mse_ratio_SU_over_J_max": 1.01,
                "pure_obj_fg_den_srgb_mse_ratio_SU_over_J_max": 1.01,
                "background_raw_srgb_mae_SU_over_J_max": 1.0,
                "L20_core_ring15_SU_over_A_max": 1.02,
                "near_integral_relative_error_main_max": 1e-5,
                "near_integral_relative_error_independent_max": 0.01,
                "SU_hot_over_A_max": 1.25,
                "N_over_SU_hot_min": 1.5,
                "frame_equal_seed_mean": True,
                "illumination_claim_condition":
                    "pure-object raw MSE actual decrease OR (UO-J and SU-UC both positive on both hosts)"},
            "rule4_next": {
                "all_main_and_protection_and_speed_pass":
                    "recommend next round validate SU training compatibility and J direction VJP; no retrain this round",
                "complete_replacement": "also check SU-N under rule2 quality gates on both hosts and same-protocol timing; new paired training + independent test required"}},
        "formal_outputs_planned": [
            "results/head_shared_512/eval/{host}_{TAG}.json/_lin.npz (13 modes)",
            "results/head_shared_512/masks/{host}_{frame}_{seed}_masks.npz",
            "results/head_shared_512/scores512.json",
            "results/head_shared_512/validation/verify512_{gs,nerf}.json",
            "results/head_shared_512/validation/fastcheck512_{gs,nerf}.json",
            "results/head_shared_512/validation/maskcheck512.json",
            "results/head_shared_512/pairclosure512.json",
            "results/head_shared_512/timing512.json",
            "results/head_shared_512/analysis512.json",
            "results/head_shared_512/decisions512.json",
            "results/head_shared_512/manifest512.json",
            "docs/RESULTS.md §5.12 append"],
        "closure_validation_summary": closure.get("checks"),
        "closure_validation_note": (
            "literal full-image relative shell_zero gate on 0052 exceeds 1e-4 "
            "(~2.1e-4) because near-only denominator is tiny; diff_rel ~4.8e-8 and "
            "relative to J ~4.8e-8; all other masks/variants pass; kept as reported exception"),
        "fast_formal_note": (
            "diagnostic tags CT/CZ/UC/UO use a fast formal route that skips "
            "alignment/ledger/detail/N row cache while preserving exact radiance; "
            "validated against full ledger route by head_fastcheck512.py"),
        "lock": {"plan_script": "experiments/head_plan512.py",
                 "locked_before_new_formal_scoring": True}}
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(plan, fh, ensure_ascii=False, indent=2)
    print("[plan512] locked", out_path, "sha256",
          hashlib.sha256(out_path.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
