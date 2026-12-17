"""§5.11 pre-registered plan lock (written before any new formal scoring)."""
import hashlib
import json
import os
from datetime import datetime, timezone, timedelta

ROOT = r"D:/projPaperNew"
OUT = ROOT + "/results/head_partition_511"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rec(rel):
    p = ROOT + "/" + rel
    if not os.path.exists(p):
        return {"path": rel, "exists": False, "sha256": None, "bytes": None}
    return {"path": rel, "exists": True, "sha256": sha256(p),
            "bytes": os.path.getsize(p)}


def main():
    os.makedirs(OUT, exist_ok=True)
    path = OUT + "/plan511.json"
    if os.path.exists(path):
        raise SystemExit("plan511.json already exists; refusing to overwrite lock")
    names = {
        "run511": "Head_5_11/RUN_5_11.md",
        "split511": "Head_5_11/split511.py",
        "audit511": "Head_5_11/audit511.py",
        "score511": "Head_5_11/score511.py",
        "reference511": "Head_5_11/reference511.json",
        "clear511": "Head_5_11/clear511.py",
        "test511": "Head_5_11/test511.py",
        "test_archive511": "Head_5_11/test_archive511.py",
        "mix511": "experiments/head_mix511.py",
        "render511": "experiments/head_render511.py",
        "jclear511": "experiments/head_jclear511.py",
        "jclear_validate511": "experiments/head_jclear_validate511.py",
        "jclear_split511": "experiments/head_jclear_split511.py",
        "verify511": "experiments/head_verify511.py",
        "reuse511": "experiments/head_reuse511.py",
        "validate511": "experiments/head_validate511.py",
        "plan511_script": "experiments/head_plan511.py",
        "analyze511": "experiments/head_analyze511.py",
        "report511": "experiments/head_report511.py",
        "manifest511": "experiments/head_manifest511_finalize.py",
        "finalize511": "Head_5_11/audit511.py",
        "light_A": "results/head_capacity_55/lights/A.pt",
        "light_J": "results/head_direction_59/lights/J.npz",
        "light_S": "results/head_direction_59/lights/S.npz",
        "light_D": "results/head_direction_59/lights/D.npz",
        "table57": "results/head_cross_57/table57.npz",
        "coeff59": "results/head_direction_59/fit/coeff59.npz",
        "calib59": "results/head_direction_59/calib59.json",
        "calib_5901_npz": "results/head_direction_59/calib/calib59_calib_gs_5901.npz",
        "calib_5902_npz": "results/head_direction_59/calib/calib59_calib_gs_5902.npz",
        "gs_checkpoint": "third_party/nerf-emitter-main/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/nerfstudio_models/step-000002319.ckpt",
        "nerf_checkpoint": "third_party/nerf-emitter-main/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/nerfstudio_models/step-000002319.ckpt",
        "gs_eval_config": "third_party/nerf-emitter-main/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml",
        "nerf_eval_config": "third_party/nerf-emitter-main/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml",
        "old_coverage_gs_J": "results/head_coverage_510/eval/gs_J256.json",
        "old_coverage_gs_JE": "results/head_coverage_510/eval/gs_JE256.json",
        "old_coverage_gs_JC": "results/head_coverage_510/eval/gs_JC256.json",
        "old_coverage_gs_JEC": "results/head_coverage_510/eval/gs_JEC256.json",
        "old_coverage_nerf_J": "results/head_coverage_510/eval/nerf_J256.json",
        "old_coverage_nerf_JE": "results/head_coverage_510/eval/nerf_JE256.json",
        "old_coverage_nerf_JC": "results/head_coverage_510/eval/nerf_JC256.json",
        "old_coverage_nerf_JEC": "results/head_coverage_510/eval/nerf_JEC256.json",
        "old_direction_gs_A": "results/head_direction_59/eval/gs_A256.json",
        "old_direction_gs_S": "results/head_direction_59/eval/gs_S256.json",
        "old_direction_gs_N": "results/head_direction_59/eval/gs_N256.json",
        "old_direction_nerf_A": "results/head_direction_59/eval/nerf_A256.json",
        "old_direction_nerf_S": "results/head_direction_59/eval/nerf_S256.json",
        "old_direction_nerf_N": "results/head_direction_59/eval/nerf_N256.json",
    }
    inp = {}
    for k, rel in names.items():
        inp[k] = rec(rel)
        if not inp[k]["exists"]:
            raise SystemExit("missing input " + rel)
    if inp["light_A"]["sha256"] != "83de9c91d70ed1a4590ae1653ea216425f1b790ce7e10b8c7c7cc1b42d2c9163":
        raise SystemExit("A light SHA mismatch")
    JKEY = "6b498afb5eaae0c8411f0a3b12bc5bad2449e9863ea86480a16dc44b82bc7887"
    import numpy as np
    jz = np.load(ROOT + "/results/head_direction_59/lights/J.npz")
    if str(jz["kind"]) != "J" or jz["C"].shape != (13, 4, 3):
        raise SystemExit("J coeff layout mismatch")
    now = datetime.now(timezone.utc)
    plan = {
        "round": "5.11",
        "title": "near-lamp blockage vs remaining object-path host difference; pure-GS JClear",
        "baseline_commit": "1fe115f232d3c9d8420ac484a17fcdcc5c9a5a2b",
        "written_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "written_plus08": now.astimezone(timezone(timedelta(hours=8))).strftime("%Y-%m-%dT%H:%M:%S+08:00"),
        "inputs": inp,
        "frozen": {
            "hosts": "step-2319 gs and nerf endpoints; frozen; not retrained/written",
            "light_A_sha256": inp["light_A"]["sha256"],
            "table57_sha256": inp["table57"]["sha256"],
            "J_coeff_key": JKEY,
            "J_coeff_sha256": inp["light_J"]["sha256"],
            "J_width": 0.15, "K": 2, "dtype": "float64", "backend": "cuda_shell",
            "near_global_ids": list(range(4605, 4618)),
            "total_gaussian_rows": 4618,
            "no_touch": ["J coeff", "formal lights", "checkpoints", "old results",
                         "Teapot", "20 sealed views", "SH order", "object retraining",
                         "direction VJP", "GT masks", "formal config"],
            "N_supervision": "N diagnostic only; never training target / tuning / deployment input",
        },
        "protocol": {
            "frames": ["0004", "0016", "0028", "0041", "0054", "0066", "0078",
                       "0091", "0104", "0116", "0128", "0141", "0154", "0166",
                       "0178", "0191"],
            "probe_frames": ["0004", "0104", "0128", "0166", "0041", "0054", "0116", "0078"],
            "calib_frames": ["0002", "0008", "0014", "0021", "0027", "0034",
                             "0040", "0046", "0052", "0058", "0064", "0071",
                             "0077", "0084", "0090", "0096", "0102", "0108",
                             "0114", "0121", "0127", "0134", "0140", "0146",
                             "0152", "0158", "0164", "0171", "0177", "0184",
                             "0190", "0196"],
            "seeds": [1, 1001],
            "seed_sequences": {"1": [1, 2, 3, 4], "1001": [1001, 1002, 1003, 1004]},
            "resolution": 512, "filter": "box", "spp": 256, "spp_per_batch": 64,
            "power_of_two": False, "primal_spp_mult": 1,
            "denoise": "one plain OptiX pass, no G-buffer",
            "metrics": "official get_image_metrics_and_images on cloned batch; eval_use_mask=True",
            "groups": [0, 90, 180, 270],
            "probe_spp": 64, "probe_seed": 1,
            "calib_seeds": [5901, 5902], "calib_n_origin": 256, "calib_n_band": 64,
        },
        "modes": {
            "bits_BRC": {"J": [0, 0, 0], "JB": [1, 0, 0], "JR": [0, 1, 0],
                         "JE": [1, 1, 0], "JC": [0, 0, 1], "JBC": [1, 0, 1],
                         "JRC": [0, 1, 1], "JEC": [1, 1, 1]},
            "partitions": {
                "I_obj": "inside & obj", "I_cam": "inside & ~obj",
                "B": "E & near_hit(valid,id 4605..4617) & keep=false",
                "R_shell": "R & shell hit only/including both? pure-shell labels via split511.classify",
                "R_other": "R minus R_shell",
                "C_blocked": "C & near_hit & keep=false",
                "C_shell": "C shell labels per split511.classify",
                "C_other": "C remaining",
                "inside": "old mixed entry XL.inside(P_old,D_old,el): du>1e-6,t>0,r2<=1 on actual float32->float64 world inputs",
                "obj": "valid_ray>0.5; cross-checked strategy4",
                "E": "~inside & obj", "C": "~inside & ~obj",
                "B_subclasses": ["two_near", "single_near", "near_to_shell", "shell_to_near"],
                "labels": ["I_obj", "I_cam", "B", "R_shell", "R_other",
                           "C_blocked", "C_shell", "C_other"],
            },
            "new_formal_tags": ["JB256", "JR256", "JBC256", "JRC256", "JClear256"],
            "reused_tags_after_verification": ["A256", "S256", "N256", "J256",
                                               "JE256", "JC256", "JEC256"],
            "new_formal_images": 320,
            "jclear_rule": "for keep=false rays only, skip all 13 near candidates before top-2 "
                           "and select true nearest 2 shell hits; keep=true unchanged; "
                           "no object/camera/N/GT dependence; includes fallback rays",
            "jclear_fallback_fix": "valid[sel]=ok.to(valid.dtype); L[sel]=out.to(L.dtype)",
        },
        "decisions_preregistered": {
            "rule1": {"B_dominant_HphiB_db": 0.50, "CI_low_gt": 0.0,
                      "both_seeds_positive": True, "groups_positive_min": 3,
                      "H_phiB_minus_phiR_CI_low_gt": 0.0,
                      "conditional_order_reversal_or_interaction_db": 0.50,
                      "shell_attribution_isolation_db": 0.05},
            "rule2": {"JClear_vs_J_db": 0.20, "CI_low_gt": 0.0,
                      "both_seeds_positive": True, "groups_min_db": -0.10,
                      "MAE_down": True, "LPIPS_not_up": True},
            "rule4": {"vs_A_db": 0.20, "CI_low_gt": 0.0, "both_seeds_positive": True,
                      "groups_min_db": -0.10, "MAE_down": True, "LPIPS_not_up": True,
                      "near_integral_main_max_rel": 1e-5,
                      "near_integral_independent_max_rel": 0.01,
                      "core_ring15_MSE_ratio_max": 1.02,
                      "hot_speed_ratio_max": 1.25, "N_over_JClear_min": 1.5},
        },
        "cache_fingerprint": {
            "N_row_cache": "per host/frame/seed/batch; key includes active/p/wi/valid/gw/camera_idx/"
                           "W/scale/strategy/inside/labels/ids/valid_j/keep/fb/o_sha/d_sha/dir_key/pre_T_sha",
            "j_partition_cache": "per unit/batch and active/p/wi/valid/inside labels+detail; reused only "
                                 "within same unit/batch/frame/seed; actual J call each mode; o/d hash verified",
            "rejection": "fingerprint mismatch raises; uncached recompute verified",
        },
        "outputs": {
            "formal_eval_dir": "results/head_partition_511/eval",
            "scores": "results/head_partition_511/scores511.json",
            "closure": ["closure511_gs.json", "closure511_nerf.json"],
            "rejects": "reject511.json",
            "validation": "validation511.json",
            "jclear_validation": "jclear_validation.json",
            "jclear_calib": "jclear_calib.json",
            "reuse": "reuse511.json",
            "analysis": "analysis511.json",
            "decisions": "decisions511.json",
            "report": "report511.txt",
        },
    }
    with open(path, "w") as fh:
        json.dump(plan, fh, indent=1)
    print("[plan511] wrote", path, plan["written_utc"], plan["written_plus08"])


if __name__ == "__main__":
    main()
