"""§5.10 pre-registered plan lock.

Writes results/head_coverage_510/plan510.json with mode definitions, data,
thresholds, hashes of inputs and historical evidence, and decision branches.
Run once BEFORE fitting Q, locking Q coefficients, or any new formal scoring.
"""
import hashlib
import json
import os
import sys

from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(r"D:/projPaperNew")
OUT = ROOT / "results" / "head_coverage_510"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rec(rel):
    p = ROOT / rel
    if not p.exists():
        return {"path": rel, "exists": False, "sha256": None, "bytes": None}
    return {"path": rel, "exists": True, "sha256": sha256(p), "bytes": p.stat().st_size}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plan_path = OUT / "plan510.json"
    if plan_path.exists():
        raise SystemExit("plan510.json already exists; refusing to overwrite lock")
    inputs = {}
    names = {
        "light_A": "results/head_capacity_55/lights/A.pt",
        "gs_checkpoint": "third_party/nerf-emitter-main/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/nerfstudio_models/step-000002319.ckpt",
        "nerf_checkpoint": "third_party/nerf-emitter-main/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/nerfstudio_models/step-000002319.ckpt",
        "gs_eval_config": "third_party/nerf-emitter-main/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml",
        "nerf_eval_config": "third_party/nerf-emitter-main/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml",
        "table57": "results/head_cross_57/table57.npz",
        "blocks59": "results/head_direction_59/blocks59.npz",
        "calib59_5901_npz": "results/head_direction_59/calib/calib59_calib_gs_5901.npz",
        "calib59_5901_json": "results/head_direction_59/calib/calib59_calib_gs_5901.json",
        "calib59_5902_npz": "results/head_direction_59/calib/calib59_calib_gs_5902.npz",
        "calib59_5902_json": "results/head_direction_59/calib/calib59_calib_gs_5902.json",
        "calib59_check_gs_npz": "results/head_direction_59/calib/calib59_check_gs_5901.npz",
        "calib59_check_nerf_npz": "results/head_direction_59/calib/calib59_check_nerf_5901.npz",
        "lights59_lock": "results/head_direction_59/lights.lock.json",
        "light_D_npz": "results/head_direction_59/lights/D.npz",
        "light_S_npz": "results/head_direction_59/lights/S.npz",
        "light_J_npz": "results/head_direction_59/lights/J.npz",
        "fit59_json": "results/head_direction_59/fit/fit59.json",
        "coeff59_npz": "results/head_direction_59/fit/coeff59.npz",
        "scores59_json": "results/head_direction_59/scores59.json",
        "scores59_split_json": "results/head_direction_59/scores59_split.json",
        "calib59_json": "results/head_direction_59/calib59.json",
        "reuse59_json": "results/head_direction_59/reuse59.json",
        "manifest59_json": "results/head_direction_59/manifest59.json",
        "pkg509_run": "Head_5_9/Head_5_9/RUN_5_9.md",
        "pkg509_audit": "Head_5_9/Head_5_9/audit59.py",
        "pkg509_fit": "Head_5_9/Head_5_9/fit59.py",
        "pkg509_train": "Head_5_9/Head_5_9/train59.py",
        "pkg509_paths": "Head_5_9/Head_5_9/paths59.py",
        "pkg509_score": "Head_5_9/Head_5_9/score59.py",
        "pkg509_test": "Head_5_9/Head_5_9/test59.py",
        "pkg509_audit_json": "Head_5_9/Head_5_9/audit59.json",
        "pkg510_run": "Head_5_10/RUN_5_10.md",
        "pkg510_q": "Head_5_10/q510.py",
        "pkg510_check": "Head_5_10/check510.cjs",
    }
    for k, rel in names.items():
        inputs[k] = rec(rel)
        if not inputs[k]["exists"]:
            raise SystemExit("missing input " + rel)
    for h in ("gs", "nerf"):
        for t in ("A", "O", "N", "Z", "L", "D", "S", "J"):
            k = f"eval59_{h}_{t}"
            inputs[k] = rec(f"results/head_direction_59/eval/{h}_{t}256.json")
        for t in ("A", "O", "N", "D", "S", "J"):
            inputs[f"eval59npz_{h}_{t}"] = rec(
                f"results/head_direction_59/eval/{h}_{t}256_lin.npz")
        for t in ("A", "O", "M"):
            inputs[f"eval57_{h}_{t}"] = rec(f"results/head_cross_57/eval/{h}_{t}.json")
        for t in ("A256", "O256", "N256"):
            inputs[f"eval58_{h}_{t}"] = rec(f"results/head_sampling_58/eval/{h}_{t}.json")
    plan = {
        "round": "5.10",
        "title": "outside-ellipse host reversal, crossed replacement and group-integral-matched pure-GS Q",
        "baseline_commit": "03780d97e777241a59090085b570a53379803486",
        "written_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "inputs": inputs,
        "frozen": {
            "hosts": "step-2319 gs and nerf endpoints; not retrained; not written back",
            "light_A_sha256": inputs["light_A"]["sha256"],
            "table57_sha256": inputs["table57"]["sha256"],
            "K": 2, "dtype": "float64", "backend": "cuda_shell",
            "width": 0.15, "ellipse": "hard A metadata ellipse",
            "no_touch": ["original A light", "formal checkpoints", "old experiment results",
                         "Teapot", "20 sealed views", "sampler", "Gaussian count"],
        },
        "protocol": {
            "frames": "0004 0016 0028 0041 0054 0066 0078 0091 0104 0116 0128 0141 0154 0166 0178 0191".split(),
            "calib_frames": "0002 0008 0014 0021 0027 0034 0040 0046 0052 0058 0064 0071 0077 0084 0090 0096 0102 0108 0114 0121 0127 0134 0140 0146 0152 0158 0164 0171 0177 0184 0190 0196".split(),
            "seeds": [1, 1001],
            "seed_sequences": {"1": [1, 2, 3, 4], "1001": [1001, 1002, 1003, 1004]},
            "resolution": 512, "filter": "box", "spp": 256, "spp_per_batch": 64,
            "power_of_two": False, "primal_spp_mult": 1,
            "denoise": "one plain OptiX pass, no G-buffer",
            "metrics": "official get_image_metrics_and_images on cloned batch; eval_use_mask=True; raw/denoised float32 saved",
            "groups": [0, 90, 180, 270],
        },
        "modes": {
            "table": {
                "tag": ["in_obj", "in_cam", "out_obj_E", "out_cam_C"],
                "A": ["A", "A", "A", "A"], "O": ["N", "A", "A", "A"],
                "M": ["N", "N", "A", "A"], "ME": ["N", "N", "N", "A"],
                "MC": ["N", "N", "A", "N"], "N": ["N", "N", "N", "N"],
                "J": ["J", "J", "J", "J"], "JE": ["J", "J", "N", "J"],
                "JC": ["J", "J", "J", "N"], "JEC": ["J", "J", "N", "N"],
                "Q": ["Q", "Q", "Q", "Q"],
                "D": ["D", "D", "D", "D"], "S": ["S", "S", "S", "S"],
            },
            "source_codes": {"A": 0, "J": 1, "N": 2, "Q": 3},
            "source_table_rows": {"A": "0000", "O": "2000", "M": "2200", "ME": "2220",
                                  "MC": "2202", "N": "2222", "J": "1111", "JE": "1121",
                                  "JC": "1112", "JEC": "1122", "Q": "3333"},
            "reused_after_verification": ["A256", "O256", "N256", "D256", "S256", "J256"],
            "new_formal_tags": ["M256", "ME256", "MC256", "JE256", "JC256", "JEC256", "Q256"],
            "new_formal_images": 448,
            "new_pure_gs_images": 64,
            "partitions_basis": "active_s compressed; object = valid_ray>0.5; inside = cross57_lib.inside(P,D,A-ellipse) "
                                "(du>1e-6, t>0, r^2<=1); outside is complement of inside (not named shell)",
            "diagnostic_only": ["O", "M", "ME", "MC", "JE", "JC", "JEC"],
        },
        "replication": {"records_expected": 512, "frame_diffs_expected": 512,
                        "reference_tol_db": 1e-6,
                        "targets_db": {"J-S": [0.641713, 0.256184], "O-J": [0.405671, 1.569598],
                                       "M-O": [0.057911, 0.046139], "N-M": [-2.269243, 2.785766],
                                       "N-O": [-2.211333, 2.831905], "N-J": [-1.805662, 4.401503]}},
        "reuse_gates": {"protocol_fields": True, "assets": True, "fingerprints": True,
                        "frame_raw_rel_l1_le": 1e-4, "psnr_diff_le_db": 0.001,
                        "lpips_diff_le": 1e-5,
                        "fallback": "re-render separately into a distinct directory; never overwrite"},
        "closure_gates": {
            "light_row_rel_l1_le": 1e-6, "raw_full_rel_l1_le": 1e-4,
            "raw_fg_rel_l1_le": 1e-4, "zero_denominator": "report abs error",
            "film": "per-pixel mean over actually deposited samples (counts 63-65); 1/spp not used as official",
            "identities": ["M+N=ME+MC", "J+JEC=JE+JC"],
            "fingerprints_per": "host/frame/seed/64-spp-batch: active, compressed index, p, wi, valid, "
                                "mapping, pre-light T, film counts",
            "primary_frames": ["0004", "0104", "0128", "0166"],
            "extended_frames": ["0041", "0054", "0116", "0078"],
            "seed": 1,
            "rejection_tests": ["shuffled compressed indices", "wrong direction key", "wrong camera index"],
        },
        "cache_policy": {
            "allowed": "reuse per-ray NeRF query values only for identical host/frame/seed/batch/weights "
                       "and identical per-row input hash",
            "validation_frames": ["0004", "0104", "0128", "0166"],
            "validation": "no-cache native queries compared on selected subset, raw and formal scores",
            "timing_reporting": "cache timings only as experimental throughput; never deployment or N speedup",
        },
        "q_fit": {
            "method": "per-Gaussian 4-coefficient directional emission matched to fixed S group probe "
                      "integrals per training rotation group and RGB channel; same objective/regularizer/cap "
                      "and region weights as §5.9 (fit59); cap=2.0; no rescaling",
            "training_only": "blocks59 + calib59 seed 5901; no NeRF-host output, N, or marginal tables",
            "full": "32 frames, response seed 2001, four group q means, locked S/J",
            "stability": "response seed 3001 refit reported only",
            "folds": "24 train frames, refit S/J per fold, qgroups = 3 training-group q means (3,13,4)",
            "gates": {
                "main_group_qs_per_channel_max_rel_le": 1e-5,
                "main_global_qa_le": 1e-5,
                "independent_5902_global_qa_le": 0.01,
                "independent_5902_per_group_qs_le": 0.01,
                "internal_group_qs_flag_transfer_failure_gt": 0.03,
                "sparse_q_matrix_error_reported": True,
            },
            "lock_before_new_scoring": "results/head_coverage_510/lights510.lock.json",
            "kernel_tests": ["Q->J->Q", "direction reference", "constant A restore", "fallback",
                             "empty hits", "tangent", "cache keys"],
        },
        "rules": {
            "rule1": {"primary": "M-series host difference H(E_M)=H(b-a) with a=M,b=ME,c=MC,d=N; "
                                 "C_M=H(c-a); Int=H(d-b-c+a) where H(x)=x_nerf-x_gs",
                      "outside_object_dominant": {"H_E_ge_db": 0.50, "ci_low_gt": 0.0,
                                                  "both_seeds_positive": True, "groups_positive_ge": 3,
                                                  "H_EmC_ci_low_gt": 0.0},
                      "outside_camera_dominant": "same with E and C swapped",
                      "independent_check": "J-series same condition (a=J,b=JE,c=JC,d=JEC)",
                      "conditional_if": ["order E0/C1 and E1/C0 host diffs opposite sign",
                                         "abs(H(Int)) >= 0.50 dB"],
                      "otherwise": "state uncertainty"},
            "rule2": {"priority": "if J-series outside object dominates and NeRF-host E_J >= +0.20 dB "
                                  "with ci lower > 0: energy/linear SSE term localization; only if real hits "
                                  "are mainly shell -> fixed-near shell fit; if C dominates -> mixed pixels, "
                                  "boundary, direct-emission and denoise; if both hosts gain >= +0.20 dB from "
                                  "N-JEC with ci lower>0 and outside not dominant -> interior priority; "
                                  "opposite signs -> no shared NeRF target"},
            "rule3": {"Q_independent_gain": "Q-S and Q-D both hosts each >= +0.10 dB, both seeds positive, "
                                            "ci lower >0, groups positive >=3/4, group integral check passes; "
                                            "if any internal group Q/S channel dev >3%, only calibration-set match"},
            "rule4": {"Q_next_stage": "pass §5.9 rule 3 on both hosts: Q-A each >= +0.20 dB, ci lower>0, "
                                      "both seeds positive, every group >= -0.10 dB, fg MAE down, mean LPIPS not up, "
                                      "L20 (bg linear Y>20; seed-avg raw then MSE; 8 frames non-empty; core and "
                                      "ring15 <=1.02x A; ring5 and 0128 nine anomalous pixels reported separately), "
                                      "integrals/numerics/binding pass, hot start <=1.25x A, N/Q >=1.5x; missing field "
                                      "-> unverified; Q vs N under old rule 4 separately; pass only recommends next-round "
                                      "direction VJP validation"},
            "rule5": {"prohibited": ["N as training label", "tuning on checking frames", "threshold/width/order "
                                     "search", "repeated spp increase selection", "rewriting §5.9 LPIPS result"],
                      "no_common_winner": "give one next step directly supported by decomposition"},
        },
        "stats": {
            "frame_unit": "average two seeds first, 16 equal-weight frames",
            "host": "H(x)=x_nerf-x_gs paired same frame/seed",
            "ci": "group bootstrap: resample 4 frames with replacement within each of 4 groups using same "
                  "indices for all modes/hosts; NumPy default_rng(510); 10000 reps; percentile 95%",
            "ci_check": "exact empirical resampling distribution via check510.cjs exactCI",
            "decomposition": {"E0": "b-a", "E1": "d-c", "C0": "c-a", "C1": "d-b",
                              "E": "(E0+E1)/2", "C": "(C0+C1)/2", "Int": "d-b-c+a",
                              "M": "N-O=(M-O)+E_M+C_M", "J": "N-J=E_J+C_J+(N-JEC)"},
        },
        "outputs": {
            "dir": "results/head_coverage_510",
            "eval": "results/head_coverage_510/eval/{gs,nerf}_{tag}256.json",
            "old_evidence_untouched": True,
        },
        "scripts_planned": [
            "experiments/head_plan510.py", "experiments/head_fit510.py",
            "experiments/head_kernel_checks510.py", "experiments/head_mix510.py",
            "experiments/head_render510.py", "experiments/head_verify510.py",
            "experiments/head_reuse510.py", "experiments/head_analyze510.py",
            "experiments/head_figures510.py", "experiments/head_report510.py",
            "experiments/head_manifest510_finalize.py",
        ],
    }
    with open(plan_path, "w") as fh:
        json.dump(plan, fh, indent=1)
    print("[plan510] wrote", plan_path, "inputs", len(inputs))


if __name__ == "__main__":
    main()
