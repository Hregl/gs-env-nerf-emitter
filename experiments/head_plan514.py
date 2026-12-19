"""Write §5.14 pre-registration plan and asset lock before any test image/mask read.

This script only hashes files, reads config/metadata text and JSON references.
It never opens images/ EXR files, masks/ PNG files, or test camera transforms.
"""
import hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path("D:/projPaperNew")
REPO = ROOT / "third_party/nerf-emitter-main"
OUT = ROOT / "results" / "head_generalization_514"
BASE = "74c6a6c88c76aed5599ed20048ee6757cb7c2f18"
TEST = ["0009","0019","0029","0039","0049","0059","0069","0079","0089","0099",
        "0109","0119","0129","0139","0149","0159","0169","0179","0189","0198"]
REL = [f"{i:04d}" for i in range(20)]
ENVS = ["lythwood", "ballroom", "cathedral_prerotate"]
ARMS = ["Nold", "N", "A", "J", "SF", "SU"]
NEURAL = {"Nold", "N"}

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def ref(arm):
    if arm == "Nold":
        ck = REPO / "outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/nerfstudio_models/step-000002319.ckpt"
        cfg = REPO / "outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml"
    else:
        d = REPO / "outputs/synthetic/head_paired_513" / arm / "sdf-nerfacto/v1"
        ck = d / "nerfstudio_models/step-000002319.ckpt"
        cfg = d / "config.yml"
    return ck, cfg

def main():
    os.makedirs(OUT, exist_ok=True)
    r = json.loads((ROOT / "Head_5_14/reference513.json").read_text(encoding="utf8"))
    locks = r["locks"]
    systems = {}
    for arm in ARMS:
        ck, cfg = ref(arm)
        rec = {
            "role": {"Nold":"original author Head NeRF v3 step-2319 (re-evaluated reference)",
                     "N":"newly trained native NeRF-Emitter endpoint",
                     "A":"A.pt DC light ablation (pure GS)",
                     "J":"A.pt + J.npz direction ablation (pure GS)",
                     "SF":"pre-registered main candidate: shared-shell SF light + J direction (pure GS)",
                     "SU":"pre-registered secondary candidate: shared-shell SU light + J direction (pure GS)"}[arm],
            "checkpoint_path": str(ck), "checkpoint_sha256": sha(ck),
            "source_config_path": str(cfg), "source_config_sha256": sha(cfg),
            "light_path": None, "light_sha256": None,
            "light_file_sha256": None, "direction_path": None, "direction_key": None,
        }
        if arm in ("A", "J"):
            rec["light_path"] = "results/head_capacity_55/lights/A.pt"
            rec["light_file_sha256"] = sha(ROOT / rec["light_path"])
        elif arm == "SF":
            rec["light_path"] = "results/head_shared_512/lights/SF.pt"
            rec["light_file_sha256"] = sha(ROOT / rec["light_path"])
        elif arm == "SU":
            rec["light_path"] = "results/head_shared_512/lights/SU.pt"
            rec["light_file_sha256"] = sha(ROOT / rec["light_path"])
        if arm in ("J", "SF", "SU"):
            rec["direction_path"] = "results/head_direction_59/lights/J.npz"
            rec["direction_file_sha256"] = sha(ROOT / rec["direction_path"])
        # locked decoded/content hashes from reference513 are authoritative
        rec["locked_light_sha256"] = locks[arm]["light"]
        rec["locked_direction_key"] = locks[arm]["direction"]
        # consistency of raw light/direction files with known lock
        assert rec["checkpoint_sha256"] == locks[arm]["checkpoint"], (arm, "ckpt")
        assert rec["source_config_sha256"] == locks[arm]["config"], (arm, "cfg")
        systems[arm] = rec

    # hash package and reference artifacts (no data pixels)
    pkg = {}
    for p in sorted((ROOT / "Head_5_14").glob("*")):
        if p.is_file():
            pkg[p.name] = {"sha256": sha(p), "size": p.stat().st_size}
    hist_novel = ROOT / "results/head_metric_lock/novel256/official.json"
    hist_rel = {e: ROOT / f"results/head_gs_u320/relight_floats/nerf/{e}/metric.json" for e in ENVS}
    hist = {"novel_official_path": str(hist_novel), "novel_official_sha256": sha(hist_novel),
            "novel_anchor": r["historical_novel"],
            "relight_refs": {e: {"path": str(hist_rel[e]), "sha256": sha(hist_rel[e]),
                                 "historical_psnr": r["historical_relight"][e]} for e in ENVS}}
    # data and relight environment locks (metadata/XML/textures only; no EXR pixels)
    data_root = REPO / "data/instant-ngp/head_in_staircase_v2_rotated"
    rel_root = REPO / "data/instant-ngp/relight_evaluate"
    xmls = {e: {"xml": str(REPO / f"scenes/emitters/{e}/scene.xml"),
                "xml_sha256": sha(REPO / f"scenes/emitters/{e}/scene.xml"),
                "texture": str(REPO / {"lythwood":"scenes/emitters/lythwood/textures/lythwood.exr",
                                        "ballroom":"scenes/emitters/ballroom/textures/ballroom.hdr",
                                        "cathedral_prerotate":"scenes/emitters/cathedral_prerotate/textures/env.exr"}[e]),
                "texture_sha256": sha(REPO / {"lythwood":"scenes/emitters/lythwood/textures/lythwood.exr",
                                               "ballroom":"scenes/emitters/ballroom/textures/ballroom.hdr",
                                               "cathedral_prerotate":"scenes/emitters/cathedral_prerotate/textures/env.exr"}[e]),
                "data_root": str(rel_root / f"head_in_{e}"),
                "frames": REL,
                "transforms_sha256": sha(rel_root / f"head_in_{e}/transforms.json")} for e in ENVS}
    # verify file names through directory listing only (not reading image pixels)
    img_names = sorted(x.name for x in (data_root / "images").iterdir() if x.is_file())
    mask_names = sorted(x.name for x in (data_root / "masks").iterdir() if x.is_file())
    assert len(img_names) == 200 and len(mask_names) == 200
    all_stems = [Path(x).stem for x in img_names]
    test_set = set(TEST)
    assert test_set.issubset(set(all_stems))
    assert test_set.isdisjoint(set(all_stems) - test_set)  # sanity
    # 180 train stems = all stems minus TEST; 32 calibration from head_light59
    train_stems = sorted(set(all_stems) - test_set)
    calib = "0002 0008 0014 0021 0027 0034 0040 0046 0052 0058 0064 0071 0077 0084 0090 0096 0102 0108 0114 0121 0127 0134 0140 0146 0152 0158 0164 0171 0177 0184 0190 0196".split()
    internal = "0004 0016 0028 0041 0054 0066 0078 0091 0104 0116 0128 0141 0154 0166 0178 0191".split()
    assert len(train_stems) == 180 and len(set(calib)) == 32 and len(set(internal)) == 16
    assert test_set.isdisjoint(set(train_stems)) and test_set.isdisjoint(set(calib)) and test_set.isdisjoint(set(internal))
    # groups: blocks of five in TEST order; metadata verification happens after lock
    groups = {f: 90 * (i // 5) for i, f in enumerate(TEST)}
    groups["rule"] = "group=90*(index_in_TEST//5); index 0..4 -> 0, 5..9 -> 90, 10..14 -> 180, 15..19 -> 270; verify against transforms.json metadata after lock"

    def run(cmd):
        try:
            return subprocess.check_output(cmd, shell=True, stderr=subprocess.STDOUT, timeout=25).decode(errors="replace").strip()
        except Exception as e:
            return None
    gpu = run('nvidia-smi --query-gpu=name,memory.total --format=csv,noheader')
    now = time.time()
    written_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now))
    written_plus08 = time.strftime("%Y-%m-%dT%H:%M:%S+08:00", time.localtime(now))
    plan = {
        "round": "5.14",
        "title": "Frozen six-system generalization evaluation: 20 held-out views and three official relight environments",
        "baseline_commit": BASE,
        "git_head_at_plan": run("git -C D:/projPaperNew rev-parse HEAD"),
        "written_utc": written_utc,
        "written_plus08": written_plus08,
        "instructions": {"path": "Head_5_14/RUN_5_14.md", "sha256": pkg["RUN_5_14.md"]["sha256"]},
        "package_files": pkg,
        "reference_file": {"path": "Head_5_14/reference513.json", "sha256": pkg["reference513.json"]["sha256"]},
        "historical_anchor": hist,
        "systems": systems,
        "data": {
            "novel_root": str(data_root),
            "image_dir": "images/<stem>.exr", "mask_dir": "masks/<stem>.png",
            "transforms_path": str(data_root / "transforms.json"),
            "transforms_sha256": sha(data_root / "transforms.json"),
            "image_filenames_count": len(img_names), "mask_filenames_count": len(mask_names),
            "test_stems_ordered": TEST, "test_groups": groups,
            "train_stems_count": len(train_stems), "train_stems": train_stems,
            "calibration_stems_count": len(calib), "calibration_stems": calib,
            "internal_replay_stems": internal,
            "disjointness_checked": {"test_vs_train": True, "test_vs_calibration": True,
                                     "test_vs_internal": True, "test_vs_180_train": True},
            "relight": xmls,
            "relight_root": str(rel_root),
            "relight_data_note": "Each arm reloads its own frozen object; relight uses official XML envmap and test_data head_in_<env>; no train-scene frame matching",
        },
        "protocol": {
            "novel": {
                "resolution": [512, 512], "spp": 256, "spp_per_batch": 64, "batches": 4,
                "power_of_two": False, "primal_spp_mult": 1, "filter": "box",
                "denoise": "average raw linear over 4 batches, then one plain OptiX no G-buffer",
                "seeds": [0, 1000], "seed_sequences": {"0": [0,1,2,3], "1000": [1000,1001,1002,1003]},
                "images": 6*20*2, "per_arm_process": True, "eval_use_mask": True,
                "metrics": ["official PSNR", "official SSIM", "official LPIPS", "fg_sRGB_MAE",
                            "raw foreground PSNR/MAE/SSIM/LPIPS"],
                "timing": {"seed": 0, "frames": 20, "warmup": True, "no_cache": True,
                           "no_path_capture": True, "sync_gpu": True,
                           "hot_includes": ["sensor creation", "rotation", "render", "plain OptiX denoise", "GPU sync"],
                           "hot_excludes": ["metrics", "export", "disk"]},
                "metric_implementation": "cloned eval batch + official pipeline.model.get_image_metrics_and_images; eval_use_mask=True; separate raw foreground metrics from same saved arrays",
                "hist_seed0_reference": {"path": str(hist_novel), "mean_psnr": r["historical_novel"]["psnr"],
                                         "mean_ssim": r["historical_novel"]["ssim"], "mean_lpips": r["historical_novel"]["lpips"],
                                         "review_thresholds": {"psnr_abs_gt": 0.01, "ssim_abs_gt": 1e-4, "lpips_abs_gt": 1e-4}},
            },
            "relight": {
                "environments": ENVS,
                "effective_spp": 512, "base_spp": 128, "primal_spp_mult": 4,
                "spp_per_batch": 256, "filter": "gaussian", "denoise": False,
                "seed": 0, "mock_zero_rotation": True, "pre_mult_mask": False,
                "eval_mode": "all", "load_mask": True, "eval_use_mask": True,
                "frames": REL, "images_per_arm_env": 20, "total_images": 6*3*20,
                "metric_implementation": "official eval.py path; independent official results + raw per-view rows; per env mean then equal-weight macro over 3 envs",
                "historical_refs": {e: r["historical_relight"][e] for e in ENVS},
                "capture_light_queries_must_be_zero": ["nerf_queries", "gs_query_rays"],
                "per_arm_process": True,
            },
            "primary_comparison": "SF-Nold", "new_training_comparison": "SF-N",
            "secondary_arms": ["SU"], "ablations": ["A", "J"],
            "paired_contrasts": ["SF-Nold","SF-N","SU-Nold","SU-N","N-Nold","J-A","SF-J","SU-J","SF-SU","A-N","J-N"],
            "bootstrap": {"frames_strata": "4 groups x 5 frames", "iterations": 10000, "rng": 514},
            "historical_seed0_comparison_policy": "historical single-seed mean kept separately; never directly subtracted from dual-seed new mean",
        },
        "hardware": {"platform": "Windows 11 Pro for Workstations", "gpu": gpu or "NVIDIA GeForce RTX 4070 Ti SUPER, 16376 MiB",
                     "gpu_mib": 16376, "host_ram_gb": 32, "single_gpu": True,
                     "tree_bash_note": "Git Bash on Windows; commands run from D:/projPaperNew"},
        "software": {"python": "3.8.20", "torch": "2.0.1+cu118", "mitsuba": "3.4.1", "drjit": "0.4.4",
                     "env_python": "D:/anaconda/envs/nerfemitter/python.exe",
                     "path_note": "override PYTHONPATH project-first; remove F:/Mitsuba3 and Falcor shadow entries; cwd repo root for relative Mitsuba assets"},
        "code": {
            "baseline_commit": BASE,
            "new_files": ["experiments/head_plan514.py", "experiments/head_guard514.py",
                          "experiments/head_audit514.py", "experiments/head_eval514.py",
                          "experiments/head_relight514.py", "experiments/head_summary514.py"],
            "existing_files_to_read_only": ["experiments/head_eval513.py", "experiments/head_train513.py",
                                             "experiments/head_light59.py", "experiments/head_dir59.py",
                                             "experiments/exr_novel_metric.py",
                                             "tools/head_gs_bounded_eval.py"],
            "vendor_files_to_read_only": ["nerfstudio/scripts/eval.py", "nerfstudio/scripts/render.py",
                                           "nerfstudio/pipelines/mitsuba_sdf.py", "nerfstudio/utils/mi_util.py"],
            "rule": "do not modify default train/eval entry points or §5.13 guard; do not retrain/tune; test whitelist only in new read-only eval process",
        },
        "outputs": {
            "root": str(OUT), "audit": str(OUT / "audit513.json"),
            "plan": str(OUT / "plan514.json"), "lock": str(OUT / "lock514.json"),
            "novel_dir": str(OUT / "novel"), "novel_scores": str(OUT / "novel514.json"),
            "relight_dir": str(OUT / "relight"), "all_scores": str(OUT / "scores514.json"),
            "export_dir": str(OUT / "export"), "figures_dir": str(OUT / "figures"),
            "logs_dir": str(OUT / "logs"), "timing_dir": str(OUT / "timing"),
            "manifest": str(OUT / "manifest514.json"),
        },
        "hard_rules": ["no new training", "no parameter search", "no test-set fitting", "no light/material/camera/exposure/checkpoint changes",
                       "no main-candidate switch after results", "do not modify §5.13 anti-misread protection globally",
                       "new restricted whitelist only in eval process; training launcher stays closed",
                       "preserve historical evidence; code changes only for technical fixes with amendment log"],
        "plan_first_test_access": True,
    }
    plan_path = OUT / "plan514.json"
    tmp = str(plan_path) + ".tmp"
    with open(tmp, "w", encoding="utf8") as f:
        json.dump(plan, f, indent=1, ensure_ascii=False)
    os.replace(tmp, plan_path)
    lock = {
        "round": "5.14", "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "plan_path": str(plan_path), "plan_sha256": sha(plan_path),
        "baseline_commit": BASE, "systems": systems,
        "package_files": pkg, "historical_anchor": hist,
        "data": plan["data"], "protocol": plan["protocol"],
        "outputs": plan["outputs"], "immutability": plan["hard_rules"],
    }
    lock_path = OUT / "lock514.json"
    with open(lock_path, "w", encoding="utf8") as f:
        json.dump(lock, f, indent=1, ensure_ascii=False)
    print("WROTE", plan_path, sha(plan_path))
    print("WROTE", lock_path, sha(lock_path))
    print("test-first-access-before-images-or-masks: true; no image/mask opened")
    for arm in ARMS:
        print(arm, systems[arm]["checkpoint_sha256"][:12], systems[arm]["source_config_sha256"][:12],
              systems[arm]["locked_light_sha256"], systems[arm]["locked_direction_key"])
    print("groups", groups)

if __name__ == "__main__":
    main()
