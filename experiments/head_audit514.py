"""§5.14 source/config audit and internal-replay binding verification.

Parent mode (default) performs a CPU/source audit of all six frozen systems
and spawns four fresh processes to replay internal training frames
0004,0016,0104,0166 via the existing §5.13 native eval path (head_eval513),
checking absolute PSNR difference <= 0.001 dB against the archived §5.13
records.  No held-out test image/mask is read here.  Replay worker mode is
selected with --replay-arm and is run once per arm in a fresh process.
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path("D:/projPaperNew")
RESULTS = ROOT / "results" / "head_generalization_514"
REF = ROOT / "Head_5_14" / "reference513.json"
REPLAY_FRAMES = ["0004", "0016", "0104", "0166"]
REPLAY_SEED = 1
REPLAY_ARMS = ["N", "Nold", "SF", "SU"]
LIMIT = 0.001


def _sha_text(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def source_audit():
    import yaml
    ref = json.loads(REF.read_text(encoding="utf8"))
    paths = {
        "N": ROOT / "third_party/nerf-emitter-main/outputs/synthetic/head_paired_513/N/sdf-nerfacto/v1/config.yml",
        "Nold": ROOT / "third_party/nerf-emitter-main/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml",
        "A": ROOT / "third_party/nerf-emitter-main/outputs/synthetic/head_paired_513/A/sdf-nerfacto/v1/config.yml",
        "J": ROOT / "third_party/nerf-emitter-main/outputs/synthetic/head_paired_513/J/sdf-nerfacto/v1/config.yml",
        "SF": ROOT / "third_party/nerf-emitter-main/outputs/synthetic/head_paired_513/SF/sdf-nerfacto/v1/config.yml",
        "SU": ROOT / "third_party/nerf-emitter-main/outputs/synthetic/head_paired_513/SU/sdf-nerfacto/v1/config.yml",
    }
    ckpts = {
        "N": ROOT / "third_party/nerf-emitter-main/outputs/synthetic/head_paired_513/N/sdf-nerfacto/v1/nerfstudio_models/step-000002319.ckpt",
        "Nold": ROOT / "third_party/nerf-emitter-main/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/nerfstudio_models/step-000002319.ckpt",
        "A": ROOT / "third_party/nerf-emitter-main/outputs/synthetic/head_paired_513/A/sdf-nerfacto/v1/nerfstudio_models/step-000002319.ckpt",
        "J": ROOT / "third_party/nerf-emitter-main/outputs/synthetic/head_paired_513/J/sdf-nerfacto/v1/nerfstudio_models/step-000002319.ckpt",
        "SF": ROOT / "third_party/nerf-emitter-main/outputs/synthetic/head_paired_513/SF/sdf-nerfacto/v1/nerfstudio_models/step-000002319.ckpt",
        "SU": ROOT / "third_party/nerf-emitter-main/outputs/synthetic/head_paired_513/SU/sdf-nerfacto/v1/nerfstudio_models/step-000002319.ckpt",
    }
    out = {"base": ref["base"], "asset_locks": {}, "configs": {}, "N_vs_Nold": {},
           "notes": {}}
    for arm in ["Nold", "N", "A", "J", "SF", "SU"]:
        cfg_sha = _sha_text(paths[arm])
        ck_sha = _sha_text(ckpts[arm])
        lk = ref["locks"][arm]
        out["asset_locks"][arm] = {
            "config_path": str(paths[arm]), "config_sha256": cfg_sha,
            "config_matches_reference": cfg_sha == lk["config"],
            "checkpoint_path": str(ckpts[arm]), "checkpoint_sha256": ck_sha,
            "checkpoint_matches_reference": ck_sha == lk["checkpoint"],
            "light_lock": lk["light"], "direction_lock": lk["direction"],
        }
        if not (cfg_sha == lk["config"] and ck_sha == lk["checkpoint"]):
            raise RuntimeError(("asset lock mismatch", arm))
    # Load configs in a safe project environment for structured fields.
    import head_common514 as C  # sets env/paths
    for arm in ["N", "Nold", "A", "J", "SF", "SU"]:
        c = yaml.load(paths[arm].read_text(encoding="utf8"), Loader=yaml.Loader)
        pp = c.pipeline
        dm = pp.datamanager
        dap = dm.dataparser
        m = pp.model
        out["configs"][arm] = {
            "method_name": c.method_name,
            "experiment_name": c.experiment_name,
            "machine_seed": int(c.machine.seed),
            "max_num_iterations": int(c.max_num_iterations),
            "model_target": str(getattr(m._target, "__name__", m._target)),
            "dataparser_data": str(dap.data),
            "dataparser_scene_scale": float(dap.scene_scale),
            "dataparser_eval_mode": str(dap.eval_mode),
            "dataparser_train_split_fraction": float(dap.train_split_fraction),
            "dataparser_load_mask": bool(dap.load_mask),
            "dataparser_test_data": (None if dap.test_data is None else str(dap.test_data)),
            "dataparser_mi_data": (None if dap.mi_data is None else str(dap.mi_data)),
            "mi_data_split": str(dm.mi_data_split),
            "mock_zero_rotation": bool(dm.mock_zero_rotation),
            "pre_mult_mask": bool(dm.pre_mult_mask),
            "use_test_rotations": bool(dm.use_test_rotations),
            "camera_optimizer_mode": str(dm.camera_optimizer.mode),
            "eval_num_images_to_sample_from": int(dm.eval_num_images_to_sample_from),
            "eval_num_times_to_repeat_images": int(dm.eval_num_times_to_repeat_images),
            "train_num_images_to_sample_from": int(dm.train_num_images_to_sample_from),
            "train_num_times_to_repeat_images": int(dm.train_num_times_to_repeat_images),
            "guiding_type": str(pp.guiding_type),
            "emitter_xml_path": (None if pp.emitter_xml_path is None else str(pp.emitter_xml_path)),
            "env_map_path": (None if pp.env_map_path is None else str(pp.env_map_path)),
            "gs_env_checkpoint": (None if pp.gs_env_checkpoint is None else str(pp.gs_env_checkpoint)),
            "takeover_step": int(pp.takeover_step),
            "load_mean_step": int(pp.load_mean_step),
            "no_update_nerf": bool(pp.no_update_nerf),
            "steps_per_build_proposal": int(pp.steps_per_build_proposal),
            "emitter_once": bool(pp.emitter_once),
            "detach_op": bool(pp.detach_op),
            "spp": pp.spp, "spp_per_batch": int(pp.spp_per_batch),
            "primal_spp_mult": pp.primal_spp_mult,
            "power_of_two": bool(pp.power_of_two),
            "denoise": bool(pp.denoise),
            "override_eval_images_metrics": bool(pp.override_eval_images_metrics),
            "use_nerf_render": bool(pp.use_nerf_render),
            "mi_config_name": str(pp.mi_config_name),
            "mi_opt_config_name": str(pp.mi_opt_config_name),
            "mi_learning_rate": pp.mi_learning_rate,
            "mi_loss_type": pp.mi_loss_type,
            "mask_loss_mult": float(pp.mask_loss_mult),
            "view_loss_mult": float(pp.view_loss_mult),
            "use_tsdf_init": bool(pp.use_tsdf_init),
            "tsdf_res": int(pp.tsdf_res),
            "use_internal_mask": bool(pp.use_internal_mask),
            "use_occlusion_image": bool(pp.use_occlusion_image),
            "save_voxel_path": (None if pp.save_voxel_path is None else str(pp.save_voxel_path)),
            "load_voxel_path": (None if pp.load_voxel_path is None else str(pp.load_voxel_path)),
            "rough_init_value": pp.rough_init_value,
            "roughness_override": pp.roughness_override,
            "albedo_override": pp.albedo_override,
            "model_eval_use_mask": bool(m.eval_use_mask),
            "model_hdr": bool(m.hdr),
            "model_rgb_loss_type": str(m.rgb_loss_type),
            "model_num_nerf_samples_per_ray": int(m.num_nerf_samples_per_ray),
            "model_num_proposal_iterations": int(m.num_proposal_iterations),
            "model_num_proposal_samples_per_ray": list(m.num_proposal_samples_per_ray),
            "model_proposal_initial_sampler": str(m.proposal_initial_sampler),
            "model_proposal_net_args_list": m.proposal_net_args_list,
            "model_proposal_warmup": int(m.proposal_warmup),
            "model_proposal_update_every": int(m.proposal_update_every),
            "model_use_proposal_weight_anneal": bool(m.use_proposal_weight_anneal),
            "model_use_gradient_scaling": bool(m.use_gradient_scaling),
            "model_color_output_activation": str(m.color_output_activation),
            "load_mi_var": bool(c.load_mi_var),
            "load_dir": (None if c.load_dir is None else str(c.load_dir)),
            "load_step": c.load_step,
        }
    n = out["configs"]["N"]; o = out["configs"]["Nold"]
    keys = sorted(set(n) | set(o))
    out["N_vs_Nold"] = {
        "same": {k: n.get(k) for k in keys if n.get(k) == o.get(k)},
        "different": {k: {"N": n.get(k), "Nold": o.get(k)}
                      for k in keys if n.get(k) != o.get(k)},
    }
    out["details_N_Nold"] = {
        "light_field_parameters": {
            "guiding_type": "vmf (native NeRF emitter / vMF proposal) for both N and Nold; no gs_env_checkpoint, no env_map_path, no emitter_xml_path",
            "N_gs_env_checkpoint": None, "Nold_gs_env_checkpoint": None,
            "N_has_no_gs_injection": True,
        },
        "scene_scale": {"N": n["dataparser_scene_scale"], "Nold": o["dataparser_scene_scale"],
                        "value": n["dataparser_scene_scale"]},
        "rotation_and_camera_indices": {
            "rotation_field_in_transforms": True,
            "N_use_test_rotations": n["use_test_rotations"],
            "Nold_use_test_rotations": o["use_test_rotations"],
            "camera_optimizer_mode": n["camera_optimizer_mode"],
            "note": "eval uses eval_dataset local camera index; native _rot_index maps it to the train rotation table by metadata rotation value (verified per view in novel credentials)",
        },
        "masks_and_loss": {
            "load_mask": True, "eval_use_mask_eval_override": True,
            "mask_loss_mult": n["mask_loss_mult"], "view_loss_mult": n["view_loss_mult"],
            "rgb_loss_type": n["model_rgb_loss_type"],
            "model_hdr": n["model_hdr"],
        },
        "initial_voxels": {
            "use_tsdf_init": n["use_tsdf_init"], "tsdf_res": n["tsdf_res"],
            "N_load_voxel_path": n["load_voxel_path"],
            "Nold_load_voxel_path": o["load_voxel_path"],
            "Nold_note": "historical eval_config carries a stale-looking load_voxel_path under scenes/init_voxels/teapot-unirough-0.2; actual object comes from the loaded v3 checkpoint; original training voxel-init config is unknown",
        },
        "pretraining_source": {
            "N": "new jointly trained N arm from the §5.13 isolated u0 pretrain checkpoint; start log records config hash and u0 hash (see train_513_provenance)",
            "Nold": "original author v3 checkpoint; no training log/config history in workspace; only eval_config.yml is available, so original training configuration and pretraining source cannot be inferred from it",
            "u0_sha256_from_reference": "e6be301f775c21bee95d7119c33ad79999661187af02385dc63d84caf59fc6da",
        },
        "vmf_proposal_and_dependency": {
            "N": "guiding_type=vmf; §5.13 audit counted 32 proposal builds over the 320-update training stage; vmf proposal sampling is distinct from radiance evaluation. If proposal builds used the neural field during training that is a training-time dependency; evaluation uses frozen loaded vmf proposal state.",
            "Nold": "guiding_type=vmf; historical training logs are absent so proposal-build count/dependency is unknown; eval_config alone is not evidence of the training schedule.",
            "source_code": "nerfstudio/path_guiding/vmf_guiding.py (proposal construction); emitters/vMF.py (proposal sampling and radiance path)",
        },
        "resume_settings": {
            "N_source_load_dir": n["load_dir"], "N_source_load_step": n["load_step"],
            "Nold_source_load_dir": o["load_dir"], "Nold_source_load_step": o["load_step"],
            "evaluation_override_load_step": 2319,
            "Nold_eval_config_note": "historical v3 eval_config.yml; not asserted to be the actual training config",
        },
        "known_vs_unknown": {
            "known": ["all six checkpoint/config file hashes", "N source training config and u0 provenance",
                      "N/Nold architectural/model fields present in configs",
                      "eval_dataset/test_data actual camera/GT provenance verified in loader credentials",
                      "actual emitted query route verified at runtime per arm"],
            "unknown": ["original author v3 training configuration, training log, proposal-build history, and loss mixing history are not present; cannot reverse-infer them from eval_config"],
        },
    }
    out["written_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return out


def replay_worker(arm):
    """Fresh-process internal replay through the archived §5.13 eval path."""
    import head_eval513 as E513
    ctx = E513.setup_arm(arm)
    out = {"arm": arm, "replay_status": {}, "historical_source":
           "results/head_paired_513/eval/{arm}256.json", "frames": {},
           "target_abs_psnr_diff": LIMIT}
    canon = json.loads((E513.EVAL / f"{arm}256.json").read_text(encoding="utf8"))
    for stem in REPLAY_FRAMES:
        j = ctx["stem2j"][stem]
        res = E513.render_once(ctx, j, stem, REPLAY_SEED, capture_metrics=True)
        got = float(res["met"]["psnr"])
        old = float(canon["frames"][stem]["seeds"][str(REPLAY_SEED)]["psnr"])
        d = got - old
        out["frames"][stem] = {
            "seed": REPLAY_SEED, "replayed_psnr": got, "historical_psnr": old,
            "diff_db": d, "abs_diff_db": abs(d), "pass": abs(d) <= LIMIT,
            "nerf_queries": int(res["met"].get("nerf_queries", -1)),
            "ssim_replayed": float(res["met"]["ssim"]),
            "ssim_historical": float(canon["frames"][stem]["seeds"][str(REPLAY_SEED)]["ssim"]),
            "lpips_replayed": float(res["met"]["lpips"]),
            "lpips_historical": float(canon["frames"][stem]["seeds"][str(REPLAY_SEED)]["lpips"]),
            "raw_fg_srgb_mae": float(res["met"]["fg_srgb_mae"]),
        }
        print(f"[replay514 {arm}] {stem} seed={REPLAY_SEED} got={got:.9f} "
              f"hist={old:.9f} diff={d:+.9f} pass={abs(d)<=LIMIT}", flush=True)
    out["all_within_limit"] = all(x["pass"] for x in out["frames"].values())
    out["written_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    d = RESULTS / "replay513"
    d.mkdir(parents=True, exist_ok=True)
    from head_common514 import write_json_atomic, jsonify
    write_json_atomic(jsonify(out), d / f"{arm}.json")
    if not out["all_within_limit"]:
        raise SystemExit(f"replay target exceeded for {arm}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay-arm", choices=REPLAY_ARMS, default=None)
    ap.add_argument("--skip-replay", action="store_true")
    args = ap.parse_args()
    if args.replay_arm:
        replay_worker(args.replay_arm)
        return
    RESULTS.mkdir(parents=True, exist_ok=True)
    audit = source_audit()
    audit["internal_replay"] = {}
    if not args.skip_replay:
        script = str(Path(__file__).resolve())
        env = os.environ.copy()
        for arm in REPLAY_ARMS:
            out_path = RESULTS / "replay513" / f"{arm}.json"
            cmd = [sys.executable, script, "--replay-arm", arm]
            print("[audit514] spawn", " ".join(cmd), flush=True)
            with open(RESULTS / f"audit514_replay_{arm}.log", "w", encoding="utf8") as lf:
                rc = subprocess.call(cmd, cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT, env=env)
            if rc != 0:
                raise SystemExit(f"replay failed for {arm} rc={rc}")
            audit["internal_replay"][arm] = json.loads(out_path.read_text(encoding="utf8"))
            print(f"[audit514] replay {arm} all_within_limit="
                  f"{audit['internal_replay'][arm]['all_within_limit']}", flush=True)
    audit["all_replay_within_limit"] = (None if args.skip_replay else
        all(v["all_within_limit"] for v in audit["internal_replay"].values()))
    audit["written_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    from head_common514 import write_json_atomic, jsonify
    write_json_atomic(jsonify(audit), RESULTS / "audit514_full.json")
    print("WROTE", RESULTS / "audit514_full.json", flush=True)


if __name__ == "__main__":
    main()
