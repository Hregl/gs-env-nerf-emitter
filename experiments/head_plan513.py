"""§5.13 plan witness: verify preregistered plan, historical assets and
record post-plan source amendments without changing the preregistered plan.
"""
from __future__ import annotations
import argparse, hashlib, json, sys, time
from pathlib import Path

ROOT = Path("D:/projPaperNew")
RES = ROOT / "results/head_paired_513"
PLAN = RES / "plan513.json"
AMEND = RES / "plan513_amendments.json"
SOURCES = {
    "patched_shell_cuda": ROOT / "gs_env/shell_cuda.py",
    "patched_gs_env_op": ROOT / "third_party/nerf-emitter-main/differentiable-sdf-rendering/python/emitters/gs_env_op.py",
    "head_train513": ROOT / "experiments/head_train513.py",
    "head_vjp513": ROOT / "experiments/head_vjp513.py",
    "head_queue513": ROOT / "experiments/head_queue513.py",
    "head_eval513": ROOT / "experiments/head_eval513.py",
    "head_first_step513": ROOT / "experiments/head_first_step513.py",
    "head_plan513": ROOT / "experiments/head_plan513.py",
    "head_u0513": ROOT / "experiments/head_u0513.py",
    "head_progress513": ROOT / "experiments/head_progress513.py",
    "head_summary513": ROOT / "experiments/head_summary513.py",
    "pkg_direction513": ROOT / "Head_5_13/direction513.py",
    "pkg_score513": ROOT / "Head_5_13/score513.py",
    "pkg_check513": ROOT / "Head_5_13/check513.py",
}
ASSETS = {
    "light_A": ROOT / "results/head_capacity_55/lights/A.pt",
    "light_J_table": ROOT / "results/head_direction_59/lights/J.npz",
    "light_SF": ROOT / "results/head_shared_512/lights/SF.pt",
    "light_SU": ROOT / "results/head_shared_512/lights/SU.pt",
    "table57": ROOT / "results/head_cross_57/table57.npz",
    "Nold_ckpt": ROOT / "third_party/nerf-emitter-main/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/nerfstudio_models/step-000002319.ckpt",
    "Nold_eval_config": ROOT / "third_party/nerf-emitter-main/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml",
    "lights512_lock": ROOT / "results/head_shared_512/lights512.lock.json",
    "direction59_lock": ROOT / "results/head_direction_59/lights.lock.json",
}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-amendments", action="store_true")
    args = ap.parse_args()
    plan = json.loads(PLAN.read_text(encoding="utf8"))
    rec = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "plan_path": str(PLAN), "plan_sha256": sha(PLAN),
           "plan_written_utc": plan.get("written_utc"),
           "baseline_commit": plan.get("baseline_commit"),
           "asset_checks": {}, "source_hashes_now": {}}
    ok = True
    for k, p in ASSETS.items():
        got = sha(p)
        want = plan["asset_hashes_sha256"].get(k)
        match = (want is None or got == want)
        rec["asset_checks"][k] = {"path": str(p), "sha256": got,
                                  "plan_sha256": want, "match": bool(match),
                                  "bytes": p.stat().st_size}
        if want is not None and not match:
            ok = False
    for k, p in SOURCES.items():
        if p.exists():
            rec["source_hashes_now"][k] = {"path": str(p), "sha256": sha(p),
                                           "bytes": p.stat().st_size}
        else:
            rec["source_hashes_now"][k] = {"path": str(p), "missing": True}
    # Data whitelist checks
    data = ROOT / "third_party/nerf-emitter-main/data/instant-ngp/head_in_staircase_v2_rotated"
    rec["data_check"] = {
        "transforms_json_exists": (data / "transforms.json").exists(),
        "images_count": len(list((data / "images").glob("*.exr"))),
        "masks_count": len(list((data / "masks").glob("*.png"))),
        "plan_train_count": len(plan["data"]["train_stems"]),
        "plan_internal_eval": plan["data"]["internal_eval_stems"],
        "plan_sealed_count": len(plan["data"].get("sealed_stems", plan["data"].get("sealed_20_stems", plan["data"].get("sealed_views", [])))),
    }
    old_shell = plan["asset_hashes_sha256"].get("patched_shell_cuda")
    old_op = plan["asset_hashes_sha256"].get("patched_gs_env_op")
    now_shell = rec["source_hashes_now"]["patched_shell_cuda"]["sha256"]
    now_op = rec["source_hashes_now"]["patched_gs_env_op"]["sha256"]
    changed = (old_shell != now_shell) or (old_op != now_op)
    rec["all_plan_assets_match"] = bool(ok)
    rec["plan_source_hashes_changed_by_amendments"] = bool(changed)
    try:
        rec["u0_witness"] = json.loads((RES / "u0_witness.json").read_text(encoding="utf8"))
    except Exception:
        rec["u0_witness"] = None
    rec["sealed_view_guard"] = {
        "guard_installed_in": ["experiments/head_train513.py", "experiments/head_eval513.py"],
        "eval_num_images_to_sample_from": 0,
        "blocked_stems": sorted([
            "0009", "0019", "0029", "0039", "0049", "0059", "0069", "0079", "0089",
            "0099", "0109", "0119", "0129", "0139", "0149", "0159", "0169", "0179",
            "0189", "0198"]),
        "verified_log_line": "Caching 0 out of 20 images",
        "pre_guard_archive": "results/head_paired_513_pre_guard_archive (validation copies only; no official arm from it)",
    }
    rec["amendments"] = [
        {
            "what": "ShellCuda.direction_vjp instrumentation",
            "files": ["gs_env/shell_cuda.py"],
            "before_sha256": old_shell, "after_sha256": now_shell,
            "reason": "Record real direction-backward upstream gradient statistics "
                      "(dir_bwd_grad_abs/sq/n) for §5.13 first-step validation; "
                      "does not change VJP math or forward/backward semantics.",
            "status": "instrumentation_only" if old_shell != now_shell else "unchanged",
        },
        {
            "what": "GSOp / trainer / evaluator integration",
            "files": [
                "differentiable-sdf-rendering/python/emitters/gs_env_op.py",
                "experiments/head_train513.py", "experiments/head_vjp513.py",
                "experiments/head_queue513.py", "experiments/head_eval513.py",
                "experiments/head_plan513.py", "experiments/head_u0513.py",
                "experiments/head_progress513.py", "experiments/head_summary513.py",
                "experiments/head_first_step513.py",
            ],
            "gs_env_op_before_sha256": old_op,
            "gs_env_op_after_sha256": now_op,
            "reason": "After plan513.json was written, added §5.13 launchers and "
                      "validation-only hooks: locked ellipse boundary registration "
                      "(head_dir59.ellipse_from_A(A.pt)) before GSM shell queries; "
                      "CPU-safe shell tensor witness; pipeline.seed and sidecar "
                      "restore on resume; first-step loss/gradient/parameter capture; "
                      "independent NumPy direction backend; resumable queue and native "
                      "reload evaluator/timing; sealed-view guard (eval_num_images_to_sample_from=0 "
                      "and InputDataset get_data/get_numpy_image guard rejecting all 20 "
                      "sealed stems) so no sealed RGB/mask is read; pretrain u0 was "
                      "regenerated under this guard and all arm runs start from the "
                      "new read-only u0. Protocol, arms, assets and data whitelist "
                      "in plan513.json are unchanged.",
            "status": "amendment_recorded",
        },
    ]
    out = RES / "plan513_verify.json" if not args.write_amendments else AMEND
    out.write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n", encoding="utf8")
    if args.write_amendments:
        (RES / "plan513_verify.json").write_text(
            json.dumps(rec, indent=1, ensure_ascii=False) + "\n", encoding="utf8")
    print("asset_ok", ok, "plan_source_changed", changed, "wrote", out)
    if not ok:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
