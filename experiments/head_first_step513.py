"""Summarize first-step deployed vs independent NumPy direction-VJP validation.

Reads the three smoke-copy records + saved arrays (never the official training
runs) and writes results/head_paired_513/first_step_validation_summary.json.
"""
import json, hashlib
from pathlib import Path
import numpy as np

ROOT = Path("D:/projPaperNew")
RES = ROOT / "results/head_paired_513"
OUT = RES / "first_step_validation_summary.json"
ARRAYS = ROOT / "third_party/nerf-emitter-main/outputs/synthetic/head_paired_513_validation"

RUNS = {
    "deployed_1": {"json": RES / "first_step_deployed.json", "arrays": ARRAYS / "deployed_arrays"},
    "numpy_ref": {"json": RES / "first_step_numpy_ref.json", "arrays": ARRAYS / "numpy_arrays"},
    "deployed_2": {"json": RES / "first_step_deployed2.json", "arrays": ARRAYS / "deployed2_arrays"},
}


def rel(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    d = np.abs(a - b)
    den = float(np.abs(b).sum())
    return {"max_abs": float(d.max()), "abs_l1": float(d.sum()),
            "rel_l1": (float(d.sum() / den) if den > 1e-30 else None),
            "rel_l2": float(np.sqrt(np.sum(d * d)) / max(float(np.sqrt(np.sum(b * b))), 1e-30)),
            "equal": bool(np.array_equal(a, b))}


def main():
    recs = {}
    for name, spec in RUNS.items():
        r = json.loads(spec["json"].read_text(encoding="utf8"))
        sh = r["shell_before"]["shell"]
        rec = {
            "json": str(spec["json"]),
            "arrays_dir": str(spec["arrays"]),
            "loss": r.get("loss"),
            "lr_before": r.get("lr_before"),
            "lr_after": r.get("lr_after"),
            "mi_step": r.get("mi_step"), "mi_step_1999": r.get("mi_step_1999"),
            "direction_backend": sh.get("dir_backend"),
            "dir_forward_calls": sh.get("n_calls"),
            "dir_forward_rays": sh.get("dir_forward_rays"),
            "dir_forward_fallback_rays": sh.get("dir_fallback_rays"),
            "all_fallback_rays": sh.get("fallback_rays"),
            "dir_backward_calls": sh.get("dir_backward_calls"),
            "dir_backward_rays": sh.get("dir_backward_rays"),
            "upstream_grad_abs": sh.get("dir_bwd_grad_abs"),
            "upstream_grad_sq": sh.get("dir_bwd_grad_sq"),
            "upstream_grad_n": sh.get("dir_bwd_grad_n"),
            "gs_dir_stats": r.get("step_deltas", {}).get("dir_stats") or r.get("shell_before", {}).get("dir_stats"),
            "torch_peak_alloc_mib": r.get("torch_peak_alloc_mib"),
            "process_peak_mib": r.get("process_peak_mib"),
            "params": {},
        }
        for k, v in r.get("params", {}).items():
            rec["params"][k] = {
                "before_sha256": v.get("before_sha256"),
                "after_sha256": v.get("after_sha256"),
                "delta": {kk: vv for kk, vv in v["delta"].items() if kk.startswith("delta_")},
                "raw_grad": {kk: vv for kk, vv in v["raw_grad"].items()
                             if kk in ("shape", "finite", "l2", "abs_sum", "max_abs",
                                       "nonzero_frac")},
                "read_nomutate_sha_match": v.get("read_nomutate_sha_match"),
            }
        if "step_wall_s" in r:
            rec["step_wall_s"] = r["step_wall_s"]
        recs[name] = rec

    steps_logs = {}
    for name in ("deployed", "numpy", "deployed2"):
        p = RES / "validation_copies" / name / "logs/train_SF_steps.jsonl"
        rows = [json.loads(x) for x in p.read_text(encoding="utf8").splitlines() if x.strip()]
        steps_logs[name] = rows
    first_images = {name: rows[0]["images"] for name, rows in steps_logs.items()}
    same_schedule = (first_images["deployed"] == first_images["numpy"] ==
                     first_images["deployed2"])

    pairs = {}
    names = list(RUNS)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            ra, rb = recs[a], recs[b]
            la, lb = ra["loss"], rb["loss"]
            ld = {k: {"a": la[k], "b": lb[k], "diff": lb[k] - la[k],
                      "rel": abs(lb[k] - la[k]) / max(abs(la[k]), 1e-30)}
                  for k in sorted(set(la) | set(lb)) if k in la and k in lb}
            rec = {"loss": ld,
                   "upstream_grad_abs": {"a": ra["upstream_grad_abs"], "b": rb["upstream_grad_abs"],
                                         "diff": rb["upstream_grad_abs"] - ra["upstream_grad_abs"],
                                         "rel": abs(rb["upstream_grad_abs"] - ra["upstream_grad_abs"]) / ra["upstream_grad_abs"]},
                   "arrays": {}}
            for tag in ("sdf", "albedo"):
                pair_arr = {}
                for nm in ("before", "after", "delta", "raw_grad"):
                    pa = RUNS[a]["arrays"] / f"{tag}_{nm}.npy"
                    pb = RUNS[b]["arrays"] / f"{tag}_{nm}.npy"
                    pair_arr[nm] = rel(np.load(str(pa)), np.load(str(pb)))
                rec["arrays"][tag] = pair_arr
            pairs[f"{a}__vs__{b}"] = rec

    # nondeterminism floor from deployed_1 vs deployed_2; numpy vs deployed_2
    floor = pairs["deployed_1__vs__deployed_2"]
    ref_cmp = pairs["numpy_ref__vs__deployed_2"]
    out = {
        "purpose": "§5.13 first training frame (SF arm, u0 copy, identical samples) "
                   "deployed Torch direction VJP vs independent NumPy direction513.reference backend",
        "u0_checkpoint": "third_party/nerf-emitter-main/outputs/synthetic/head_paired_513/u0/sdf-nerfacto/v1/nerfstudio_models/step-000001999.ckpt",
        "u0_sha256": json.loads((RES / "u0_witness.json").read_text(encoding="utf8"))["checkpoint_sha256"],
        "first_step_images_identical": bool(same_schedule),
        "first_step_image_ids": [x["image_idx"] for x in first_images["deployed"]],
        "first_step_render_seeds": [x["render_seed_base"] for x in first_images["deployed"]],
        "runs": recs,
        "pairwise": pairs,
        "nondeterminism_floor_same_backend_deployed1_vs_deployed2": {
            "view_loss_rel": floor["loss"]["view_loss"]["rel"],
            "upstream_grad_abs_rel": floor["upstream_grad_abs"]["rel"],
            "sdf_delta_rel_l1": floor["arrays"]["sdf"]["delta"]["rel_l1"],
            "albedo_delta_rel_l1": floor["arrays"]["albedo"]["delta"]["rel_l1"],
            "sdf_raw_grad_rel_l1": floor["arrays"]["sdf"]["raw_grad"]["rel_l1"],
            "albedo_raw_grad_rel_l1": floor["arrays"]["albedo"]["raw_grad"]["rel_l1"],
        },
        "numpy_ref_vs_deployed2": {
            "view_loss_rel": ref_cmp["loss"]["view_loss"]["rel"],
            "upstream_grad_abs_rel": ref_cmp["upstream_grad_abs"]["rel"],
            "sdf_delta_rel_l1": ref_cmp["arrays"]["sdf"]["delta"]["rel_l1"],
            "albedo_delta_rel_l1": ref_cmp["arrays"]["albedo"]["delta"]["rel_l1"],
            "sdf_raw_grad_rel_l1": ref_cmp["arrays"]["sdf"]["raw_grad"]["rel_l1"],
            "albedo_raw_grad_rel_l1": ref_cmp["arrays"]["albedo"]["raw_grad"]["rel_l1"],
        },
        "note": "Independent same-backend rerun (deployed_1 vs deployed_2) shows full-step "
                "GPU execution nondeterminism at this scale; NumPy reference vs deployed "
                "differences are of the same order, while direct fixed-hit VJP comparison "
                "in validation_vjp513.json is at machine precision (<=1.6e-14). "
                "Validation copies were not official arms and official training started "
                "from the untouched read-only u0.",
    }
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf8")
    print("wrote", OUT)
    print("floor rel view_loss", out["nondeterminism_floor_same_backend_deployed1_vs_deployed2"]["view_loss_rel"])
    print("numpy vs deployed2 rel view_loss", out["numpy_ref_vs_deployed2"]["view_loss_rel"])
    print("floor sdf delta rel_l1", out["nondeterminism_floor_same_backend_deployed1_vs_deployed2"]["sdf_delta_rel_l1"])
    print("numpy sdf delta rel_l1", out["numpy_ref_vs_deployed2"]["sdf_delta_rel_l1"])


if __name__ == "__main__":
    main()
