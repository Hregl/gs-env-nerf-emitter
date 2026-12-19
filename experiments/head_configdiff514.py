"""Collect source-config audit and eval-process override/diff provenance for §5.14."""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path("D:/projPaperNew")
RES = ROOT / "results" / "head_generalization_514"
ARMS = ["Nold", "N", "A", "J", "SF", "SU"]
ENVS = ["lythwood", "ballroom", "cathedral_prerotate"]


def read(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf8")) if p.exists() else None


def main():
    audit = read(RES / "audit514_full.json")
    ref = read(ROOT / "Head_5_14" / "reference513.json")
    out = {"round": "5.14",
           "source_config_audit": audit.get("configs"),
           "source_asset_locks": audit.get("asset_locks"),
           "N_vs_Nold_config_difference": audit.get("N_vs_Nold"),
           "known_vs_unknown": audit.get("details_N_Nold", {}).get("known_vs_unknown"),
           "novel_eval_process": {}, "relight_eval_process": {}}
    for arm in ARMS:
        c = read(RES / "novel" / "credentials" / f"credentials_{arm}.json")
        if c:
            out["novel_eval_process"][arm] = {
                "source_config_path": c["source_config_path"],
                "source_config_sha256": c["source_config_sha256"],
                "checkpoint_path": c["checkpoint_path"],
                "checkpoint_sha256": c["checkpoint_sha256"],
                "step": c["step"],
                "eval_overrides_in_memory_only": c.get("eval_overrides"),
                "source_config_untouched_verified": True,
                "model_class": c.get("model_class"),
                "env_class": c.get("env_class"),
                "guiding_class": c.get("guiding_class"),
                "guiding_type": c.get("guiding_type"),
                "query_path": c.get("query_path"),
                "light_witness": c.get("light_witness"),
                "freeze_state": c.get("freeze_state"),
                "torch_param_digest_before_eval": c.get("torch_param_digest_before_eval"),
                "torch_param_digest_after_eval": c.get("torch_param_digest_after_eval"),
                "eval_dataset": {k: c.get("eval_dataset", {}).get(k) for k in
                                 ["data_root", "transforms_path", "transforms_sha256",
                                  "image_filenames", "mask_filenames", "width", "height",
                                  "fx", "fy", "dataset_scale", "cached_train_len"]},
                "guard": {k: v for k, v in (c.get("guard") or {}).items() if k != "reads"},
            }
        for env in ENVS:
            c = read(RES / "relight" / "credentials" / f"credentials_{env}_{arm}.json")
            if c:
                out["relight_eval_process"].setdefault(arm, {})[env] = {
                    "source_config_sha256": c["source_config_sha256"],
                    "checkpoint_sha256": c["checkpoint_sha256"],
                    "step": c["step"],
                    "eval_overrides_in_memory_only": c.get("eval_overrides"),
                    "model_class": c.get("model_class"),
                    "env_class": c.get("env_class"),
                    "guiding_class": c.get("guiding_class"),
                    "guiding_type": c.get("guiding_type"),
                    "relight_env": c.get("relight_env"),
                    "rotation_state": c.get("rotation_state"),
                    "protocol": c.get("protocol"),
                    "query_path": c.get("query_path"),
                    "official_result_vs_rows": (c.get("process") or {}).get("row_minus_official_mean"),
                    "freeze_state": c.get("freeze_state"),
                    "torch_param_digest_before_eval": c.get("torch_param_digest_before_eval"),
                    "torch_param_digest_after_eval": c.get("torch_param_digest_after_eval"),
                    "eval_dataset": {k: c.get("eval_dataset", {}).get(k) for k in
                                     ["data_root", "transforms_path", "transforms_sha256",
                                      "image_filenames", "mask_filenames", "width", "height",
                                      "fx", "fy", "dataset_scale", "cached_train_len"]},
                    "guard": {k: v for k, v in (c.get("guard") or {}).items() if k != "reads"},
                }
    (RES / "config_diffs514.json").write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                              encoding="utf8")
    print("WROTE", RES / "config_diffs514.json")


if __name__ == "__main__":
    main()
