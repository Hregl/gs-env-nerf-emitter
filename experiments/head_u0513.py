"""§5.13 u0 pretrain/start witness verification and common-start audits.

Does not train or mutate the shared read-only u0. Checks the witness checkpoint,
sidecar (Mitsuba Adam moments/EMA/RNG/seed), config protocol, initial object
parameter hashes, and (when present) every arm's common-start witness.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys
from pathlib import Path

ROOT = Path("D:/projPaperNew")
REPO = ROOT / "third_party/nerf-emitter-main"
RES = ROOT / "results/head_paired_513"
LOGS = RES / "logs"
OUT_ROOT = REPO / "outputs/synthetic/head_paired_513"
U0_DIR = OUT_ROOT / "u0/sdf-nerfacto/v1"
U0_CKPT_DIR = U0_DIR / "nerfstudio_models"


def sha(a):
    if isinstance(a, Path):
        h = hashlib.sha256()
        with open(a, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        return h.hexdigest()
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-plan", action="store_true")
    ap.add_argument("--arms", nargs="*", default=["N", "SF", "SU", "J", "A"])
    args = ap.parse_args()
    wit = json.loads((RES / "u0_witness.json").read_text(encoding="utf8"))
    ck = Path(wit["checkpoint"])
    sc = Path(wit["sidecar"]["path"])
    rec = {"utc": None, "u0_witness": str(RES / "u0_witness.json"),
           "checks": {}, "arm_start": {}}
    import time
    rec["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rec["checks"]["ckpt_exists"] = ck.exists()
    rec["checks"]["ckpt_sha_match"] = (sha(ck) == wit["checkpoint_sha256"])
    rec["checks"]["ckpt_bytes_match"] = (ck.stat().st_size == wit["checkpoint_bytes"])
    rec["checks"]["sidecar_exists"] = sc.exists()
    rec["checks"]["sidecar_bytes_match"] = (sc.stat().st_size == wit["sidecar"]["bytes"])
    import torch
    scp = torch.load(str(sc), map_location="cpu", weights_only=False)
    rec["sidecar"] = {
        "step": scp.get("step"),
        "pipeline_seed": scp.get("pipeline_seed"),
        "opt_t": scp.get("opt_t"), "opt_lr": scp.get("opt_lr"),
        "opt_state_keys": sorted(scp.get("opt_state", {}).keys()),
        "opt_state_abs_sum": {k: float(__import__("numpy").abs(v[0]).sum() + __import__("numpy").abs(v[1]).sum())
                              for k, v in scp.get("opt_state", {}).items()},
        "vars": {k: {"mean_is_none": v.get("mean") is None,
                     "shape": v.get("shape"),
                     "regularizer_weight": v.get("regularizer_weight"),
                     "initial_lr": v.get("initial_lr")}
                 for k, v in scp.get("vars", {}).items()},
        "gen_states": len(scp.get("gen_states", [])),
    }
    rec["checks"]["sidecar_step_1999"] = (scp.get("step") == 1999)
    rec["checks"]["sidecar_lr_protocol"] = (
        abs(scp["opt_lr"].get("SamplingIntegrator.sdf.data", -1) - 0.003) < 1e-12 and
        abs(scp["opt_lr"].get("diffuse-bsdf.reflectance.volume.data", -1) - 0.02) < 1e-12)
    rec["checks"]["sidecar_t_zero"] = all(int(v) == 0 for v in scp.get("opt_t", {}).values())
    rec["checks"]["sidecar_means_none_at_u0"] = all(
        v.get("mean") is None for v in scp.get("vars", {}).values())
    rec["checks"]["sidecar_gen_states_3"] = (len(scp.get("gen_states", [])) == 3)
    ckobj = torch.load(str(ck), map_location="cpu", weights_only=False)
    st = ckobj["pipeline"]
    rec["ckpt"] = {
        "step": ckobj.get("step"),
        "state_keys": sorted(st.keys()),
        "initial_hash": {
            "SamplingIntegrator.sdf.data": sha(st["SamplingIntegrator.sdf.data"].numpy()),
            "diffuse-bsdf.reflectance.volume.data": sha(st["diffuse-bsdf.reflectance.volume.data"].numpy()),
        },
        "shapes": {k: list(st[k].shape) for k in (
            "SamplingIntegrator.sdf.data", "diffuse-bsdf.reflectance.volume.data")
            if k in st},
    }
    rec["checks"]["ckpt_step_1999"] = (ckobj.get("step") == 1999)
    # Config protocol audit: parse the saved YAML text without importing
    # Mitsuba/CUDA (so this audit can run while training owns the GPU).
    txt = Path(wit["config_path"]).read_text(encoding="utf8")
    import re
    def find_line(pat, flags=re.M):
        m = re.search(pat, txt, flags)
        return None if m is None else m.group(1).strip()
    top = {
        "experiment_name": find_line(r"^experiment_name: (.+)$"),
        "method_name": find_line(r"^method_name: (.+)$"),
        "max_num_iterations": find_line(r"^max_num_iterations: (.+)$"),
        "load_mi_var": find_line(r"^load_mi_var: (.+)$"),
        "machine_seed": find_line(r"^machine: .*\n(?:  .+\n)*?  seed: (.+)$"),
    }
    pipe = {
        "takeover_step": find_line(r"^  takeover_step: (.+)$"),
        "load_mean_step": find_line(r"^  load_mean_step: (.+)$"),
        "mi_opt_config_name": find_line(r"^  mi_opt_config_name: (.+)$"),
        "no_update_nerf": find_line(r"^  no_update_nerf: (.+)$"),
        "gs_env_checkpoint": find_line(r"^  gs_env_checkpoint: (.+)$"),
        "load_voxel_path": find_line(r"^  load_voxel_path: (.+)$"),
        "albedo_override": find_line(r"^  albedo_override: (.+)$"),
        "roughness_override": find_line(r"^  roughness_override: (.+)$"),
        "spp": find_line(r"^  spp: (.+)$"),
        "spp_per_batch": find_line(r"^  spp_per_batch: (.+)$"),
        "primal_spp_mult": find_line(r"^  primal_spp_mult: (.+)$"),
        "override_trainer_config": find_line(r"^  override_trainer_config: (.+)$"),
    }
    dp = {
        "class": find_line(r"^    dataparser: !!python/object:nerfstudio\.data\.dataparsers\.instant_ngp_dataparser\.(\w+)$"),
        "data": find_line(r"^    dataparser: .*\n(?:      .+\n)*?      data: .*\n((?:      - .*\n)+)"),
        "load_mask": find_line(r"^    dataparser: .*\n(?:      .+\n)*?      load_mask: (.+)$"),
    }
    rec["config"] = {"path": wit["config_path"],
                     "sha256": sha(Path(wit["config_path"])),
                     "top": top, "pipeline": pipe, "dataparser": dp}
    rec["checks"]["config_protocol"] = bool(
        top["method_name"] == "sdf-nerfacto"
        and top["max_num_iterations"] == "2320"
        and top["load_mi_var"] == "true"
        and top["machine_seed"] == "42"
        and pipe["takeover_step"] == "2000"
        and pipe["load_mean_step"] == "2319"
        and pipe["mi_opt_config_name"] == "diffuse-12-relativemaxl1-hqq"
        and pipe["load_voxel_path"] == "null"
        and pipe["albedo_override"] == "null"
        and pipe["roughness_override"] == "null"
        and pipe["no_update_nerf"] == "false"
        and pipe["spp_per_batch"] == "256"
        and pipe["primal_spp_mult"] == "null"
        and pipe["override_trainer_config"] == "true"
        and dp["class"] == "InstantNGPDataParserConfig"
        and dp["load_mask"] == "true")
    rec["checks"]["config_sha_match_witness"] = (
        sha(Path(wit["config_path"])) == wit.get("config_sha256"))
    # Arm common-start witnesses
    for arm in args.arms:
        p = LOGS / f"train_{arm}_start.json"
        if not p.exists():
            rec["arm_start"][arm] = {"present": False}
            continue
        s = json.loads(p.read_text(encoding="utf8"))
        u0copy = Path(s.get("u0_checkpoint", ""))
        # start witness u0_checkpoint points shared for fresh; actual arm copy path may be arm ckpt dir
        arm_u0 = (OUT_ROOT / arm / "sdf-nerfacto/v1/nerfstudio_models/step-000001999.ckpt")
        arm_u0_sha = sha(arm_u0) if arm_u0.exists() else None
        rec["arm_start"][arm] = {
            "present": True, "loaded_step": s.get("loaded_step"),
            "mi_step_1999": s.get("mi_step_1999"),
            "lr": s.get("lr"), "t": s.get("t"),
            "params_sha256_start": {k: v.get("sha256") for k, v in s.get("params_sha256_start", {}).items()},
            "matches_u0_initial_hash": all(
                s.get("params_sha256_start", {}).get(k, {}).get("sha256") ==
                rec["ckpt"]["initial_hash"].get(k) for k in rec["ckpt"]["initial_hash"]),
            "u0_checkpoint_witness_sha": s.get("u0_checkpoint_sha256"),
            "arm_isolated_u0_sha": arm_u0_sha,
            "arm_isolated_u0_matches": (arm_u0_sha == wit["checkpoint_sha256"]),
            "config_sha256": s.get("config_sha256"),
            "schedule_sha256": s.get("schedule_sha256"),
            "dir_backend": s.get("dir_backend"),
        }
    rec["all_checks_ok"] = all(bool(v) for v in rec["checks"].values())
    out = RES / "u0_verification.json"
    out.write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n", encoding="utf8")
    print("u0 all_checks_ok", rec["all_checks_ok"], "->", out)
    for arm, a in rec["arm_start"].items():
        print("arm", arm, "present", a.get("present"),
              "initial_match", a.get("matches_u0_initial_hash"),
              "u0_copy_match", a.get("arm_isolated_u0_matches"))
    if not rec["all_checks_ok"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
