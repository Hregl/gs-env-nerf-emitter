"""§5.13 consolidated provenance audit of the six formal eval records."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np

ROOT = Path("D:/projPaperNew")
R = ROOT / "results/head_paired_513"
FRAMES = "0004 0016 0028 0041 0054 0066 0078 0091 0104 0116 0128 0141 0154 0166 0178 0191".split()
NOLD_EXPECT = 35.739395916461945
U0_SHA = "e6be301f775c21bee95d7119c33ad79999661187af02385dc63d84caf59fc6da"
DIR_KEY = "6b498afb5eaae0c8411f0a3b12bc5bad2449e9863ea86480a16dc44b82bc7887"


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main():
    out = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "arms": {}, "all_ok": True}
    for arm in ["N", "A", "J", "SF", "SU", "Nold"]:
        e = jload(R / f"eval/{arm}256.json")
        c = jload(R / f"eval/credentials_{arm}.json")
        r = jload(R / f"eval/replay_{arm}.json")
        met = [e["frames"][f]["seeds"][s]["psnr"] for f in FRAMES for s in ("1", "1001")]
        obj = {k: {"max_abs_diff": v.get("max_abs_diff"),
                   "ckpt_shape": v.get("checkpoint_shape"),
                   "loaded_shape": v.get("loaded_shape")}
               for k, v in c.get("object_summary", {}).items()}
        checks = {
            "completed": e.get("completed") is True,
            "frame_set": set(e.get("frames", {})) == set(FRAMES),
            "seed_set": all(set(e["frames"][f]["seeds"]) == {"1", "1001"} for f in FRAMES),
            "groups": all(e["frames"][f]["group"] == [0., 90., 180., 270.][FRAMES.index(f) // 4]
                          for f in FRAMES),
            "nerfq_rule": (e["nerf_queries_total"] > 0 if arm in ("N", "Nold")
                           else e["nerf_queries_total"] == 0),
            "run513_match": e["run513"].get("checkpoint_sha256") == c["checkpoint_sha256"],
            "replay_ckpt_match": r.get("checkpoint_sha256") == e["run513"].get("checkpoint_sha256"),
            "replay_raw_rel_l1_lt_1e-9": r["raw_replay_diff"]["rel_l1"] < 1e-9,
            "replay_den_equal": r["den_replay_diff"]["equal"] is True,
            "replay_psnr_diff_0": abs(r["official_metric_replay_diff"]["psnr"]["diff"]) < 1e-9,
            "object_loaded_matches_ckpt": all(
                (v.get("max_abs_diff") is not None and v["max_abs_diff"] <= 1e-6)
                for v in obj.values()),
            "n_mi_320_new": (c.get("n_mi_updates") == 320 if arm != "Nold"
                             else c.get("n_mi_updates") is None),
            "u0_same_new": (c.get("u0_sha256") == U0_SHA if arm != "Nold"
                            else c.get("u0_sha256") is None),
            "train_seed_42": (c.get("train_seed") == 42 if arm != "Nold"
                              else c.get("train_seed") is None),
        }
        if arm == "Nold":
            checks["nold_mean_expected"] = abs(float(np.mean(met)) - NOLD_EXPECT) < 1e-9
        if arm in ("J", "SF", "SU"):
            checks["dir_key"] = c["direction_model"]["key"] == DIR_KEY
        if arm == "A":
            checks["no_dir"] = c.get("direction_model") is None
        ok = all(checks.values())
        out["all_ok"] &= ok
        out["arms"][arm] = {
            "ok": ok, "checks": checks, "psnr_mean": float(np.mean(met)),
            "nerf_queries_total": e["nerf_queries_total"],
            "checkpoint_sha256": c["checkpoint_sha256"],
            "replay_raw_rel_l1": r["raw_replay_diff"]["rel_l1"],
            "replay_den_rel_l1": r["den_replay_diff"]["rel_l1"],
            "replay_psnr_diff": r["official_metric_replay_diff"]["psnr"]["diff"],
            "object_summary": obj, "query_path": c.get("query_path"),
        }
    p = R / "eval_audit513.json"
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("all_ok", out["all_ok"], "->", p)
    for a, v in out["arms"].items():
        print(a, v["ok"], v["psnr_mean"], v["nerf_queries_total"], v["replay_raw_rel_l1"])


if __name__ == "__main__":
    main()
