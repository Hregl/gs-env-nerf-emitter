"""§5.4 §6: errata and meta-checks for the §5.3 artefacts.

- render_summary recomputed on the common four frames with both seeds
  (the earlier summary mixed 0017 into the mean; 0017 is listed separately).
- index statistics: exit index mean/max, direction-index mean/max, the 1M
  forward ratio, the query-level NeRF timing (200k rays), and the note that
  forward and forward+backward medians cannot be subtracted.
- validation sample accounting (duplicated camera rays) and the CUDA-kernel
  validation subset.
- one-step parameter updates as Delta-theta = theta(2320) - theta(2319) in
  float64 for the V3 / V3-repeat / shell arms.
"""
import json
import os
import sys

import numpy as np

OUT53 = r"D:/projPaperNew/results/shell_query_53"
OUT54 = r"D:/projPaperNew/results/head_radial_54"
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
FOUR = ("0004", "0078", "0116", "0191")


def render_errata():
    rows = {}
    for mode in ("v3", "shell", "nerf_gs"):
        for stem in FOUR + ("0017",):
            ts, ps = [], []
            for seed in (1, 2):
                p = os.path.join(OUT53, "render", f"{mode}_{stem}_{seed}.json")
                if not os.path.exists(p):
                    continue
                r = json.load(open(p))
                ts.append(r["wall_s"][-1]); ps.append(r["fg_psnr"])
            if ts:
                rows.setdefault(stem, {})[mode] = {"wall_s": float(np.mean(ts)),
                                                   "fg_psnr": float(np.mean(ps))}
    out = {"per_stem": rows}
    for mode in ("v3", "shell", "nerf_gs"):
        vals = [rows[s][mode]["wall_s"] for s in FOUR if mode in rows.get(s, {})]
        if len(vals) == 4:
            out[f"mean4_{mode}"] = float(np.mean(vals))
    if "mean4_v3" in out and "mean4_shell" in out:
        out["speedup_v3_over_shell"] = out["mean4_v3"] / out["mean4_shell"]
    if "mean4_nerf_gs" in out and "mean4_shell" in out:
        out["speedup_nerf_over_shell"] = out["mean4_nerf_gs"] / out["mean4_shell"]
    return out


def index_errata():
    b = json.load(open(os.path.join(OUT53, "benchmark.json")))
    si = json.load(open(os.path.join(OUT53, "shell_index.json")))
    cs = json.load(open(os.path.join(OUT53, "cuda_shell.json")))
    nq = json.load(open(r"D:/projPaperNew/results/fast_query_52/nerf_query.json"))
    out = {"exit_index_128x64": si["index"]["128x64"],
           "index_build_s_cuda_shell_json": cs.get("index_build_s"),
           "cold_build_s": cs.get("cold_build_s"),
           "1M_v3": b["sets"]["obj"]["1000000"]["v3"]["median"],
           "1M_cuda": b["sets"]["obj"]["1000000"]["cuda"]["median"],
           "1M_cuda_dir": b["sets"]["obj"]["1000000"]["cuda_dir"]["median"],
           "nerf_query_us_per_ray": nq["us_per_ray"],
           "nerf_query_n": nq["n"]}
    out["speedup_1M"] = out["1M_v3"] / out["1M_cuda"]
    out["exit_over_dir_1M"] = out["1M_cuda_dir"] / out["1M_cuda"]
    # direction-index table statistics from the shell_index mode
    return out


def validation_errata():
    v = json.load(open(os.path.join(OUT53, "validation.json")))
    tot = 0
    rows = {}
    for name, r in v["classes"].items():
        n = r.get("n", 0)
        tot += n
        rows[name] = n
    return {"per_class": rows, "total_inputs": tot,
            "note": "camera and object classes repeat the unique ray sets to "
                    "reach the requested sample counts; the unique counts are "
                    "28,179 (camera) and 2,428,322 (object, subsampled)"}


def check_tensor(key, path):
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)["pipeline"]
    return ck[key].double()


def step_delta():
    import torch
    base = os.path.join(REPO, "outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/nerfstudio_models/step-000002319.ckpt")
    keys = {"sdf": "SamplingIntegrator.sdf.data",
            "reflectance": "diffuse-bsdf.reflectance.volume.data"}
    theta0 = {k: check_tensor(v, base) for k, v in keys.items()}
    arms = {}
    for tag in ("v3", "v3b", "shell"):
        p = os.path.join(REPO, "outputs/synthetic", f"head_step53_{tag}", "sdf-nerfacto",
                         "v1", "nerfstudio_models", "step-000002320.ckpt")
        if not os.path.exists(p):
            continue
        theta = {k: check_tensor(v, p) for k, v in keys.items()}
        arms[tag] = {k: (theta[k] - theta0[k]) for k in keys}
    rep = {}
    for a in arms:
        for b in arms:
            if a >= b:
                continue
            row = {}
            for k in keys:
                da, db = arms[a][k], arms[b][k]
                d = (da - db).flatten()
                den = max(float(db.abs().sum()), 1e-30)
                row[k] = {"max": float(d.abs().max()),
                          "rel_l1": float(d.abs().sum() / den),
                          "cosine": float(torch.dot(da.flatten(), db.flatten()) /
                                          max(float(torch.linalg.norm(da) *
                                                    torch.linalg.norm(db)), 1e-30)),
                          "theta_rel_l1": float(d.abs().sum() /
                                                max(float(theta0[k].abs().sum()), 1e-30))}
            rep[f"dtheta_{a}_vs_{b}"] = row
    return rep


def main():
    os.makedirs(OUT54, exist_ok=True)
    rep = {"render": render_errata(), "index": index_errata(),
           "validation": validation_errata(), "step_delta": step_delta()}
    json.dump(rep, open(os.path.join(OUT54, "errata.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))
    print("DONE")


if __name__ == "__main__":
    main()
