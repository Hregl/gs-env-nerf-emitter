"""§3.1 build light B: move only multi-view-validated background Gaussians to
their measured depths, then brightness-match B to A on training surface paths.

Inputs
  A  = fixed-radius near shell (r = 1.5 GL, 4,608 Gaussians, GT-map radiance)
  depth_check.json = accepted emitter localisations (held-out reprojection
      validated, present in >= 2 light-rotation groups, support >= 8 frames,
      median reprojection <= 8 px)

Construction (budgets matched)
  * Gaussian count, radiance, opacity, orientations and the angular extent of
    every Gaussian (from the reference point) are unchanged.
  * Only the lamp Gaussians (radiance luminance > 20) move: each is placed at a
    measured emitter depth along its own shell direction, and its scale is
    multiplied by d / 1.5 so the initial angular size from the reference point
    is identical to A's.
  * Depth assignment is frame-robust: the shell lamp patch and the validated
    emitter set are standardised in their own tangent-plane principal axes and
    each moved Gaussian takes the depth of the nearest validated emitter in that
    standardised space (the two sets are related only by the map/query frame
    convention, whose absolute rotation is not used).
  * The training images and the (zero) radiance-fitting budget are identical
    for A and B.  Brightness matching scales B per channel so its training
    surface-path weighted mean incident RGB equals A's.

Outputs
  results/teapot_gs_near4k_depthB.pt          raw B
  results/teapot_gs_near4k_depthB_matched.pt  B matched to A's incident RGB
  results/teapot_depth_build/build.json       counts, depth range, assignment
                                              error, build wall clock

Usage: python experiments/teapot_depth_build.py
"""
import json
import os
import time

import numpy as np
import torch
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/sdf-nerfacto/v1/config.yml"
CKPTS = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/sdf-nerfacto/v1/nerfstudio_models"
SHELL_A = r"D:/projPaperNew/results/teapot_env_gs_near4k.pt"
DEPTH = r"D:/projPaperNew/results/background_depth/depth_check.json"
OUT_SHELL_B = r"D:/projPaperNew/results/teapot_gs_near4k_depthB.pt"
OUT_SHELL_BM = r"D:/projPaperNew/results/teapot_gs_near4k_depthB_matched.pt"
OUT = r"D:/projPaperNew/results/teapot_depth_build"
C0 = 0.28209479177387814
RADIANCE_MOVE_THR = 20.0
VIEWS = (0, 1, 2, 3, 4)


def tangent_pca(dirs):
    """2-D coordinates of unit directions in their own tangent-plane PCA frame."""
    c = dirs.mean(0)
    c /= np.linalg.norm(c)
    tmp = np.array([0.0, 0.0, 1.0]) if abs(c[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(c, tmp); e1 /= np.linalg.norm(e1)
    e2 = np.cross(c, e1)
    off = dirs - dirs @ c[:, None] * c[None, :]
    uv = np.stack([off @ e1, off @ e2], 1)
    uvc = uv - uv.mean(0)
    w, V = np.linalg.eigh(uvc.T @ uvc)
    order = np.argsort(w)[::-1]
    V = V[:, order]
    return uvc @ V


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    ck = torch.load(SHELL_A, map_location="cpu", weights_only=False)
    centers = ck["centers"].double()
    scales = ck["scales"].double()
    radius = float(ck["meta"]["radius"])
    n = int(centers.shape[0])
    light = (0.5 + C0 * ck["sh"][:, 0, :].double()) * ck["opacities"][:, None].double()
    lum = light.mean(1).numpy()
    dirs = (centers / centers.norm(dim=1, keepdim=True)).numpy()

    dd = json.load(open(DEPTH))["depth_check"]
    # merge accepted centres across rotation groups
    pts = []
    for g, info in dd["groups"].items():
        for r in info["accepted"]:
            pts.append((np.array(r["center"]), r["support"], r["median_reproj_px"], float(g)))
    pts.sort(key=lambda t: -t[1])
    merged = []
    for P, s, e, g in pts:
        for m in merged:
            if np.linalg.norm(m["P"] - P) < 0.05:
                m["members"].append((P, s, e, g))
                m["P"] = np.mean([x[0] for x in m["members"]], 0)
                m["support"] = max(m["support"], s)
                m["err"] = min(m["err"], e)
                m["groups"].add(g)
                break
        else:
            merged.append({"P": P, "members": [(P, s, e, g)], "support": s,
                           "err": e, "groups": {g}})
    emitters = [m for m in merged if m["support"] >= 8 and m["err"] <= 8 and len(m["groups"]) >= 2]
    P = np.stack([m["P"] for m in emitters])
    depths = np.linalg.norm(P, axis=1)
    edirs = P / depths[:, None]
    print(f"validated emitters {len(emitters)}: depth range {depths.min():.3f}-{depths.max():.3f} "
          f"median {np.median(depths):.3f}", flush=True)

    move = np.nonzero(lum > RADIANCE_MOVE_THR)[0]
    print(f"lamp Gaussians (radiance > {RADIANCE_MOVE_THR}): {len(move)} of {n}", flush=True)
    md = dirs[move]
    uv_shell = tangent_pca(md)
    uv_pts = tangent_pca(edirs)
    # standardise both sets, then map the shell coordinates onto the emitter range
    zs = (uv_shell - uv_shell.mean(0)) / np.maximum(uv_shell.std(0), 1e-9)
    zp = (uv_pts - uv_pts.mean(0)) / np.maximum(uv_pts.std(0), 1e-9)
    mapped = zs * uv_pts.std(0) + uv_pts.mean(0)
    assign, assign_err = [], []
    for q in mapped:
        d = np.linalg.norm(uv_pts - q, axis=1)
        k = int(np.argmin(d))
        assign.append(k); assign_err.append(float(d[k]))
    moved_depths = depths[np.array(assign)]

    b = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in ck.items()}
    c2 = centers.clone()
    s2 = scales.clone()
    for i, k in enumerate(move):
        d = float(moved_depths[i])
        c2[k] = torch.tensor(dirs[k] * d, dtype=torch.float64)
        s2[k] = scales[k] * (d / radius)
    b["centers"] = c2.float(); b["scales"] = s2.float()
    meta = dict(ck.get("meta") or {})
    meta.update({"source": "near shell A with the validated lamp Gaussians moved to measured depths",
                 "base_checkpoint": os.path.abspath(SHELL_A),
                 "depth_source": os.path.abspath(DEPTH),
                 "n_moved": int(len(move)), "radiance_threshold": RADIANCE_MOVE_THR,
                 "depth_range": [float(depths.min()), float(depths.max())],
                 "depth_median": float(np.median(depths)),
                 "n_validated_emitters": int(len(emitters)),
                 "angular_size_matching": "scale *= d / radius"})
    b["meta"] = meta
    torch.save(b, OUT_SHELL_B)
    print(f"wrote {OUT_SHELL_B} ({time.time()-t0:.1f}s)", flush=True)

    # ---- brightness matching on training surface paths (same paths for A and B)
    import drjit as dr
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from pathlib import Path
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(CKPTS); cfg.load_step = 1999
    cfg.pipeline.env_map_path = None; cfg.pipeline.gs_env_checkpoint = None
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment()
    env.set_guiding_weight(mi.Float(1.0))
    cams = pipeline.datamanager.mi_train_dataset.cameras
    s = float(pipeline.scene_scale)

    def load(path):
        c = torch.load(path, map_location="cpu", weights_only=False)
        gs = GaussianEnv(*(c[k].double().to("cuda") for k in
                           ("centers", "scales", "quats", "opacities", "sh")))
        return gs, c

    a_gs, _ = load(SHELL_A)
    b_gs, _ = load(OUT_SHELL_B)

    def shell_query(gs):
        idx_s = AngularIndex(gs, (0.0, 0.0, 0.0), radius, 0.6, support="sigma3")
        qc = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                         candidate_k=min(idx_s.k_bin, max(64, idx_s.k_req)))
        return qc, idx_s

    qcfg_a, idx_a = shell_query(a_gs)
    qcfg_b, idx_b = shell_query(b_gs)
    env.set_gs(a_gs, qcfg_a, s, idx_a)

    paths = []
    for v in VIEWS:
        sensor = pipeline.get_mi_sensor(cams, v)
        pre = os.path.join(OUT, f"v{v:02d}_dump_")
        for f in os.listdir(OUT):
            if f.startswith(f"v{v:02d}_dump_") and f.endswith(".npz"):
                os.remove(os.path.join(OUT, f))
        os.environ["HL_DUMP"] = pre
        render_aggregate(scene, sensor=sensor, spp=1, spp_per_batch=1, seed=0)
        zs_ = [np.load(os.path.join(OUT, f)) for f in sorted(os.listdir(OUT))
               if f.startswith(f"v{v:02d}_dump_") and f.endswith(".npz")]
        Pth = np.concatenate([z["p"] for z in zs_], 0).astype(np.float64)
        W = np.concatenate([z["wi"] for z in zs_], 0).astype(np.float64)
        WT = np.concatenate([z["w"] for z in zs_], 0).astype(np.float64)
        ins = ((Pth >= 0) & (Pth <= 1)).all(1)
        paths.append((Pth[ins], W[ins], WT[ins]))
        print(f"view {v}: {int(ins.sum())} surface paths", flush=True)
    os.environ.pop("HL_DUMP", None)

    def eval_light(shell, qc, ix, Pth, W):
        env.set_gs(shell, qc, s, ix)
        outs = []
        for st in range(0, len(Pth), 50000):
            en = min(st + 50000, len(Pth))
            si = mi.SurfaceInteraction3f()
            si.wi = mi.Vector3f(*[W[st:en, k].astype(np.float32) for k in range(3)])
            si.p = mi.Point3f(*[Pth[st:en, k].astype(np.float32) for k in range(3)])
            with torch.no_grad():
                outs.append(np.asarray(dr.migrate(dr.detach(env.eval(si)),
                                                  dr.AllocType.Host)).reshape(-1, 3))
        return np.concatenate(outs, 0)

    tot = 0.0
    num = {"A": np.zeros(3), "B": np.zeros(3)}
    unw = {"A": np.zeros(3), "B": np.zeros(3)}
    n_all = 0
    for v, (Pth, W, WT) in enumerate(paths):
        w = WT.mean(1)
        LA = eval_light(a_gs, qcfg_a, idx_a, Pth, W)
        LB = eval_light(b_gs, qcfg_b, idx_b, Pth, W)
        num["A"] += (w[:, None] * LA).sum(0); num["B"] += (w[:, None] * LB).sum(0)
        tot += float(w.sum())
        unw["A"] += LA.sum(0); unw["B"] += LB.sum(0); n_all += len(Pth)
    MA = num["A"] / tot; MB = num["B"] / tot
    ratio = MA / np.maximum(MB, 1e-12)
    print("weighted mean incident RGB A", np.round(MA, 6))
    print("weighted mean incident RGB B", np.round(MB, 6))
    print("A/B per-channel ratio", np.round(ratio, 6))

    bm = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()}
    with torch.no_grad():
        r = (0.5 + C0 * b["sh"][:, 0, :].double()) * torch.tensor(ratio, dtype=torch.float64)
        bm["sh"] = ((r - 0.5) / C0).float().unsqueeze(1)
    mm = dict(meta)
    mm.update({"source": "B raw scaled per channel to A's training surface-path weighted mean incident RGB",
               "scale_per_channel": [float(x) for x in ratio],
               "mean_incident_rgb_A": MA.tolist(), "mean_incident_rgb_B": MB.tolist(),
               "base_checkpoint": os.path.abspath(OUT_SHELL_B)})
    bm["meta"] = mm
    torch.save(bm, OUT_SHELL_BM)
    json.dump({"n_moved": int(len(move)), "moved_index": [int(i) for i in move],
               "moved_depth": [float(x) for x in moved_depths],
               "depth_range": [float(depths.min()), float(depths.max())],
               "depth_median": float(np.median(depths)),
               "n_validated_emitters": int(len(emitters)),
               "emitters": [{"P": m["P"].tolist(), "depth": float(np.linalg.norm(m["P"])),
                             "support": int(m["support"]), "err_px": float(m["err"]),
                             "groups": sorted(m["groups"])} for m in emitters],
               "assignment_error_tangent": [float(x) for x in assign_err],
               "scale_per_channel": [float(x) for x in ratio],
               "mean_incident_rgb_A": MA.tolist(), "mean_incident_rgb_B": MB.tolist(),
               "unweighted_mean_rgb_A": (unw["A"] / n_all).tolist(),
               "unweighted_mean_rgb_B": (unw["B"] / n_all).tolist(),
               "n_paths": int(n_all), "timing_s": float(time.time() - t0),
               "shell_B": os.path.abspath(OUT_SHELL_B),
               "shell_B_matched": os.path.abspath(OUT_SHELL_BM)},
              open(os.path.join(OUT, "build.json"), "w"), indent=2)
    print("wrote", OUT_SHELL_BM, f"total {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
