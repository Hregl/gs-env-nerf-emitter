"""Replay the brightest per-path values with and without the per-camera
environment rotation, and with guiding weight 1 vs the dumped value.

The integrator dump records world-space (p, wi).  During rendering the rotater
sets the environment's to_world to translate(0.5) rotate(y, angle) translate(-0.5)
for the current camera (Rotater.apply_sdf_scene).  This script:

  1. loads the baseline pipeline,
  2. takes the top dumped paths (world p, wi, and the dumped Le / op rgb),
  3. evaluates env.eval(si) three ways:
       a) default to_world (what an offline query does),
       b) to_world = the view's rotation (angle printed by the rot-map line),
          guiding weight 1,
       c) same as (b) with the guiding weight taken from the op dump;
  4. prints the values next to the dump's Le and the op's network rgb.

Usage: python experiments/teapot_1128_replay.py [view] [angle]
"""
import json
import os
import sys

import numpy as np
import torch
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2/sdf-nerfacto/v1/config.yml"
DUMP = r"D:/projPaperNew/results/teapot_1128_trace"
VIEW = int(sys.argv[1]) if len(sys.argv) > 1 else 19
ANGLE = float(sys.argv[2]) if len(sys.argv) > 2 else 270.0
OUT = os.path.join(DUMP, f"replay_v{VIEW}.json")


def H(x):
    import drjit as dr
    return np.array(dr.migrate(dr.detach(x), dr.AllocType.Host))


def f_p(p):
    return np.stack([p[:, 2], p[:, 1], 1.0 - p[:, 0]], 1)


def f_v(v):
    return np.stack([v[:, 2], v[:, 1], -v[:, 0]], 1)


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup

    A = [np.load(os.path.join(DUMP, f)) for f in sorted(os.listdir(DUMP))
         if f.startswith("hl_") and f.endswith(".npz")]
    B = [np.load(os.path.join(DUMP, f)) for f in sorted(os.listdir(DUMP))
         if f.startswith("op_") and f.endswith(".npz")]
    P = np.concatenate([a["p"] for a in A], 0).astype(np.float64)
    W = np.concatenate([a["wi"] for a in A], 0).astype(np.float64)
    L = np.concatenate([a["Le"] for a in A], 0).astype(np.float64)
    WT = np.concatenate([a["w"] for a in A], 0).astype(np.float64)
    O = np.concatenate([b["o"] for b in B], 0).astype(np.float64).reshape(-1, 3)
    V = np.concatenate([b["v"] for b in B], 0).astype(np.float64).reshape(-1, 3)
    G = np.concatenate([b["rgb"] for b in B], 0).astype(np.float64).reshape(-1, 3)
    GW = np.concatenate([np.asarray(b["gw"]).reshape(-1) for b in B], 0).astype(np.float64)
    N = np.concatenate([np.asarray(b["near"]).reshape(-1) for b in B], 0).astype(np.float64)

    from scipy.spatial import cKDTree
    key = np.concatenate([O + N[:, None] * V, V / 4], 1)
    keyq = np.concatenate([f_p(P), f_v(-W) / 4], 1)
    d, i = cKDTree(key.astype(np.float32)).query(keyq.astype(np.float32), workers=-1)
    ok = d < 2e-4
    print(f"matched {int(ok.sum())}/{len(P)}; median {np.median(d):.2e}; "
          f"guiding weight unique {np.unique(np.round(GW, 5))[:6]}")

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.pipeline.gs_env_checkpoint = None
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    env = pipeline.sdf_scene.environment()
    print("default to_world:", np.round(np.array(env.world_transform().matrix)[0], 4).tolist())

    def eval_si(r, gw_val):
        env.set_guiding_weight(mi.Float(gw_val))
        si = mi.SurfaceInteraction3f()
        si.p = mi.Point3f(*[float(v) for v in P[r]])
        si.wi = mi.Vector3f(*[float(v) for v in W[r]])
        with torch.no_grad():
            return H(env.eval(si)).reshape(-1).tolist()

    order = np.argsort(-L.max(1))[:6]
    rows = []
    CI = int(np.round(NaN_CI)) if "NaN_CI" in globals() else int(np.asarray(B[0]["ci"]).reshape(-1)[0])
    print("op camera_idx:", CI, "| emitter camera_idx:", env.camera_idx,
          "| rotater:", getattr(pipeline.rotater, "enabled", None))
    T = mi.Transform4f.translate(0.5).rotate(axis=mi.Vector3f(0, 1, 0), angle=ANGLE).translate(-0.5)
    params = mi.traverse(env)
    for r in order:
        j = int(i[r]) if ok[r] else -1
        row = {"path": int(r), "p": np.round(P[r], 4).tolist(), "wi": np.round(W[r], 4).tolist(),
               "Le_dump": np.round(L[r], 3).tolist(),
               "net_rgb_op": np.round(G[j], 3).tolist() if j >= 0 else None,
               "gw_op": float(GW[j]) if j >= 0 else None}
        for rot, ci, key in ((False, 0, "identity_ci0"), (False, CI, "identity_ciX"),
                             (True, 0, "rotated_ci0"), (True, CI, "rotated_ciX")):
            params["to_world"] = T if rot else mi.Transform4f()
            params.update()
            env.set_camera_idx(ci)
            row[key] = np.round(eval_si(r, 1.0), 3).tolist()
            if key == "rotated_ciX":
                row["rotated_ciX_gw_op"] = np.round(eval_si(r, row["gw_op"] or 1.0), 3).tolist()
        params["to_world"] = mi.Transform4f()
        params.update()
        env.set_camera_idx(0)
        rows.append(row)
        print(json.dumps(row))

    # rotated whole-field agreement
    params = mi.traverse(env)
    params["to_world"] = T
    params.update()
    env.set_camera_idx(CI)
    idx = np.random.default_rng(0).choice(len(P), min(20000, len(P)), replace=False)
    outs = []
    env.set_guiding_weight(mi.Float(1.0))
    for st in range(0, len(idx), 5000):
        sub = idx[st:st + 5000]
        si = mi.SurfaceInteraction3f()
        si.p = mi.Point3f(*[P[sub, k].astype(np.float32) for k in range(3)])
        si.wi = mi.Vector3f(*[W[sub, k].astype(np.float32) for k in range(3)])
        with torch.no_grad():
            outs.append(H(env.eval(si)).reshape(-1, 3))
    Lr = np.concatenate(outs, 0)
    ref = L[idx]
    print(f"rotated replay vs dump on {len(idx)} paths: relL1 "
          f"{np.abs(Lr - ref).mean() / np.abs(ref).mean():.3e} max abs "
          f"{np.abs(Lr - ref).max():.3e}")
    out = {"view": VIEW, "angle": ANGLE, "rows": rows,
           "replay_relL1": float(np.abs(Lr - ref).mean() / np.abs(ref).mean())}
    json.dump(out, open(OUT, "w"), indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
