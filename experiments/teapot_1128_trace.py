"""Locate where the per-path 112.8 first appears (view 19, spp 1, seed 0).

Two dumps from one unmodified render:
  A) integrator (HL_DUMP, reparam_split_light.evaluate_light): world (p, wi),
     path weight w before the light multiply, and Le = env.eval(si);
  B) op (HL_OP_DUMP, nerf_emitter_op.ns_render_ray): canonical guide_o,
     guide_v, near, and the RGB returned by the network
     (pipeline.model.get_rgb_for_camera_ray_bundle).
The op's network origin is guide_o + near*guide_v.  The script reconstructs
that ray from each A entry (world2cam -> (x*2-1)*scene_scale -> mi2gl_left) and
matches it to B, then prints the per-path chain for the brightest paths, plus a
same-process replay of the brightest path through env.eval().

Usage: python experiments/teapot_1128_trace.py [view]
"""
import json
import os
import sys

import numpy as np
import torch
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2/sdf-nerfacto/v1/config.yml"
OUT = r"D:/projPaperNew/results/teapot_1128_trace"
VIEW = int(sys.argv[1]) if len(sys.argv) > 1 else 19
SPP = 1
SEED = 0


def H(x):
    import drjit as dr
    return np.array(dr.migrate(dr.detach(x), dr.AllocType.Host))


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    os.makedirs(OUT, exist_ok=True)
    os.environ["HL_DUMP"] = os.path.join(OUT, "hl")
    os.environ["HL_OP_DUMP"] = os.path.join(OUT, "op")
    for _f in os.listdir(OUT):
        if _f.endswith(".npz"):
            os.remove(os.path.join(OUT, _f))

    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.pipeline.gs_env_checkpoint = None
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment()
    print("environment class:", type(env).__module__ + "." + type(env).__name__,
          "| m_scale", float(env.m_scale), "skip", float(env.skip_distance),
          "outside_only", bool(env.outside_only), "camera_idx", env.camera_idx)

    sensor = pipeline.get_mi_sensor(pipeline.datamanager.mi_train_dataset.cameras, VIEW)
    img = render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=SPP, seed=SEED)
    print("render done.")

    A = [np.load(os.path.join(OUT, f)) for f in sorted(os.listdir(OUT))
         if f.startswith("hl_") and f.endswith(".npz")]
    B = [np.load(os.path.join(OUT, f)) for f in sorted(os.listdir(OUT))
         if f.startswith("op_") and f.endswith(".npz")]
    P = np.concatenate([a["p"] for a in A], 0).astype(np.float64)
    W = np.concatenate([a["wi"] for a in A], 0).astype(np.float64)
    L = np.concatenate([a["Le"] for a in A], 0).astype(np.float64)
    WT = np.concatenate([a["w"] for a in A], 0).astype(np.float64)
    BO = np.concatenate([b["o"] for b in B], 0).astype(np.float64).reshape(-1, 3)
    BV = np.concatenate([b["v"] for b in B], 0).astype(np.float64).reshape(-1, 3)
    BG = np.concatenate([b["rgb"] for b in B], 0).astype(np.float64).reshape(-1, 3)
    BN = np.concatenate([np.asarray(b["near"]).reshape(-1) for b in B], 0).astype(np.float64)
    print(f"integrator paths {len(P)} ({len(A)} files); op calls {len(B)}, rays {len(BO)}")
    print(f"Le max {L.max():.3f} mean {L.mean():.3f}; network mean {BG.mean():.3f}")

    w2c = env.world_transform().inverse()
    s = float(pipeline.scene_scale)
    M = pipeline.torch_mi2gl_left.cpu().numpy().astype(np.float64)
    pP = mi.Point3f(P[:, 0].astype(np.float32), P[:, 1].astype(np.float32), P[:, 2].astype(np.float32))
    vW = mi.Vector3f(W[:, 0].astype(np.float32), W[:, 1].astype(np.float32), W[:, 2].astype(np.float32))
    pc_d = w2c.transform_affine(pP)
    vc_d = w2c.transform_affine(-vW)
    pc = np.stack([np.asarray(pc_d.x), np.asarray(pc_d.y), np.asarray(pc_d.z)], 1).astype(np.float64)
    vc = np.stack([np.asarray(vc_d.x), np.asarray(vc_d.y), np.asarray(vc_d.z)], 1).astype(np.float64)
    o_net = ((pc * 2 - 1) * s) @ M[:3, :3].T + M[:3, 3]
    d_net = vc @ M[:3, :3].T

    from scipy.spatial import cKDTree
    keyB = np.concatenate([BO + BN[:, None] * BV, BV / 4.0], 1)
    keyA = np.concatenate([o_net, d_net / 4.0], 1)
    dist, idx = cKDTree(keyB).query(keyA)
    ok = dist < 2e-3
    print(f"matched {int(ok.sum())}/{len(P)} paths; dist median {np.median(dist):.2e}")

    order = np.argsort(-L.max(1))
    rows = []
    for r in order[:10]:
        row = {"path": int(r), "p": P[r].tolist(), "wi": W[r].tolist(),
               "Le_integrator": float(L[r].mean()), "w_before_light": float(WT[r].mean()),
               "matched": bool(ok[r]), "match_dist": float(dist[r])}
        if ok[r]:
            j = int(idx[r])
            row.update({"op_o_plus_near_v": (BO[j] + BN[j] * BV[j]).tolist(),
                        "op_v": BV[j].tolist(), "near": float(BN[j]),
                        "net_rgb": BG[j].tolist(), "net_mean": float(BG[j].mean())})
        rows.append(row)
    for row in rows:
        print(json.dumps(row))

    sel = np.nonzero(ok)[0]
    if len(sel):
        net_mean = BG[idx[sel]].mean(1)
        int_mean = L[sel].mean(1)
        ratio = int_mean / np.maximum(net_mean, 1e-12)
        print(f"matched: net_mean {net_mean.mean():.4f} Le_mean {int_mean.mean():.4f}; "
              f"ratio median {np.median(ratio):.4f} p99 {np.percentile(ratio,99):.3f} max {ratio.max():.3f}")
        hi = sel[np.argsort(-int_mean)[:10]]
        for b in hi:
            print(f"  high-Le path {int(b)} Le {float(L[b].mean()):.4f} net "
                  f"{float(BG[idx[b]].mean()):.4f} w {float(WT[b].mean()):.4f} "
                  f"p {np.round(P[b],3)} wi {np.round(W[b],3)}")
        for b in sel[np.argsort(-net_mean)[:5]]:
            print(f"  high-net path {int(b)} net {float(BG[idx[b]].mean()):.4f} Le "
                  f"{float(L[b].mean()):.4f} p {np.round(P[b],3)} wi {np.round(W[b],3)}")

    # same-process replay of the brightest path, as the integrator calls it
    p = P[order[0]]; wi = W[order[0]]
    env.set_guiding_weight(mi.Float(np.ones(P.shape[0], np.float32)))
    sies = mi.SurfaceInteraction3f()
    sies.p = mi.Point3f(*[float(v) for v in p])
    sies.wi = mi.Vector3f(*[float(v) for v in wi])
    rep = {}
    with torch.no_grad():
        rep["eval_as_dumped"] = H(env.eval(sies)).tolist()
        sies2 = mi.SurfaceInteraction3f()
        sies2.p = mi.Point3f(*[float(v) for v in p])
        sies2.wi = mi.Vector3f(*[-float(v) for v in wi])
        rep["eval_flipped_wi"] = H(env.eval(sies2)).tolist()
    print("replay:", json.dumps(rep))

    out = {"view": VIEW, "spp": SPP, "seed": SEED, "n_paths": int(len(P)),
           "n_op_rays": int(len(BO)), "matched": int(ok.sum()), "rows": rows,
           "replay": rep, "Le_max": float(L.max()), "Le_mean": float(L.mean())}
    json.dump(out, open(os.path.join(OUT, f"trace_v{VIEW}.json"), "w"), indent=2)
    print("wrote", os.path.join(OUT, f"trace_v{VIEW}.json"))


if __name__ == "__main__":
    main()
