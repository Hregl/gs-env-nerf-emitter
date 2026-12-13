"""Analyse the dump pair written by teapot_1128_trace.py (no re-render).

Usage: python experiments/teapot_1128_analyze.py [view]
"""
import json
import os
import sys
import time

import numpy as np
import torch
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2/sdf-nerfacto/v1/config.yml"
OUT = r"D:/projPaperNew/results/teapot_1128_trace"
VIEW = int(sys.argv[1]) if len(sys.argv) > 1 else 19


def H(x):
    import drjit as dr
    return np.array(dr.migrate(dr.detach(x), dr.AllocType.Host))


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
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

    from nerfstudio.utils.eval_utils import eval_setup
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.pipeline.gs_env_checkpoint = None
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment()
    print("environment class:", type(env).__module__ + "." + type(env).__name__,
          "| m_scale", float(env.m_scale), "skip", float(env.skip_distance),
          "outside_only", bool(env.outside_only), "camera_idx", env.camera_idx)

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
    print("reconstructed ray: o", np.round(o_net[0], 4), "d", np.round(d_net[0], 4))

    print('t=%.1f before tree' % time.time(), flush=True)
    from scipy.spatial import cKDTree
    keyB = np.concatenate([BO + BN[:, None] * BV, BV / 4.0], 1)
    keyA = np.concatenate([o_net, d_net / 4.0], 1)
    keyB = keyB.astype(np.float32); keyA = keyA.astype(np.float32)
    t0 = time.time(); tr = cKDTree(keyB); print('t=%.1f tree built (%.1fs)' % (time.time(), time.time()-t0), flush=True)
    dist, idx = tr.query(keyA, workers=-1)
    print('t=%.1f queried' % time.time(), flush=True)
    keyB = keyB.astype(np.float64); keyA = keyA.astype(np.float64)
    ok = dist < 2e-3
    print(f"matched {int(ok.sum())}/{len(P)}; dist median {np.median(dist):.2e} p90 {np.percentile(dist,90):.2e}")

    order = np.argsort(-L.max(1))
    rows = []
    for r in order[:10]:
        row = {"path": int(r), "p": np.round(P[r], 4).tolist(), "wi": np.round(W[r], 4).tolist(),
               "Le_integrator": np.round(L[r], 4).tolist(),
               "Le_mean": float(L[r].mean()), "w_before_light": np.round(WT[r], 4).tolist(),
               "matched": bool(ok[r]), "match_dist": float(dist[r])}
        if ok[r]:
            j = int(idx[r])
            row.update({"net_rgb": np.round(BG[j], 4).tolist(), "net_mean": float(BG[j].mean()),
                        "near": float(BN[j])})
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

    # replay the brightest path exactly as the integrator calls it
    env.set_guiding_weight(mi.Float(1.0))
    p = P[order[0]]; wi = W[order[0]]
    rep = {}
    with torch.no_grad():
        for tag, sv in (("as_dumped", np.array(wi)), ("flipped_wi", -np.array(wi))):
            sies = mi.SurfaceInteraction3f()
            sies.p = mi.Point3f(*[float(v) for v in p])
            sies.wi = mi.Vector3f(*[float(v) for v in sv])
            rep[tag] = H(env.eval(sies)).tolist()
    print("replay:", json.dumps(rep))

    out = {"view": VIEW, "n_paths": int(len(P)), "n_op_rays": int(len(BO)),
           "matched": int(ok.sum()), "rows": rows, "replay": rep,
           "Le_max": float(L.max()), "Le_mean": float(L.mean())}
    json.dump(out, open(os.path.join(OUT, f"trace_v{VIEW}.json"), "w"), indent=2)
    print("wrote", os.path.join(OUT, f"trace_v{VIEW}.json"))


if __name__ == "__main__":
    main()
