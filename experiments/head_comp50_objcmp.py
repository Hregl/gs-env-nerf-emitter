"""§5.0.3 object-side comparison of compositing variants against the NeRF light.

For a stratified subsample of the regenerated object-surface rays, evaluates
the NeRF capture light (diagnostic reference only) through the transplanted
NeRF model on the GS pipeline, then scores the GS-light variants offline:

  q0k2 (deployed), q1k2 (brute force), q2k2/4/8/13 (corrected index),
  zero_op (the 8 zero-emission near Gaussians removed), nearK (near-lamp only)

and reports the truncation statistics (zero fractions, first-two-zero,
transmitted energy, depth, beta) on the same rays.
"""
import json
import os
import sys

import numpy as np
import torch
import yaml
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
NERF_ARM = REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/nerfstudio_models/step-000002319.ckpt"
LIGHT = r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
OUT = r"D:/projPaperNew/results/head_compositing_50"
sys.path.insert(0, r"D:/projPaperNew")
sys.path.insert(0, r"D:/projPaperNew/experiments")
sys.path.insert(0, r"D:/projPaperNew/tools")
from gs_env.nearfield_50 import W_LUM, composite as np_composite, load_light
from head_comp50_audit import Deployed

PER_FRAME = 10000


def main():
    light = load_light(LIGHT)
    z = np.load(os.path.join(OUT, "rays_obj_gs.npz"))
    frames = np.unique(z["frame"])
    rng = np.random.default_rng(0)
    idx = []
    for f in frames:
        ii = np.nonzero(z["frame"] == f)[0]
        idx.append(rng.choice(ii, min(PER_FRAME, len(ii)), replace=False))
    idx = np.concatenate(idx)
    np.save(os.path.join(OUT, "objcmp_subset_idx.npy"), idx)
    O = np.stack([z["ox"][idx], z["oy"][idx], z["oz"][idx]], 1)
    D = np.stack([z["dx"][idx], z["dy"][idx], z["dz"][idx]], 1)
    frame = z["frame"][idx]; group = z["group"][idx]
    gx = z["gx"][idx]; gy = z["gy"][idx]
    boundary = np.abs(gx * gx + gy * gy - 1.0) < 1e-3

    # ---- NeRF reference on the same rays
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    import head_gs_bounded_eval  # noqa: F401
    from emitters.nerf import NeRFEmitter
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(CFG).parent / "nerfstudio_models"
    cfg.pipeline.gs_env_checkpoint = Path(LIGHT)
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; env = scene.environment()
    rot = pipeline.rotater
    ck = torch.load(NERF_ARM, map_location="cpu", weights_only=False)["pipeline"]
    sd = {k[len("_model."):]: v for k, v in ck.items() if k.startswith("_model.")}
    pipeline.model.load_state_dict(sd, strict=True)
    p = pipeline.params
    for k in ("vmf.position", "vmf.std", "vmf.weight"):
        if k in ck and k in p:
            cur = p[k]; t = ck[k].float()
            try:
                p[k] = mi.TensorXf(t.numpy()) if isinstance(cur, mi.TensorXf) else mi.Float(t.numpy())
            except Exception:
                pass
    p.update()
    s = env.gs_scale
    nerf_lum = np.zeros(len(idx))
    for f in frames:
        sel = np.nonzero(frame == f)[0]
        if len(sel) == 0:
            continue
        batch = pipeline.datamanager.cached_train[int(f)]
        iidx = int(batch.get("image_idx", f))
        rot.apply_sdf_scene(scene, iidx)
        Ogl = O[sel]; Dgl = D[sel]
        px = (Ogl[:, 1] / s + 1) / 2; py = (Ogl[:, 2] / s + 1) / 2; pz = (Ogl[:, 0] / s + 1) / 2
        Pw = env.world_transform().transform_affine(
            mi.Point3f(px.astype(np.float32), py.astype(np.float32), pz.astype(np.float32)))
        Dw = env.world_transform().transform_affine(
            mi.Vector3f(Dgl[:, 1].astype(np.float32), Dgl[:, 2].astype(np.float32),
                        Dgl[:, 0].astype(np.float32)))
        si = mi.SurfaceInteraction3f(); si.p = Pw; si.wi = -Dw
        env.set_guiding_weight(mi.Float(np.ones(len(sel), np.float32)))
        nr = np.asarray(NeRFEmitter.eval(env, si, True), dtype=np.float64).reshape(-1, 3)
        nerf_lum[sel] = nr @ W_LUM
        print(f"[objcmp] frame {int(f)} n {len(sel)} nerf mean {nerf_lum[sel].mean():.2f}", flush=True)

    # ---- GS variants offline
    dep = Deployed(light)
    ot = torch.tensor(O); dt = torch.tensor(D)
    W = torch.tensor(W_LUM)
    variants = {"q0k2": dep.q0(ot, dt, K=2)}
    for K in (2, 4, 8, 13):
        variants[f"q2k{K}"] = dep.q2(ot, dt, K=K)
    for K in (2, 4, 8, 13):
        variants[f"nearK{K}"] = np_composite(O, D, light, K=K, near_only=True)
    local = light["local_mask"]; e_lum = light["e"] @ W_LUM
    zero_rows = np.nonzero(local & (e_lum <= 0))[0]
    keep = np.setdiff1d(np.arange(len(light["centers"])), zero_rows)
    from head_comp50_obscmp import BruteForce
    bf = BruteForce(light, keep=keep)
    variants["zero_op_k2"] = bf(ot, dt, K=2)
    variants["zero_op_k8"] = bf(ot, dt, K=8)

    rep = {"n": int(len(idx)), "frames": [int(f) for f in frames],
           "boundary_frac": float(boundary.mean()),
           "nerf_mean": float(nerf_lum.mean()),
           "zero_emission_rows": zero_rows.tolist()}
    nb = ~boundary
    for name, L in variants.items():
        v = L.cpu().numpy() if isinstance(L, torch.Tensor) else L
        v = v @ W_LUM
        dlt = v - nerf_lum
        rep[name] = {
            "mean": float(v.mean()),
            "mae_vs_nerf": float(np.abs(dlt).mean()),
            "mae_vs_nerf_nonboundary": float(np.abs(dlt[nb]).mean()),
            "rel_l1_vs_nerf": float(np.abs(dlt).sum() / max(np.abs(nerf_lum).sum(), 1e-12)),
            "zero_frac": float((v <= 0).mean()),
            "dark_lost_vs_nerf": float(((nerf_lum > 50) & (v <= 0)).mean()),
            "frac_closer_than_q0": None,
        }
    q0 = variants["q0k2"].cpu().numpy() @ W_LUM
    for name in variants:
        v = variants[name]
        v = (v.cpu().numpy() if isinstance(v, torch.Tensor) else v) @ W_LUM
        rep[name]["frac_closer_than_q0"] = float(
            (np.abs(v - nerf_lum) < np.abs(q0 - nerf_lum))[nb].mean())
    # ---- truncation stats (corrected operator, per-ray)
    from gs_env.nearfield_50 import composite as ncomp
    for K in (1, 2, 3, 4, 8, 13):
        L, aux = ncomp(O, D, light, K=K, near_only=True, want_aux=True)
        lum = L @ W_LUM
        rep.setdefault("trunc", {})[str(K)] = {
            "zero_frac": float((lum <= 0).mean()),
            "mean": float(lum.mean()),
            "first_e0": float((aux["first_e"] <= 0).mean()),
            "first2_e0": float(((aux["first_e"] <= 0) & (aux["second_e"] <= 0)).mean()),
            "depth_mean": float(aux["depth"].mean()),
            "beta_mean": float(aux["beta"].mean()),
        }
    L13 = ncomp(O, D, light, K=13, near_only=True) @ W_LUM
    L2 = ncomp(O, D, light, K=2, near_only=True) @ W_LUM
    rep["trunc"]["energy_frac_2_vs_13"] = float((L13.sum() - L2.sum()) / max(L13.sum(), 1e-12))
    np.savez_compressed(os.path.join(OUT, "objcmp_values.npz"),
                        nerf=nerf_lum, group=group, frame=frame, gx=gx, gy=gy,
                        boundary=boundary,
                        **{k: (v.cpu().numpy() if isinstance(v, torch.Tensor) else v) @ W_LUM
                           for k, v in variants.items()})
    json.dump(rep, open(os.path.join(OUT, "objcmp.json"), "w"), indent=1)
    for name in ("q0k2", "q2k2", "q2k4", "q2k8", "q2k13", "zero_op_k2", "zero_op_k8"):
        r = rep[name]
        print(f"{name:11s} mean {r['mean']:7.2f} |d Nerf| {r['mae_vs_nerf']:7.2f} "
              f"(nb {r['mae_vs_nerf_nonboundary']:7.2f}) zero {r['zero_frac']*100:5.2f}% "
              f"closer {r['frac_closer_than_q0']*100:5.2f}%", flush=True)
    print("trunc", json.dumps(rep["trunc"]), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
