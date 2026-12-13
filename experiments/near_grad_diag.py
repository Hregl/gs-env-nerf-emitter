"""Brightness-gradient check at a=0 on the frozen object (fit direction).

Object frozen at the shared step-1999; light = the pre-fit near shell
(teapot_env_gs_near4k.pt); a scales every Gaussian's radiance by e^a.

For five training views, with the authors' `relative_max_l1` (the fit's loss,
weights detached), compute at a = 0:
  * dL/da from foreground and background separately (full-image denominator),
    by autodiff with weight masks, plus the analytic per-pixel split;
  * the total dL/da and its sign (positive -> the optimum is darker);
  * a central-difference check with the weights frozen at a = 0.

Usage: python experiments/near_grad_diag.py [spp]
"""
import json
import os
import sys

import cv2
import numpy as np
import torch
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/sdf-nerfacto/v1/config.yml"
SHELL = r"D:/projPaperNew/results/teapot_env_gs_near4k.pt"
OUT = r"D:/projPaperNew/results/teapot_near_grad_diag"
SPP = int(sys.argv[1]) if len(sys.argv) > 1 else 8
VIEWS = (0, 1, 2, 3, 4)
EPS = 0.01
C0 = 0.28209479177387814


def main():
    import drjit as dr
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    os.makedirs(OUT, exist_ok=True)
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    from emitters.gs_env_op import LIGHT_GRAD
    import losses

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.pipeline.env_map_path = None
    cfg.pipeline.gs_env_checkpoint = None
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment()
    env.set_guiding_weight(mi.Float(1.0))
    params = pipeline.params
    s = float(pipeline.scene_scale)
    cams = pipeline.datamanager.mi_train_dataset.cameras
    files = sorted(f for f in os.listdir(os.path.join(DATA, "images")) if f.endswith(".exr"))

    ck = torch.load(SHELL, map_location="cpu", weights_only=False)
    dev = "cuda"
    gs = GaussianEnv(*(ck[k].double().to(dev) for k in
                       ("centers", "scales", "quats", "opacities", "sh")))
    gs.sh.requires_grad_(True)                        # populate LIGHT_GRAD
    rad0 = 0.5 + C0 * gs.sh[:, 0, :].detach()          # (N,3) initial radiance
    idx = AngularIndex(gs, (0.0, 0.0, 0.0), float(ck["meta"]["radius"]), 0.6,
                       support="sigma3")
    k_eff = min(idx.k_bin, max(64, idx.k_req))
    qcfg = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192,
                       fast_topk=True, candidate_k=k_eff)
    print(f"index k_eff={k_eff} (k_req={idx.k_req}, k_bin={idx.k_bin})")

    def set_a(a):
        with torch.no_grad():
            r = rad0 * np.exp(a)
            gs.sh[:, 0, :] = (r - 0.5) / C0
        env.set_gs(gs, qcfg, s, idx)

    def render(sensor, a):
        set_a(a)
        return render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=SPP,
                                seed=0, params=params)

    def dLda_ad(sensor, ref, weight, label):
        LIGHT_GRAD["buf"] = None
        img = render(sensor, 0.0)
        rgb = img[..., :3]
        L = losses.relative_max_l1(rgb, ref, weight=weight)
        dr.backward(L)
        buf = LIGHT_GRAD["buf"]
        if buf is None:
            return float("nan"), float(np.asarray(dr.detach(L)).reshape(-1)[0])
        d = (buf[:, 0, :].double() / C0 * rad0).sum().item()
        val = float(np.asarray(dr.detach(L)).reshape(-1)[0])
        print(f"    {label}: L={val:.4f} dL/da={d:+.6f}")
        return d, val

    rep = {"spp": SPP, "eps": EPS, "views": {}}
    for v in VIEWS:
        sensor = pipeline.get_mi_sensor(cams, v)
        gt = cv2.imread(os.path.join(DATA, "images", files[v]),
                        cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
        mask = cv2.imread(os.path.join(DATA, "masks", files[v].replace(".exr", ".png")),
                          cv2.IMREAD_UNCHANGED)[..., 0] > 128
        ref = mi.TensorXf(gt)
        w_fg = mi.TensorXf(np.repeat(mask[..., None].astype(np.float32), 3, axis=2))
        w_bg = mi.TensorXf(np.repeat((~mask)[..., None].astype(np.float32), 3, axis=2))

        total, _ = dLda_ad(sensor, ref, None, "total")
        fg, _ = dLda_ad(sensor, ref, w_fg, "fg")
        bg, _ = dLda_ad(sensor, ref, w_bg, "bg")

        # analytic per-pixel split on the same rendered image
        img0 = render(sensor, 0.0)
        P = np.asarray(dr.detach(img0))[..., :3].astype(np.float64)
        std = 1e-3 + np.maximum(P, gt.astype(np.float64))
        c = np.sign(P - gt) * P / std / P.size
        a_fg = float(c[mask].sum()); a_bg = float(c[~mask].sum())

        # central difference with weights frozen at a = 0 (same std)
        Pm = np.asarray(dr.detach(render(sensor, -EPS)))[..., :3].astype(np.float64)
        Pp = np.asarray(dr.detach(render(sensor, +EPS)))[..., :3].astype(np.float64)
        Lm = float((np.abs(Pm - gt) / std).mean())
        Lp = float((np.abs(Pp - gt) / std).mean())
        cd = (Lp - Lm) / (2 * EPS)
        lin = float(np.abs(Pp - np.exp(EPS) * P).max() / max(np.abs(np.exp(EPS) * P).max(), 1e-9))

        rec = {"total": total, "fg": fg, "bg": bg, "fg_plus_bg": fg + bg,
               "analytic_fg": a_fg, "analytic_bg": a_bg,
               "analytic_total": a_fg + a_bg, "central_diff": cd,
               "render_linearity_rel": lin,
               "sign_consistent": bool(np.sign(total) == np.sign(cd) == np.sign(a_fg + a_bg))}
        rep["views"][str(v)] = rec
        print(f"  view {v}: total {total:+.6f} | fg {fg:+.6f} bg {bg:+.6f} "
              f"(sum {fg+bg:+.6f}) | analytic fg {a_fg:+.6f} bg {a_bg:+.6f} | "
              f"central {cd:+.6f} | linearity {lin:.2e}")
    tv = np.array([r["total"] for r in rep["views"].values()])
    fv = np.array([r["fg"] for r in rep["views"].values()])
    bv = np.array([r["bg"] for r in rep["views"].values()])
    rep["mean"] = {"total": float(tv.mean()), "fg": float(fv.mean()), "bg": float(bv.mean())}
    print(f"mean over views: total {tv.mean():+.6f} fg {fv.mean():+.6f} bg {bv.mean():+.6f}")
    print("positive dL/da -> the loss pushes the light darker; negative -> brighter")
    json.dump(rep, open(os.path.join(OUT, "grad_diag.json"), "w"), indent=2)
    print("wrote", os.path.join(OUT, "grad_diag.json"))


if __name__ == "__main__":
    main()
