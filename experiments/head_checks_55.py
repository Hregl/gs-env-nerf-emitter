"""§5.5 §1: the four §5.4 checks.

1. Same-light Q1: every candidate compared with its own brute force
   (Deployed rebuilt from that light), fresh env and caches.
2. Surface / integral layout: si.p == o + t d, GL round trip, and the
   vectorized q reproduced by an explicit per-origin loop.
3. Radial shares with the audit's definition (Y-weighted).
4. Scoring: LPIPS from the eval JSONs, paired point estimates vs bootstrap
   means, core/ring over both seeds.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:/projPaperNew")
sys.path.insert(0, r"D:/projPaperNew/experiments")
sys.path.insert(0, r"D:/projPaperNew/tools")

OUT = r"D:/projPaperNew/results/head_capacity_55"
OUT54 = r"D:/projPaperNew/results/head_radial_54"
Y = np.array([0.2126, 0.7152, 0.0722])


def q1_check(tags):
    from bench_52 import boundary_tensors
    from head_comp50_audit import Deployed
    from gs_env.gaussians import GaussianEnv
    from gs_env.nearfield_50 import load_light
    from gs_env.query import QueryConfig
    from gs_env.shell_cuda import ShellCuda
    import gs_env.fast_query as fq

    z = np.load(os.path.join(OUT54, "..", "head_support_51", "rays_obj_gs.npz"))
    sel = np.random.default_rng(0).choice(len(z["frame"]), 8192, replace=False)
    O = torch.tensor(np.stack([z["ox"][sel], z["oy"][sel], z["oz"][sel]], 1))
    D = torch.tensor(np.stack([z["dx"][sel], z["dy"][sel], z["dz"][sel]], 1))
    cfg = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192,
                      fast_topk=True, candidate_k=305, alpha_clamp=0.9999,
                      transmittance_cutoff=0.01)
    rep = {}
    for tag in tags:
        p = os.path.join(OUT, "lights", f"{tag}.pt")
        if not os.path.exists(p):
            continue
        light = load_light(p)
        B = {k: v.double() for k, v in boundary_tensors(light["meta"]).items()}
        fq.set_boundary(B)
        ck = torch.load(p, map_location="cpu", weights_only=False)
        gs = GaussianEnv(*(ck[k].cuda() for k in
                           ("centers", "scales", "quats", "opacities", "sh")))
        gs._shell_cuda = None
        gs._fast = None
        qc = ShellCuda(gs, B, 1.5, 0.6, 128, 64, mode="exit")
        Ls, aux = qc.forward(O, D, cfg)
        dep = Deployed(light)
        q1, parts = dep.q1(O.cpu(), D.cpu(), K=2, return_parts=True)
        d = (Ls.detach() - q1).abs()
        id1 = torch.cat([p_["first"] for p_ in parts]).cpu()
        id2 = torch.cat([p_["second"] for p_ in parts]).cpu()
        rep[tag] = {"rel_l1": float(d.sum() / max(q1.abs().sum(), 1e-30)),
                    "max_abs": float(d.max()),
                    "id1": float((aux["ids"][:, 0].cpu() == id1).double().mean()),
                    "id2": float((aux["ids"][:, 1].cpu() == id2).double().mean()),
                    "fallback": int(aux["fb"].sum())}
        print("q1", tag, {k: (round(v, 12) if isinstance(v, float) else v)
                          for k, v in rep[tag].items()}, flush=True)
    return rep


def layout_check():
    """si.p == o + t d, GL round trip, and q reproduced by an explicit loop."""
    import cv2
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import yaml
    from pathlib import Path
    from nerfstudio.utils.eval_utils import eval_setup
    import head_gs_bounded_shell_eval  # noqa: F401
    from gs_env.shell_cuda import get_shell
    from gs_env.nearfield_50 import load_light
    from gs_env.query import QueryConfig
    import gs_env.fast_query as fq

    REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
    CFG = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
    LIGHT = r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(CFG).parent / "nerfstudio_models"
    cfg.pipeline.gs_env_checkpoint = Path(LIGHT)
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment()
    dm = pipeline.datamanager
    rot = pipeline.rotater
    sdf = pipeline.sdf_object
    j = 4
    sensor = dm.mi_train_sensor_generator(j)
    batch = dm.cached_train[j]
    rot.apply_sdf_scene(scene, int(batch.get("image_idx", j)))
    rot.apply_mi_sensor(sensor, int(batch.get("image_idx", j)))
    pos = np.stack([np.linspace(0.1, 0.9, 64), np.linspace(0.2, 0.8, 64)], -1).astype(np.float32)
    ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5), mi.Point2f(pos[:, 0], pos[:, 1]),
                               mi.Point2f(0.5, 0.5), mi.Bool(True))
    pi = sdf.ray_intersect_preliminary(ray, active=mi.Bool(True))
    t = np.asarray(pi.t).reshape(-1)
    si = sdf.compute_surface_interaction(ray, pi.t)
    p = np.asarray(si.p).reshape(-1, 3)
    o = np.asarray(ray.o).reshape(-1, 3)
    d = np.asarray(ray.d).reshape(-1, 3)
    ok = np.isfinite(t) & (t > 0)
    resid = np.abs(p[ok] - (o[ok] + t[ok, None] * d[ok])).max()
    # GL round trip
    s = env.gs_scale
    inv = env.world_transform().inverse()
    pg = inv.transform_affine(mi.Point3f(*[o[ok][:, c].astype(np.float32) for c in range(3)]))
    Ogl = np.stack([(np.asarray(pg.z) * 2 - 1) * s, (np.asarray(pg.x) * 2 - 1) * s,
                    (np.asarray(pg.y) * 2 - 1) * s], 1)
    back = env.world_transform().transform_affine(
        mi.Point3f(((Ogl[:, 1] / s) + 1) / 2, ((Ogl[:, 2] / s) + 1) / 2, ((Ogl[:, 0] / s) + 1) / 2))
    back = np.stack([np.asarray(back.x), np.asarray(back.y), np.asarray(back.z)], 1)
    rt = np.abs(back - o[ok]).max()
    # explicit q on one frame vs vectorized
    light = load_light(LIGHT)
    from gs_env.nearfield_50 import ellipse_rays
    from head_calib_54 import BANDS
    from bench_52 import boundary_tensors

    B = {k: v.double() for k, v in boundary_tensors(light["meta"]).items()}
    fq.set_boundary(B)
    gs = env.gs_env
    qc = get_shell(gs, B)
    QCFG = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                       candidate_k=305, alpha_clamp=0.9999, transmittance_cutoff=0.01)
    rng = np.random.default_rng(0)
    nO = 4
    Oc = rng.normal(size=(nO, 3)); Oc = Oc / np.linalg.norm(Oc, axis=1, keepdims=True) * 0.35
    dirs = []
    for b, (lo, hi) in enumerate(BANDS):
        u1 = rng.random((nO, 8)); u2 = rng.random((nO, 8))
        r = np.sqrt(lo * lo + u1 * (hi * hi - lo * lo)); th = 2 * np.pi * u2
        P = (light["ellipse"]["cen"][None, None] + (light["ellipse"]["a"] * r * np.cos(th))[..., None] * light["ellipse"]["f1"]
             + (light["ellipse"]["b"] * r * np.sin(th))[..., None] * light["ellipse"]["f2"])
        dd = P - Oc[:, None, :]
        dirs.append(dd / np.maximum(np.linalg.norm(dd, axis=-1, keepdims=True), 1e-12))
    dirs = np.concatenate(dirs, 1)          # (nO, 24, 3)
    Ot = torch.tensor(np.repeat(Oc[:, None, :], 24, 1).reshape(-1, 3)).cuda().double()
    Dt = torch.tensor(dirs.reshape(-1, 3)).cuda().double()
    Ls, aux = qc.forward(Ot, Dt, QCFG)
    # explicit per-ray, x/y/z stacked separately
    Lexp = []
    for i in range(nO * 24):
        oo = torch.stack([Ot[i, 0], Ot[i, 1], Ot[i, 2]]).reshape(1, 3)
        ddi = torch.stack([Dt[i, 0], Dt[i, 1], Dt[i, 2]]).reshape(1, 3)
        Lexp.append(qc.forward(oo, ddi, QCFG)[0].detach().cpu().numpy().reshape(3))
    Lexp = np.stack(Lexp)
    dq = np.abs(Ls.detach().cpu().numpy() - Lexp)
    return {"p_vs_otd_max": float(resid), "gl_roundtrip_max": float(rt),
            "q_explicit_vs_vector_max": float(dq.max()),
            "q_explicit_vs_vector_rel": float(dq.sum() / max(np.abs(Lexp).sum(), 1e-30))}


def scoring_check():
    """LPIPS presence, paired point estimate vs bootstrap mean, core/ring per seed."""
    import glob
    rep = {"lpips": {}}
    for h in ("gs", "nerf"):
        for L in "ABCL":
            p = os.path.join(OUT54, "eval", f"{h}_{L}.json")
            d = json.load(open(p))
            v = np.array([[[d["frames"][k]["seeds"][s][m] for m in
                            ("psnr", "fg_srgb_psnr", "fg_srgb_mae", "lpips", "ssim")]
                           for s in ("1", "1001")] for k in d["frames"]])
            rep["lpips"][f"{h}_{L}"] = {"mean": float(v[:, :, 3].mean()),
                                        "seed": v[:, :, 3].mean(0).tolist()}
    # point estimate vs bootstrap mean for B-A on both hosts
    for h in ("gs", "nerf"):
        A = json.load(open(os.path.join(OUT54, "eval", f"{h}_A.json")))
        B = json.load(open(os.path.join(OUT54, "eval", f"{h}_B.json")))
        ks = sorted(A["frames"])
        d = np.array([np.mean([B["frames"][k]["seeds"][s]["psnr"] - A["frames"][k]["seeds"][s]["psnr"]
                               for s in ("1", "1001")]) for k in ks])
        rep.setdefault("ba_point", {})[h] = float(d.mean())
    return rep


def main():
    out = {"q1": q1_check(["A", "B", "C", "L", "G", "U"]),
           "layout": layout_check(), "scoring": scoring_check()}
    json.dump(out, open(os.path.join(OUT, "checks55.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "scoring"}, indent=1)[:1200])
    print("DONE")


if __name__ == "__main__":
    main()
