"""§5.8 paired lamp-face probes on the four replay frames.

Origins are the replay sample object points (world); for every origin the lamp
face is sampled with the §5.7 equal-area band method and the solid-angle weight
dOmega = area/nband * |D.u| / t^2.  A (GS) and N (NeRF) are evaluated at the
origin with wi = -D.  Visibility is compared three ways:

  old   scene.ray_test on the 1e-4-offset origin with maxt = t - 2e-4
        (the §5.7 calibration test, which does not explicitly merge the SDF);
  sdf   integrator.ray_test, which merges the SDF branch;
  pos   sdf visibility further restricted to D.u > 0 (positive lamp hemisphere).

Ratios sum(w*N)/sum(w*A) are reported per channel and luminance.  Diagnostic
only; nothing is written back.
"""
import argparse
import json
import os
import sys

import numpy as np

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
ROOT = r"D:/projPaperNew"
REPO = ROOT + "/third_party/nerf-emitter-main"
CFG = {"gs": REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml",
       "nerf": REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml"}
TABLE = ROOT + "/results/head_cross_57/table57.npz"
NATIVE = ROOT + "/results/head_sampling_58/native"
OUT = ROOT + "/results/head_sampling_58"
BANDS = ((0.0, 0.7), (0.7, 0.9), (0.9, 1.0))
Y = np.array([0.2126, 0.7152, 0.0722])


def cfg_for(host):
    import yaml
    from pathlib import Path
    p = CFG[host]
    c = yaml.load(open(p, encoding="utf-8"), Loader=yaml.Loader)
    c.vis = "none"
    c.load_dir = Path(p).parent / "nerfstudio_models"
    c.pipeline.model.eval_use_mask = True
    c.pipeline.datamanager.dataparser.load_mask = True
    return c


def ratio(num, den):
    return [float(x / y) if y > 0 else None for x, y in zip(num, den)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True, choices=["gs", "nerf"])
    ap.add_argument("--lightpath", required=True)
    ap.add_argument("--frames", default="0004,0066,0104,0166")
    ap.add_argument("--origins", type=int, default=2048)
    ap.add_argument("--nband", type=int, default=8)
    ap.add_argument("--seed", type=int, default=58)
    args = ap.parse_args()
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import drjit as dr
    import functools
    from pathlib import Path
    from nerfstudio.utils.eval_utils import eval_setup
    sys.path.insert(0, ROOT + "/tools")
    sys.path.insert(0, ROOT + "/experiments")
    import head_gs_bounded_shell_eval  # noqa: F401
    from emitters.vMF import VonMisesFisherEmitter
    from emitters.nerf import NeRFEmitter
    import cross57_lib as L

    c = cfg_for(args.host)
    c.pipeline.gs_env_checkpoint = Path(args.lightpath)
    _, pipeline, _, step = eval_setup(None, _config=c, test_mode="test")
    scene = pipeline.sdf_scene
    dm = pipeline.datamanager
    rot = pipeline.rotater
    env = scene.environment()
    if args.host == "gs":
        from nerfstudio.data.datasets.base_dataset import InputDataset
        InputDataset.exclude_batch_keys_from_device = ["image", "mask"]
        _, nerf_pipe, _, nstep = eval_setup(None, _config=cfg_for("nerf"),
                                            test_mode="test")
        from emitters.nerf_emitter_op import nerf_emitter_op
        env.set_op(functools.partial(
            nerf_emitter_op, pipeline=nerf_pipe,
            torch_mi2gl_left=nerf_pipe.torch_mi2gl_left,
            scene_scale=nerf_pipe.scene_scale, path_guiding=nerf_pipe.path_guiding,
            rotater=nerf_pipe.rotater))
        print(f"NeRF light separate pipeline step {nstep}", flush=True)
    orig_gs = VonMisesFisherEmitter.eval
    t = np.load(TABLE)
    el = dict(cen=t["ell_cen"], u=t["ell_u"], f1=t["ell_f1"], f2=t["ell_f2"],
              a=float(t["ell_ab"][0]), b=float(t["ell_ab"][1]))
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    stem2j = {f[:-4]: k for k, f in enumerate(files)}
    integ = scene.integrator()
    sampler = mi.load_dict({"type": "independent"})
    out = {"host": args.host, "step": int(step), "origins": args.origins,
           "nband": args.nband, "frames": {}}
    for stem in [s.strip() for s in args.frames.split(",") if s.strip()]:
        j = stem2j[stem]
        rot.apply_sdf_scene(scene, j)
        z = np.load(f"{NATIVE}/waves58_{args.host}_{stem}_seed1_batch0_call0.npz")
        P = z["sample_P"].astype(np.float64)
        rng = np.random.default_rng([args.seed, j])
        sel = rng.choice(len(P), min(args.origins, len(P)), replace=False)
        P = P[sel]
        nO = len(P)
        Ps, Ds, Ws, Ts = [], [], [], []
        for lo, hi in BANDS:
            u1 = rng.random((nO, args.nband))
            u2 = rng.random((nO, args.nband))
            r = np.sqrt(lo * lo + u1 * (hi * hi - lo * lo))
            th = 2 * np.pi * u2
            X = el["a"] * r * np.cos(th)
            Yl = el["b"] * r * np.sin(th)
            Pp = (el["cen"][None, None] + X[..., None] * el["f1"][None, None]
                  + Yl[..., None] * el["f2"][None, None])
            dd = Pp - P[:, None, :]
            tt = np.linalg.norm(dd, axis=-1)
            D = dd / tt[..., None]
            du = np.abs(D @ el["u"])
            area = np.pi * el["a"] * el["b"] * (hi * hi - lo * lo)
            w = (area / args.nband) * du / np.maximum(tt * tt, 1e-12)
            Ps.append(Pp.reshape(-1, 3))
            Ds.append(D.reshape(-1, 3))
            Ws.append(w.reshape(-1))
            Ts.append(tt.reshape(-1))
        Orep = np.repeat(P, len(Ps) * args.nband, axis=0)
        Pp = np.concatenate(Ps)
        D = np.concatenate(Ds)
        w = np.concatenate(Ws)
        tt = np.concatenate(Ts)
        okline, _, _, _ = L.inside(Orep, D, el)
        # world conversion (canonical GL -> MI -> world)
        s = float(env.gs_scale)
        Wm = np.asarray(env.world_transform().matrix, np.float64).reshape(4, 4)
        pcx = (Orep[:, 1] / s + 1) / 2
        pcy = (Orep[:, 2] / s + 1) / 2
        pcz = (Orep[:, 0] / s + 1) / 2
        pch = np.concatenate([np.stack([pcx, pcy, pcz], 1),
                              np.ones((len(Orep), 1))], 1) @ Wm.T
        dch = np.stack([D[:, 1], D[:, 2], D[:, 0]], 1) @ Wm[:3, :3].T
        pw = pch[:, :3]
        dw = dch
        # old visibility (calibration)
        ro = mi.Point3f(*[mi.Float((pw[:, i] + 1e-4 * dw[:, i]).astype(np.float32))
                          for i in range(3)])
        rd = mi.Vector3f(*[mi.Float(dw[:, i].astype(np.float32)) for i in range(3)])
        ray = mi.Ray3f(ro, rd)
        ray.maxt = mi.Float((tt - 2e-4).astype(np.float32))
        old_vis = ~np.asarray(scene.ray_test(ray)).astype(bool)
        # SDF-merged visibility
        try:
            res = integ.ray_test(scene, sampler, ray, depth=0, reparam=False)
            sdf_occ = np.asarray(res[0]).astype(bool)
            sdf_vis = ~sdf_occ
            sdf_ok = True
        except Exception as exc:
            print("sdf ray_test failed:", repr(exc)[:200], flush=True)
            sdf_vis = np.ones_like(old_vis)
            sdf_ok = False
        # light evaluation at the origin
        si = mi.SurfaceInteraction3f()
        si.p = mi.Point3f(*[mi.Float(pw[:, i].astype(np.float32)) for i in range(3)])
        si.wi = mi.Vector3f(*[mi.Float((-dw[:, i]).astype(np.float32)) for i in range(3)])
        if hasattr(env, "set_guiding_weight"):
            env.set_guiding_weight(mi.Float(np.ones(len(pw), np.float32)))
        A = np.asarray(orig_gs(env, si, True), np.float64).reshape(-1, 3)
        N = np.asarray(NeRFEmitter.eval(env, si, True), np.float64).reshape(-1, 3)
        du = D @ el["u"]
        conds = {"old": okline & old_vis, "sdf": okline & sdf_vis,
                 "pos": okline & sdf_vis & (du > 0)}
        rec = {"n_probe": int(len(A)), "old_vis": float(old_vis.mean()),
               "sdf_vis": float(sdf_vis.mean()),
               "old_visible_sdf_hidden": int((old_vis & ~sdf_vis).sum()),
               "sdf_supported": sdf_ok, "conditions": {}}
        for name, m in conds.items():
            rec["conditions"][name] = {
                "n": int(m.sum()), "coverage": float(m.mean()),
                "w_sum": float(w[m].sum()),
                "sum_A": (w[m, None] * A[m]).sum(0).tolist(),
                "sum_N": (w[m, None] * N[m]).sum(0).tolist(),
                "N_over_A": ratio((w[m, None] * N[m]).sum(0),
                                  (w[m, None] * A[m]).sum(0)),
                "Y_N_over_A": (float((w[m] * (N[m] @ Y)).sum()
                                     / (w[m] * (A[m] @ Y)).sum())
                               if (w[m] * (A[m] @ Y)).sum() > 0 else None),
                "count_N_over_A": ratio(N[m].sum(0), A[m].sum(0))}
        out["frames"][stem] = rec
        print(stem, json.dumps({k: (v["Y_N_over_A"], v["n"])
                                for k, v in rec["conditions"].items()}),
              "old_vis", round(rec["old_vis"], 4),
              "sdf_vis", round(rec["sdf_vis"], 4), flush=True)
    json.dump(out, open(f"{OUT}/probes58_{args.host}.json", "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
