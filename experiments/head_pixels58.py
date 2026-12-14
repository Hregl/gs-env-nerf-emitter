"""§5.8 per-pixel path attribution for the 0041 / 0054 HDR residuals.

Targets are the union of the A/O top-100 raw-MSE pixels from variance58.json.
One 64-spp plain-A wavefront per frame is captured; rows whose film position
falls on a target pixel are evaluated with A and N, classified as camera-direct
or object-hit and as lamp-face (ellipse) or not, and aggregated per pixel.
The film y orientation is checked by correlating the per-pixel transport sum
with the archived raw pixel value (both orientations are reported).
"""
import argparse
import json
import os
import sys

import numpy as np

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
ROOT = r"D:/projPaperNew"
CFG = {"gs": ROOT + "/third_party/nerf-emitter-main/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml",
       "nerf": ROOT + "/third_party/nerf-emitter-main/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml"}
TABLE = ROOT + "/results/head_cross_57/table57.npz"
OUT = ROOT + "/results/head_sampling_58"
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True, choices=["gs", "nerf"])
    ap.add_argument("--lightpath", required=True)
    ap.add_argument("--frames", default="0041,0054")
    ap.add_argument("--spp", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import drjit as dr
    import functools
    from pathlib import Path
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    sys.path.insert(0, ROOT + "/tools")
    sys.path.insert(0, ROOT + "/experiments")
    import head_gs_bounded_shell_eval  # noqa: F401
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator
    from emitters.vMF import VonMisesFisherEmitter
    from emitters.nerf import NeRFEmitter
    from integrators.reparam_split_light import ReparamSplitLightIntegrator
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
    gen = MitsubaSensorGenerator(dm.mi_train_dataset.cameras.to(pipeline.device),
                                 dm.train_dataparser_outputs.dataparser_scale,
                                 dm.train_camera_optimizer, filter_type="box")
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    stem2j = {f[:-4]: k for k, f in enumerate(files)}
    t = np.load(TABLE)
    el = dict(cen=t["ell_cen"], u=t["ell_u"], f1=t["ell_f1"], f2=t["ell_f2"],
              a=float(t["ell_ab"][0]), b=float(t["ell_ab"][1]))
    var = json.load(open(f"{OUT}/variance58.json"))
    CAP = {"stage": False, "sel": None, "rows": []}
    orig_el = ReparamSplitLightIntegrator.evaluate_light

    def cap_el(self, sc, var_dict):
        if CAP["stage"]:
            idx = dr.compress(var_dict["active_s"])
            p = dr.gather(mi.Point3f, var_dict["p"], idx)
            w = dr.gather(mi.Vector3f, var_dict["wi"], idx)
            T = dr.gather(mi.Color3f, var_dict["rgb"], idx)
            va = dr.gather(mi.Float, mi.Float(var_dict["valid_ray"]), idx)
            st = (dr.gather(mi.Float, mi.Float(self._strategy), idx)
                  if getattr(self, "_strategy", None) is not None else None)
            pos = var_dict.get("pos")
            px = dr.gather(mi.Float, pos.x, idx)
            py = dr.gather(mi.Float, pos.y, idx)
            m = mi.Bool(False)
            # membership test in numpy after migration
            pxn = np.asarray(dr.migrate(dr.detach(px), dr.AllocType.Host))
            pyn = np.asarray(dr.migrate(dr.detach(py), dr.AllocType.Host))
            key = CAP["sel"]
            xi = np.clip(np.floor(pxn).astype(np.int64), 0, 511)
            yi = np.clip(np.floor(pyn).astype(np.int64), 0, 511)
            keep = key[yi, xi]
            if keep.any():
                kk = np.flatnonzero(keep).astype(np.uint32)
                CAP["rows"].append({
                    "px": pxn[keep], "py": pyn[keep],
                    "p": np.asarray(dr.migrate(dr.detach(dr.gather(mi.Point3f, p, mi.UInt32(kk))), dr.AllocType.Host)),
                    "wi": np.asarray(dr.migrate(dr.detach(dr.gather(mi.Vector3f, w, mi.UInt32(kk))), dr.AllocType.Host)),
                    "T": np.asarray(dr.migrate(dr.detach(dr.gather(mi.Color3f, T, mi.UInt32(kk))), dr.AllocType.Host)),
                    "valid": np.asarray(dr.migrate(dr.detach(dr.gather(mi.Float, va, mi.UInt32(kk))), dr.AllocType.Host)),
                    "strat": (np.asarray(dr.migrate(dr.detach(dr.gather(mi.Float, mi.Float(st), mi.UInt32(kk))), dr.AllocType.Host))
                              if st is not None else np.full(len(kk), -1.0)),
                })
        return orig_el(self, sc, var_dict)

    ReparamSplitLightIntegrator.evaluate_light = cap_el
    out = {"host": args.host, "step": int(step), "spp": args.spp,
           "seed": args.seed, "frames": {}}
    for stem in [s.strip() for s in args.frames.split(",") if s.strip()]:
        j = stem2j[stem]
        targets = set()
        for tag in ("A", "O"):
            key = f"{args.host}_{tag}_{stem}"
            for top in var["pixel_rank"][key]["top"]:
                if top["k"] == 100:
                    targets |= {(int(a), int(b)) for a, b in top["xy_all"]}
        sel = np.zeros((512, 512), bool)
        for x, y in targets:
            sel[y, x] = True
        CAP["sel"] = sel
        CAP["rows"] = []
        CAP["stage"] = True
        sensor = gen(j)
        idx = int(dm.cached_train[j].get("image_idx", j))
        rot.apply_sdf_scene(scene, idx)
        rot.apply_mi_sensor(sensor, idx)
        render_aggregate(scene, sensor=sensor, spp=args.spp, spp_per_batch=args.spp,
                         power_of_two=False, seed=args.seed,
                         denoise_no_gbuffer=False, params=pipeline.params)
        CAP["stage"] = False
        if not CAP["rows"]:
            print(f"[{args.host}] {stem} NO ROWS", flush=True)
            out["frames"][stem] = {"n_rows": 0, "pixels": {}}
            continue
        rows = {k: np.concatenate([r[k] for r in CAP["rows"]]) for k in CAP["rows"][0]}
        # GL classification
        Wm = np.asarray(env.world_transform().matrix, np.float64).reshape(4, 4)
        s = float(env.gs_scale)
        inv = np.linalg.inv(Wm)
        ph = np.concatenate([rows["p"], np.ones((len(rows["p"]), 1))], 1) @ inv.T
        dh = -np.concatenate([rows["wi"], np.zeros((len(rows["wi"]), 1))], 1) @ inv.T
        P = np.stack([(ph[:, 2] * 2 - 1) * s, (ph[:, 0] * 2 - 1) * s,
                      (ph[:, 1] * 2 - 1) * s], 1)
        D = np.stack([dh[:, 2], dh[:, 0], dh[:, 1]], 1)
        ok, _, _, _ = L.inside(P, D, el)
        obj = rows["valid"] > 0.5
        si = mi.SurfaceInteraction3f()
        si.p = mi.Point3f(*[mi.Float(rows["p"][:, i].astype(np.float32)) for i in range(3)])
        si.wi = mi.Vector3f(*[mi.Float(rows["wi"][:, i].astype(np.float32)) for i in range(3)])
        env.set_guiding_weight(mi.Float(np.ones(len(P), np.float32)))
        A = np.asarray(orig_gs(env, si, True), np.float64).reshape(-1, 3)
        N = np.asarray(NeRFEmitter.eval(env, si, True), np.float64).reshape(-1, 3)
        TA = rows["T"] * A
        TN = rows["T"] * N
        xi = np.clip(np.floor(rows["px"]).astype(int), 0, 511)
        yi = np.clip(np.floor(rows["py"]).astype(int), 0, 511)
        rec = {}
        for x, y in targets:
            m = (xi == x) & (yi == y)
            if not m.any():
                rec[f"{x},{y}"] = {"n": 0}
                continue
            rec[f"{x},{y}"] = {
                "n": int(m.sum()),
                "obj_frac": float(obj[m].mean()),
                "lamp_frac": float(ok[m].mean()),
                "obj_lamp_frac": float((ok & obj)[m].mean()),
                "cam_lamp_frac": float((ok & ~obj)[m].mean()),
                "A0_Npos_frac": float((np.all(A[m] == 0, 1) & np.any(N[m] > 0, 1)).mean()),
                "Y_TA": float(np.maximum(TA[m], 0).sum()),
                "Y_TN": float(np.maximum(TN[m], 0).sum()),
                "Y_A": float(np.maximum(A[m], 0).sum()),
                "Y_N": float(np.maximum(N[m], 0).sum()),
                "obj_Y_TA": float(np.maximum(TA[m & obj], 0).sum()),
                "cam_Y_TA": float(np.maximum(TA[m & ~obj], 0).sum()),
                "lamp_Y_TA": float(np.maximum(TA[m & ok], 0).sum()),
                "lamp_Y_TN": float(np.maximum(TN[m & ok], 0).sum()),
            }
        # raw pixel values for correlation / reporting
        zpath = f"{OUT}/eval/{args.host}_A256_lin.npz"
        if not (os.path.exists(zpath) and f"{stem}_1_raw" in np.load(zpath).files):
            zpath = f"{ROOT}/results/head_cross_57/eval/{args.host}_A_lin.npz"
        z = np.load(zpath)
        raw = z[f"{stem}_1_raw"].astype(np.float64)
        lumraw = raw @ Y
        keys = sorted(targets)
        vals = [rec[f"{x},{y}"].get("Y_TA", 0.0) for x, y in keys]
        yy = np.array([y for x, y in keys])
        corr_same = np.corrcoef(vals, lumraw[yy, [x for x, y in keys]])[0, 1]
        corr_flip = np.corrcoef(vals, lumraw[511 - yy, [x for x, y in keys]])[0, 1]
        out["frames"][stem] = {
            "n_pixels": len(keys), "n_rows": int(len(xi)),
            "corr_transport_vs_raw_same_y": float(corr_same),
            "corr_transport_vs_raw_flipped_y": float(corr_flip),
            "pixels": rec,
            "pixel_list": [[int(x), int(y)] for x, y in keys]}
        print(f"[{args.host}] {stem} rows {len(xi)} pixels {len(keys)} "
              f"corr same {corr_same:.3f} flip {corr_flip:.3f}", flush=True)
    json.dump(out, open(f"{OUT}/pixels58_{args.host}.json", "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
