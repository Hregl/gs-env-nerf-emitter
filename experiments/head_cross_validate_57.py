"""§5.7 table validation (RUN §3.7).

Fixed validation queries are drawn from the 32 calibration frames as real
object-side probes (seed 5705, independent of 5701/5702/5703/5704).  For a
reference table and a rebuilt independent-direction table (5702) we compare
the interpolated marginals P, D and the four separable products on those
queries, weighted by the same dOmega measure the calibration uses.

Also handles the optional 96-grid / 128-direction resolution check: pass
--res with a table built at higher resolution.

Writes results/head_cross_57/validate57.json.  No model rendering.
"""
import argparse
import json
import os
import sys

import numpy as np

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
OUT = r"D:/projPaperNew/results/head_cross_57"
R56 = r"D:/projPaperNew/results/head_attribution_56"
BANDS = ((0.0, 0.7), (0.7, 0.9), (0.9, 1.0))
SEED_VAL = 5705
LIGHT_A = r"D:/projPaperNew/results/head_capacity_55/lights/A.pt"
N_ORIGIN = 64
NBAND = 32


def fields(t, q_xy, q_om, q_ins):
    """Interpolated P_A,P_N,D_A,D_N and coverage on fixed queries."""
    import cross57_lib as L
    el = dict(cen=t["ell_cen"], u=t["ell_u"], f1=t["ell_f1"], f2=t["ell_f2"],
              a=float(t["ell_ab"][0]), b=float(t["ell_ab"][1]))
    Pm = {"A": L.Marginal(t["pos_xy"].astype(np.float64), t["PA"]),
          "N": L.Marginal(t["pos_xy"].astype(np.float64), t["PN"])}
    Dm = {"A": L.Marginal(-t["dirs"], t["DA"], max_dist=2 * np.sin(np.deg2rad(1.5))),
          "N": L.Marginal(-t["dirs"], t["DN"], max_dist=2 * np.sin(np.deg2rad(1.5)))}
    out = {}
    for s in ("A", "N"):
        p, pc = Pm[s](q_xy)
        d, dc = Dm[s](q_om)
        out["P" + s] = p; out["D" + s] = d
        out["covP" + s] = pc; out["covD" + s] = dc
    cov = q_ins & out["covPA"] & out["covDA"] & out["covPN"] & out["covDN"]
    prod = {"AA": out["PA"] * out["DA"], "NA": out["PN"] * out["DA"],
            "AN": out["PA"] * out["DN"], "NN": out["PN"] * out["DN"]}
    return out, prod, cov


def rel_l1(v2, v1, w, m):
    num = (w[m, None] * np.abs(v2[m] - v1[m])).sum(0)
    den = (w[m, None] * np.abs(v1[m])).sum(0)
    return (num / np.maximum(den, 1e-30)).tolist()


def compare(ref, alt, q, w, label, rep):
    f1, p1, c1 = fields(ref, q["xy"], q["om"], q["ins"])
    f2, p2, c2 = fields(alt, q["xy"], q["om"], q["ins"])
    m = c1 & c2
    res = {"pair": label, "n_queries": int(len(w)), "n_covered_both": int(m.sum()),
           "coverage_ref": float((c1 & q["ins"]).mean()),
           "coverage_alt": float((c2 & q["ins"]).mean()),
           "weighted_rel_l1": {}, "per_group": {}, "per_band": {},
           "mode_contrast": {}}
    for k in ("PA", "PN", "DA", "DN", "AA", "NA", "AN", "NN"):
        a = f1[k] if k in f1 else p1[k]
        b = f2[k] if k in f2 else p2[k]
        res["weighted_rel_l1"][k] = rel_l1(b, a, w, m)
    for grp in sorted(set(q["g"].tolist())):
        mm = m & (q["g"] == grp)
        if mm.sum() == 0:
            continue
        gres = {}
        for k in ("AA", "NA", "AN", "NN"):
            gres[k] = rel_l1(p2[k], p1[k], w, mm)
        res["per_group"][str(int(grp))] = gres
    for b, (lo, hi) in enumerate(BANDS):
        mm = m & (q["band"] == b)
        if mm.sum() == 0:
            continue
        gres = {}
        for k in ("AA", "NA", "AN", "NN"):
            gres[k] = rel_l1(p2[k], p1[k], w, mm)
        res["per_band"][str(b)] = gres
    # key-frame mode contrasts: does the position/direction effect change?
    for grp in sorted(set(q["g"].tolist())):
        mm = m & (q["g"] == grp)
        if mm.sum() == 0:
            continue
        gres = {}
        for k in ("AA", "NA", "AN", "NN"):
            i1 = (w[mm, None] * p1[k][mm]).sum(0)
            i2 = (w[mm, None] * p2[k][mm]).sum(0)
            gres[k] = {"ref": i1.tolist(), "alt": i2.tolist(),
                       "rel": ((i2 - i1) / np.maximum(np.abs(i1), 1e-30)).tolist()}
        # contrasts used by score57
        def con(tab):
            return {"position": 0.5 * ((tab["NA"] - tab["AA"]) + (tab["NN"] - tab["AN"])),
                    "direction": 0.5 * ((tab["AN"] - tab["AA"]) + (tab["NN"] - tab["NA"])),
                    "interaction": tab["NN"] - tab["NA"] - tab["AN"] + tab["AA"]}
        c_ref, c_alt = con({k: np.asarray(v["ref"]) for k, v in gres.items()}), \
            con({k: np.asarray(v["alt"]) for k, v in gres.items()})
        gres["contrasts"] = {k: {"ref": c_ref[k].tolist(), "alt": c_alt[k].tolist(),
                                 "rel": ((c_alt[k] - c_ref[k])
                                         / np.maximum(np.abs(c_ref[k]), 1e-30)).tolist()}
                             for k in c_ref}
        res["mode_contrast"][str(int(grp))] = gres
    vals = [v for k, v in res["weighted_rel_l1"].items() if k in ("AA", "NA", "AN", "NN")]
    res["max_product_rel_l1"] = float(np.max(vals))
    rep.append(res)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=os.path.join(OUT, "table57.npz"))
    ap.add_argument("--alt", default=os.path.join(OUT, "table57_s5702.npz"))
    ap.add_argument("--res", default="", help="higher-resolution table (96 grid)")
    ap.add_argument("--cells-only", action="store_true",
                    help="debug: run only the table-A cell cross-check")
    ap.add_argument("--pre-ci", type=int, default=-1,
                    help="debug: apply this frame rotation before the reference frame")
    ap.add_argument("--esc-a", default="", help="escalated table, direction seed A")
    ap.add_argument("--esc-b", default="", help="escalated table, direction seed B")
    ap.add_argument("--cells", type=int, default=512)
    ap.add_argument("--out", default=os.path.join(OUT, "validate57.json"))
    args = ap.parse_args()
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import yaml
    from pathlib import Path
    sys.path.insert(0, r"D:/projPaperNew/tools")
    sys.path.insert(0, r"D:/projPaperNew/experiments")
    sys.path.insert(0, r"D:/projPaperNew/Head_5_7")
    import head_gs_bounded_shell_eval  # noqa: F401
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator
    import cross57_lib as L

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(CFG).parent / "nerfstudio_models"
    cfg.pipeline.gs_env_checkpoint = Path(LIGHT_A)
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    print("pipeline ready", flush=True)
    scene = pipeline.sdf_scene
    env = scene.environment()
    dm = pipeline.datamanager
    rot = pipeline.rotater
    sdf = pipeline.sdf_object

    ref = dict(np.load(args.ref))
    el = dict(cen=ref["ell_cen"], u=ref["ell_u"], f1=ref["ell_f1"], f2=ref["ell_f2"],
              a=float(ref["ell_ab"][0]), b=float(ref["ell_ab"][1]))
    b56 = json.load(open(os.path.join(R56, "build56.json")))
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    stem2j = {f[:-4]: j for j, f in enumerate(files)}
    frames = list(zip(b56["calib_files"], b56["calib_groups"]))
    xy, om, w, ins, grp, band = [], [], [], [], [], []
    for stem, g in frames:
        j = stem2j[stem[:-4]] if stem.endswith(".exr") else stem2j[stem]
        sensor = MitsubaSensorGenerator(dm.mi_train_dataset.cameras.to(pipeline.device),
                                        dm.train_dataparser_outputs.dataparser_scale,
                                        dm.train_camera_optimizer, filter_type="box")(j)
        batch = dm.cached_train[j]
        idx = int(batch.get("image_idx", j))
        rot.apply_sdf_scene(scene, idx)
        rot.apply_mi_sensor(sensor, idx)
        H_, W_ = batch["image"].shape[0], batch["image"].shape[1]
        import cv2
        pth = Path(str(dm.mi_train_dataparser_outputs.image_filenames[j]))
        m = cv2.imread(str(pth.parent.parent / "masks" / (pth.stem + ".png")),
                       cv2.IMREAD_GRAYSCALE)
        ys, xs = np.nonzero(m > 127)
        pos = np.stack([((xs + .5) / W_), ((ys + .5) / H_)], -1).astype(np.float32)
        ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5),
                                   mi.Point2f(pos[:, 0], pos[:, 1]),
                                   mi.Point2f(0.5, 0.5), mi.Bool(True))
        pi = sdf.ray_intersect_preliminary(ray, active=mi.Bool(True))
        tt = np.asarray(pi.t).reshape(-1)
        hit = np.isfinite(tt) & (tt > 0)
        si = sdf.compute_surface_interaction(ray, pi.t)
        sp = np.asarray(si.p).reshape(-1, 3).astype(np.float64)
        sn = np.asarray(si.n).reshape(-1, 3).astype(np.float64)
        sn /= np.maximum(np.linalg.norm(sn, axis=1, keepdims=True), 1e-12)
        rd = np.asarray(ray.d).reshape(-1, 3).astype(np.float64)
        rd /= np.maximum(np.linalg.norm(rd, axis=1, keepdims=True), 1e-12)
        good = hit & (-(sn * rd).sum(1) > 0.3)
        sp = sp[good]
        s_env = env.gs_scale
        inv = env.world_transform().inverse()
        og = mi.Point3f(mi.Float(sp[:, 0].astype(np.float32)),
                        mi.Float(sp[:, 1].astype(np.float32)),
                        mi.Float(sp[:, 2].astype(np.float32)))
        pc = inv.transform_affine(og)
        O = np.stack([(np.asarray(pc.z) * 2 - 1) * s_env,
                      (np.asarray(pc.x) * 2 - 1) * s_env,
                      (np.asarray(pc.y) * 2 - 1) * s_env], 1).astype(np.float64)
        rng = np.random.default_rng([SEED_VAL, j])
        sel = rng.choice(len(O), min(N_ORIGIN, len(O)), replace=False)
        O = O[sel]
        for b, (lo, hi) in enumerate(BANDS):
            u1 = rng.random((len(O), NBAND)); u2 = rng.random((len(O), NBAND))
            r = np.sqrt(lo * lo + u1 * (hi * hi - lo * lo)); th = 2 * np.pi * u2
            xyn = np.stack([r * np.cos(th), r * np.sin(th)], 2)
            P = (el["cen"][None, None] + el["a"] * xyn[..., :1] * el["f1"][None, None]
                 + el["b"] * xyn[..., 1:] * el["f2"][None, None])
            dd = P - O[:, None, :]
            t = np.linalg.norm(dd, axis=-1)
            D = dd / t[..., None]
            du = np.abs(D @ el["u"])
            area = np.pi * el["a"] * el["b"] * (hi * hi - lo * lo)
            ww = (area / NBAND) * du / np.maximum(t * t, 1e-12)
            xy.append(xyn.reshape(-1, 2)); om.append((-D).reshape(-1, 3))
            w.append(ww.reshape(-1)); ins.append(np.ones(w[-1].shape, bool))
            grp.append(np.full(w[-1].shape, float(g)))
            band.append(np.full(w[-1].shape, b))
    q = {"xy": np.concatenate(xy), "om": np.concatenate(om),
         "w": np.concatenate(w), "ins": np.concatenate(ins),
         "g": np.concatenate(grp), "band": np.concatenate(band)}
    print("queries", len(q["w"]), flush=True)
    rep = {"step": int(step), "seed_validation": SEED_VAL, "n_origin": N_ORIGIN,
           "nband": NBAND, "ref": os.path.basename(args.ref),
           "alt": os.path.basename(args.alt), "pairs": []}
    alt = np.load(args.alt)
    print("alt table loaded", flush=True)
    compare(ref, alt, q, q["w"], "ref_vs_s5702", rep["pairs"])
    print("pair 5702 done", flush=True)
    if args.res:
        restab = np.load(args.res)
        print("res table loaded", flush=True)
        compare(ref, restab, q, q["w"], "ref_vs_96grid", rep["pairs"])
        print("pair 96 done", flush=True)
    if args.esc_a and args.esc_b:
        za = np.load(args.esc_a); zb = np.load(args.esc_b)
        print("escalated tables loaded", flush=True)
        compare(za, zb, q, q["w"], "esc128_a_vs_b", rep["pairs"])
        print("pair esc done", flush=True)
    if args.cells_only:
        print("cells-only debug", flush=True)
    # table A vs native emitter on sampled cells (same world query path)
    from emitters.vMF import VonMisesFisherEmitter
    from emitters.nerf import NeRFEmitter
    rngc = np.random.default_rng(5706)
    nx, nd = ref["A_table"].shape[0], ref["A_table"].shape[1]
    ci = rngc.integers(0, nx, args.cells); cj = rngc.integers(0, nd, args.cells)
    Pg = ref["positions"][ci] - ref["dists"][cj, None] * ref["dirs"][cj]
    Dg = ref["dirs"][cj]
    # the table was queried under the reference frame's rotation; restore it
    ref_ci = int(ref["ref_camera_idx"]) if "ref_camera_idx" in ref else 2
    if args.pre_ci >= 0:
        rot.apply_sdf_scene(scene, args.pre_ci)
        print("pre rotation", args.pre_ci, "T", mi.traverse(env)['to_world'].matrix, flush=True)
    rot.apply_sdf_scene(scene, ref_ci)
    print("ref rotation", ref_ci, "T", mi.traverse(env)['to_world'].matrix, flush=True)
    s_env2 = env.gs_scale
    T2 = env.world_transform()
    pc2 = mi.Point3f(mi.Float(((Pg[:, 1] / s_env2 + 1) / 2).astype(np.float32)),
                     mi.Float(((Pg[:, 2] / s_env2 + 1) / 2).astype(np.float32)),
                     mi.Float(((Pg[:, 0] / s_env2 + 1) / 2).astype(np.float32)))
    dc2 = mi.Vector3f(mi.Float(Dg[:, 1].astype(np.float32)),
                      mi.Float(Dg[:, 2].astype(np.float32)),
                      mi.Float(Dg[:, 0].astype(np.float32)))
    pw2 = T2.transform_affine(pc2); dw2 = T2.transform_affine(dc2)
    o = np.stack([np.asarray(pw2.x), np.asarray(pw2.y), np.asarray(pw2.z)], 1)
    d = np.stack([np.asarray(dw2.x), np.asarray(dw2.y), np.asarray(dw2.z)], 1)
    si = mi.SurfaceInteraction3f()
    si.p = mi.Point3f(mi.Float(o[:, 0].astype(np.float32)),
                      mi.Float(o[:, 1].astype(np.float32)),
                      mi.Float(o[:, 2].astype(np.float32)))
    si.wi = mi.Vector3f(mi.Float((-d[:, 0]).astype(np.float32)),
                        mi.Float((-d[:, 1]).astype(np.float32)),
                        mi.Float((-d[:, 2]).astype(np.float32)))
    A_nat = np.asarray(VonMisesFisherEmitter.eval(env, si, True), np.float64).reshape(-1, 3)
    A_tab = ref["A_table"][ci, cj].astype(np.float64)
    rel_cell = np.abs(A_tab - A_nat).sum(0) / np.maximum(np.abs(A_nat).sum(0), 1e-30)
    integ = A_tab.sum(0); integ_n = A_nat.sum(0)
    print("A_tab mean", A_tab.mean(0), "A_nat mean", A_nat.mean(0),
          "o range", o.min(0), o.max(0), flush=True)
    rep["table_a_cells"] = {"cells": int(args.cells),
                            "rel_l1_cell": rel_cell.tolist(),
                            "rel_l1_cell_max": float(rel_cell.max()),
                            "integral_rel": ((integ - integ_n)
                                             / np.maximum(np.abs(integ_n), 1e-30)).tolist(),
                            "integral_rel_max": float(np.abs((integ - integ_n)
                                                            / np.maximum(np.abs(integ_n), 1e-30)).max())}
    print("table A cells rel", rep["table_a_cells"]["rel_l1_cell_max"],
          "integral", rep["table_a_cells"]["integral_rel_max"], flush=True)
    json.dump(rep, open(args.out, "w"), indent=1)
    if args.cells_only:
        return
    for p in rep["pairs"]:
        print(p["pair"], "max product rel L1", p["max_product_rel_l1"])
        for g, v in p["per_group"].items():
            print("  group", g, {k: round(max(x), 5) for k, x in v.items()})
        for g, v in p["mode_contrast"].items():
            print("  contrast", g, {k: [round(y, 4) for y in z["rel"]]
                                    for k, z in v["contrasts"].items()})
    print("WROTE", args.out)


if __name__ == "__main__":
    main()
