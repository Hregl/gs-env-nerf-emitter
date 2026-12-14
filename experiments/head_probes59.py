"""§5.9 corrected equal-area lamp-face probes (band-major geometry).

Fixes the §5.8 head_probes58 ordering bug: points [band,origin,sample] are
paired with band-major origins via paths59.band_rays, verified O+tD=P_target
(float64 maxabs <=1e-10), front-side hit rate 100% outside numerical edges.

Distance/visibility fixes:
  * GL->MI finite distance from transformed start/end including the 1e-4
    spawn offset (old code used the GL length as MI maxt: factor 1/(2s)=1.5);
  * native infinite shadow ray and finite probe ray reported separately;
  * integrator.ray_test with the SDF merged (validated, no catch-to-all-visible);
  * old scene.ray_test (no SDF) reported separately;
  * outward facing checked with the real SDF surface normal against the world
    direction toward the lamp; du>0 only identifies the lamp-plane side.

Outputs results/head_direction_59/probes59_{host}.json.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, r"D:/projPaperNew/experiments")
sys.path.insert(0, r"D:/projPaperNew/Head_5_9/Head_5_9")
import head_light59 as HL
import cross57_lib as L
import paths59

Y = HL.Y


def gl_world_point(P, W, s):
    return HL.gl_to_world(P, np.zeros_like(P), W, s)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True, choices=["gs", "nerf"])
    ap.add_argument("--lightpath", default=HL.LIGHT)
    ap.add_argument("--frames", default="0004,0066,0104,0166")
    ap.add_argument("--origins", type=int, default=2048)
    ap.add_argument("--nband", type=int, default=8)
    ap.add_argument("--seed", type=int, default=58)
    ap.add_argument("--outdir", default=HL.OUT)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    frames = [s.strip() for s in args.frames.split(",") if s.strip()]
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import drjit as dr
    d = HL.setup_host(args.host, args.lightpath, attach_nerf=(args.host == "gs"))
    pipeline, scene, dm, rot, env = d["pipeline"], d["scene"], d["dm"], d["rot"], d["env"]
    from emitters.vMF import VonMisesFisherEmitter
    from emitters.nerf import NeRFEmitter
    orig_gs = VonMisesFisherEmitter.eval
    stem2j, files = HL.frame_index_map(dm)
    el = HL.ellipse(HL.TABLE)
    integ = scene.integrator()
    sampler = mi.load_dict({"type": "independent"})
    assert getattr(integ, "sdf", None) is not None, "integrator SDF missing"
    out = {"host": args.host, "step": int(d["step"]), "origins": args.origins,
           "nband": args.nband, "seed": args.seed,
           "unit_checks": {"s_transformed_distance_factor_expected": 1.0 / (2 * 0.3333)},
           "sdf_active": True,
           "integrator_sdf_class": type(integ.sdf).__name__,
           "integrator_use_optix": bool(getattr(integ, "use_optix", None)),
           "frames": {}}
    OFF = 1e-4
    MARGIN = 2e-4
    oldp = os.path.join(r"D:/projPaperNew/results/head_sampling_58",
                        f"probes58_{args.host}.json")
    old_json = json.load(open(oldp)) if os.path.exists(oldp) else {}

    def ratio(num, den):
        return [float(x / y) if y > 0 else None for x, y in zip(num, den)]

    for stem in frames:
        j = stem2j[stem]
        idx = int(dm.cached_train[j].get("image_idx", j))
        rot.apply_sdf_scene(scene, idx)
        W = np.asarray(env.world_transform().matrix, np.float64).reshape(4, 4)
        s = float(env.gs_scale)
        z = np.load(f"{HL.OUT}/../head_sampling_58/native/"
                    f"waves58_{args.host}_{stem}_seed1_batch0_call0.npz")
        P_all = z["sample_P"].astype(np.float64)
        rng = np.random.default_rng([args.seed, j])
        sel = rng.choice(len(P_all), min(args.origins, len(P_all)), replace=False)
        P = P_all[sel]
        nO = len(P)
        bands_pts = []
        for lo, hi in HL.BANDS:
            u1 = rng.random((nO, args.nband))
            u2 = rng.random((nO, args.nband))
            r = np.sqrt(lo * lo + u1 * (hi * hi - lo * lo))
            th = 2 * np.pi * u2
            X = el["a"] * r * np.cos(th)
            Yl = el["b"] * r * np.sin(th)
            Pp = (el["cen"][None, None] + X[..., None] * el["f1"][None, None]
                  + Yl[..., None] * el["f2"][None, None])
            bands_pts.append(Pp)
        points = np.stack(bands_pts, 0)          # [3,nO,nband,3] band-major
        O, Ptar, D, tgl, ids, band = paths59.band_rays(P, points)
        # path59.band_rays check_rays enforces O+tD=P target atol 1e-10
        geo_err = float(np.abs(O + tgl[:, None] * D - Ptar).max())
        # old misordered ids for audit
        old_ids = np.repeat(np.arange(nO), 3 * args.nband)
        old_same = int((old_ids == ids).sum())
        # ellipse hit / band / dOmega
        ok, tplane, U, V = L.inside(O, D, el)
        rnorm = np.sqrt((U / el["a"]) ** 2 + (V / el["b"]) ** 2)
        du = D @ el["u"]
        front = du > 1e-6
        edge = (np.abs(du) <= 1e-6) | (tplane <= 0) | (rnorm > 1.0 - 1e-9)
        nonedge_front = front & (~edge)
        hit_rate_nonedge = float(ok[nonedge_front].mean()) if nonedge_front.any() else None
        # dOmega from the band construction (band-major) with t_GL = |P-O|
        u1reb = None
        # reconstruct area weight per row: area/nband*|D.u|/t^2
        # band index is available; hi/lo per band
        lo = np.array([HL.BANDS[b][0] for b in band])
        hi = np.array([HL.BANDS[b][1] for b in band])
        area = np.pi * el["a"] * el["b"] * (hi * hi - lo * lo)
        domega = (area / args.nband) * np.abs(du) / np.maximum(tgl * tgl, 1e-30)
        # world conversion and distance
        p_start, dw = HL.gl_to_world(O, D, W, s)
        p_end = gl_world_point(Ptar, W, s)
        dw_norm = np.linalg.norm(dw, axis=1)
        dist_world = np.linalg.norm(p_end - p_start, axis=1)
        dist_gl_canon = tgl / (2 * s)
        dist_ratio = dist_world / np.maximum(tgl, 1e-30)
        # offset start / finite maxt
        dwu = dw / np.maximum(dw_norm[:, None], 1e-30)
        ro_c = p_start + OFF * dwu
        rem = np.linalg.norm(p_end - ro_c, axis=1)
        maxt_c = rem - MARGIN
        ro_old = p_start + 1e-4 * dwu
        maxt_old = tgl - 2e-4

        def mk_ray(ro, rd, maxt):
            ray = mi.Ray3f(
                mi.Point3f(*[mi.Float(np.ascontiguousarray(ro[:, i], np.float32)) for i in range(3)]),
                mi.Vector3f(*[mi.Float(np.ascontiguousarray(rd[:, i], np.float32)) for i in range(3)]))
            if maxt is not None:
                ray.maxt = mi.Float(np.ascontiguousarray(maxt, np.float32))
            return ray

        def vis_scene(ro, maxt):
            ray = mk_ray(ro, dwu, maxt)
            return ~np.asarray(scene.ray_test(ray)).astype(bool)

        def vis_sdf(ro, maxt):
            ray = mk_ray(ro, dwu, maxt)
            res = integ.ray_test(scene, sampler, ray, depth=0, reparam=False)
            return ~np.asarray(res[0]).astype(bool)

        vis_scene_old = vis_scene(ro_old, maxt_old)
        vis_scene_correct = vis_scene(ro_c, maxt_c)
        vis_sdf_oldunit = vis_sdf(ro_old, maxt_old)
        vis_sdf_finite = vis_sdf(ro_c, maxt_c)
        vis_sdf_infinite = vis_sdf(ro_c, None)
        # real SDF normal at the origin
        xw = mi.Point3f(*[mi.Float(np.ascontiguousarray(p_start[:, i], np.float32)) for i in range(3)])
        sv = np.asarray(dr.migrate(dr.detach(integ.sdf.eval(xw)), dr.AllocType.Host), np.float64).reshape(-1)
        gw = integ.sdf.eval_grad(xw)
        ngrad = np.stack([np.asarray(dr.migrate(dr.detach(gw.x), dr.AllocType.Host), np.float64).reshape(-1),
                          np.asarray(dr.migrate(dr.detach(gw.y), dr.AllocType.Host), np.float64).reshape(-1),
                          np.asarray(dr.migrate(dr.detach(gw.z), dr.AllocType.Host), np.float64).reshape(-1)], 1)
        ngrad = ngrad / np.maximum(np.linalg.norm(ngrad, axis=1, keepdims=True), 1e-12)
        ndot = (ngrad * dwu).sum(1)
        outward = ndot > 0
        # light radiance A,N at origins with wi=-dw (world)
        A = np.zeros((len(O), 3), np.float64)
        N = np.zeros((len(O), 3), np.float64)
        for st in range(0, len(O), 65536):
            en = min(st + 65536, len(O))
            si = mi.SurfaceInteraction3f()
            si.p = mi.Point3f(*[mi.Float(np.ascontiguousarray(p_start[st:en, i], np.float32)) for i in range(3)])
            si.wi = mi.Vector3f(*[mi.Float(np.ascontiguousarray((-dwu[st:en, i]), np.float32)) for i in range(3)])
            env.set_guiding_weight(mi.Float(np.ones(en - st, np.float32)))
            for name, fn, arr in (("A", orig_gs, A), ("N", NeRFEmitter.eval, N)):
                r = fn(env, si, True)
                arr[st:en] = np.stack([
                    np.asarray(dr.migrate(dr.detach(r.x), dr.AllocType.Host), np.float64).reshape(-1),
                    np.asarray(dr.migrate(dr.detach(r.y), dr.AllocType.Host), np.float64).reshape(-1),
                    np.asarray(dr.migrate(dr.detach(r.z), dr.AllocType.Host), np.float64).reshape(-1)], 1)

        def stats(mask):
            mm = mask & ok
            if mm.sum() == 0:
                return {"n": 0, "coverage": float(mm.mean()), "w_sum": 0.0,
                        "N_over_A": [None] * 3, "Y_N_over_A": None, "count_N_over_A": [None] * 3}
            w = domega[mm]
            wA = (w[:, None] * A[mm]).sum(0)
            wN = (w[:, None] * N[mm]).sum(0)
            denY = (w * (A[mm] @ Y)).sum()
            numY = (w * (N[mm] @ Y)).sum()
            return {"n": int(mm.sum()), "coverage": float(mm.mean()),
                    "w_sum": float(w.sum()),
                    "sum_A": wA.tolist(), "sum_N": wN.tolist(),
                    "N_over_A": ratio(wN, wA),
                    "Y_N_over_A": float(numY / denY) if denY > 0 else None,
                    "count_N_over_A": ratio(np.abs(N[mm]).sum(0), np.abs(A[mm]).sum(0))}

        conds = {
            "corrected_sdf_finite": ok & vis_sdf_finite,
            "corrected_sdf_finite_du_pos": ok & vis_sdf_finite & (du > 0),
            "corrected_sdf_finite_outward": ok & vis_sdf_finite & outward,
            "corrected_sdf_finite_outward_du_pos": ok & vis_sdf_finite & outward & (du > 0),
            "corrected_infinite_vis": ok & vis_sdf_infinite,
            "corrected_sdf_oldunit_vis": ok & vis_sdf_oldunit,
            "corrected_scene_vis_correct_geom": ok & vis_scene_correct,
            "corrected_novis": ok,
            "sdf_finite_du_negative": ok & vis_sdf_finite & (du <= 0),
        }
        rec = {
            "n_probe": int(len(O)),
            "geometry": {
                "max_abs_O_plus_tD_minus_Ptarget": geo_err,
                "D_norm_max_dev": float(np.abs(np.linalg.norm(D, axis=1) - 1).max()),
                "old_order_same_ids": old_same, "old_order_total": int(len(ids)),
                "n_front_side": int(front.sum()), "n_nonedges": int(nonedge_front.sum()),
                "hit_rate_nonedges_front": hit_rate_nonedge,
                "n_edge": int(edge.sum()),
                "overall_hit_rate": float(ok.mean()),
                "band_counts": {str(b): int((band == b).sum()) for b in range(3)},
                "domega_sum_total": float(domega.sum()),
                "domega_sum_ok": float(domega[ok].sum()),
            },
            "distance": {
                "dist_world_over_tgl_median": float(np.median(dist_ratio)),
                "dist_world_over_tgl_min": float(dist_ratio.min()),
                "dist_world_over_tgl_max": float(dist_ratio.max()),
                "expected_1_over_2s": float(1.0 / (2 * s)),
                "dist_world_over_canonical_median": float(np.median(dist_world / np.maximum(dist_gl_canon, 1e-30))),
                "maxt_old_over_correct_median": float(np.median(maxt_old / maxt_c)),
                "rem_min": float(rem.min()), "maxt_c_min": float(maxt_c.min()),
            },
            "visibility": {
                "old_scene_vis_frac": float(vis_scene_old.mean()),
                "scene_correct_vis_frac": float(vis_scene_correct.mean()),
                "sdf_oldunit_vis_frac": float(vis_sdf_oldunit.mean()),
                "sdf_finite_vis_frac": float(vis_sdf_finite.mean()),
                "sdf_infinite_vis_frac": float(vis_sdf_infinite.mean()),
                "sdf_vs_scene_occluded_count": int((vis_scene_correct & ~vis_sdf_finite).sum()),
                "sdf_oldunit_vs_finite_diff": int((vis_sdf_oldunit != vis_sdf_finite).sum()),
                "sdf_infinite_vs_finite_diff": int((vis_sdf_infinite != vis_sdf_finite).sum()),
                "infinite_more_occluded_count": int((~vis_sdf_infinite & vis_sdf_finite).sum()),
                "finite_more_occluded_count": int((vis_sdf_infinite & ~vis_sdf_finite).sum()),
            },
            "normal": {
                "sdf_eval_abs_median": float(np.median(np.abs(sv))),
                "sdf_eval_abs_max": float(np.abs(sv).max()),
                "sdf_positive_frac": float((sv > 0).mean()),
                "ndot_percentiles": np.percentile(ndot, [1, 5, 50, 95, 99]).tolist(),
                "outward_frac": float(outward.mean()),
                "du_positive_frac": float((du > 0).mean()),
                "cross_tab": {"du_pos_outward": int(((du > 0) & outward).sum()),
                              "du_pos_inward": int(((du > 0) & ~outward).sum()),
                              "du_neg_outward": int(((du <= 0) & outward).sum()),
                              "du_neg_inward": int(((du <= 0) & ~outward).sum())},
            },
            "conditions": {k: stats(v) for k, v in conds.items()},
            "old_saved_conditions": old_json.get("frames", {}).get(stem, {}).get("conditions"),
            "old_saved_vis": {k: old_json.get("frames", {}).get(stem, {}).get(k)
                              for k in ("old_vis", "sdf_vis", "old_visible_sdf_hidden",
                                        "sdf_supported", "n_probe")},
        }
        # isolate effects relative to corrected main condition
        mainc = stats(ok & vis_sdf_finite)
        rec["effects"] = {
            "distance_unit_Y_change": (rec["conditions"]["corrected_sdf_oldunit_vis"]["Y_N_over_A"],
                                       mainc["Y_N_over_A"]),
            "sdf_visibility_Y_change": (rec["conditions"]["corrected_scene_vis_correct_geom"]["Y_N_over_A"],
                                        mainc["Y_N_over_A"]),
            "infinite_vs_finite_Y_change": (rec["conditions"]["corrected_infinite_vis"]["Y_N_over_A"],
                                            mainc["Y_N_over_A"]),
            "du_pos_Y_change": (mainc["Y_N_over_A"],
                                rec["conditions"]["corrected_sdf_finite_du_pos"]["Y_N_over_A"]),
            "outward_Y_change": (mainc["Y_N_over_A"],
                                 rec["conditions"]["corrected_sdf_finite_outward"]["Y_N_over_A"]),
        }
        out["frames"][stem] = rec
        print(f"[probes {args.host}] {stem} geo {geo_err:.2e} hits {hit_rate_nonedge} "
              f"old_vis {rec['visibility']['old_scene_vis_frac']:.3f} "
              f"sdf_vis {rec['visibility']['sdf_finite_vis_frac']:.3f} "
              f"Y_N/A corr {mainc['Y_N_over_A']} outward {rec['conditions']['corrected_sdf_finite_outward']['Y_N_over_A']} "
              f"du_pos {rec['conditions']['corrected_sdf_finite_du_pos']['Y_N_over_A']}", flush=True)
        with open(os.path.join(args.outdir, f"probes59_{args.host}.json"), "w") as fh:
            json.dump(out, fh, indent=1)
    print(f"[probes {args.host}] DONE", flush=True)


if __name__ == "__main__":
    main()
