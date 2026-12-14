"""§5.9 Z/L native diagnostic partition checks.

Per host and replay frame, same 64-spp seed-1 wavefront rendered independently in
modes A, O, Z, L:
  * identical pre-light T and active mask across the four modes;
  * per-row A + O = Z + L on the post-light wavefront RGB (all rows);
  * linear raw full-image and foreground closure A + O = Z + L (rel L1 <= 1e-4);
  * native NeRF query counts match the partition sizes:
      O: U, Z: U_zero, L: U_nonzero, and U_zero + U_nonzero == U.
Outputs results/head_direction_59/zlcheck59_{host}.json.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, r"D:/projPaperNew/experiments")
sys.path.insert(0, r"D:/projPaperNew/Head_5_9/Head_5_9")
import head_light59 as HL
import head_mix59 as mix59


def rel_l1(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    return float(np.abs(a - b).sum() / max(np.abs(b).sum(), 1e-300))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True, choices=["gs", "nerf"])
    ap.add_argument("--frames", default="0004,0066,0104,0166")
    ap.add_argument("--spp", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lightpath", default=HL.LIGHT)
    ap.add_argument("--outdir", default=HL.OUT)
    args = ap.parse_args()
    frames = [s.strip() for s in args.frames.split(",") if s.strip()]
    os.makedirs(args.outdir, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import drjit as dr
    import torch
    from nerfstudio.utils.mi_util import render_aggregate
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator
    from integrators.reparam_split_light import ReparamSplitLightIntegrator
    from head_transport59 import mig, col3

    d = HL.setup_host(args.host, args.lightpath, attach_nerf=(args.host == "gs"))
    pipeline, scene, dm, rot, env = (d["pipeline"], d["scene"], d["dm"],
                                     d["rot"], d["env"])
    mix59.install(HL.TABLE, args.host)
    inner_el = ReparamSplitLightIntegrator.evaluate_light
    CAP = {"on": False}

    def wrap_el(self, scene_, var_dict):
        if CAP["on"]:
            pre = col3(var_dict["rgb"])
            active = mig(var_dict["active_s"], np.bool_)
            ret = inner_el(self, scene_, var_dict)
            post = col3(var_dict["rgb"])
            CAP["pre"] = pre
            CAP["post"] = post
            CAP["active"] = active
            return ret
        return inner_el(self, scene_, var_dict)

    ReparamSplitLightIntegrator.evaluate_light = wrap_el
    sensor_gen = MitsubaSensorGenerator(
        dm.mi_train_dataset.cameras.to(pipeline.device),
        dm.train_dataparser_outputs.dataparser_scale,
        dm.train_camera_optimizer, filter_type="box")
    stem2j, files = HL.frame_index_map(dm)
    rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))])
            for j in range(len(files))]

    out = {"host": args.host, "step": int(d["step"]), "spp": args.spp,
           "seed": args.seed, "light_sha256": HL.LIGHT_SHA, "frames": {}}

    for stem in frames:
        j = stem2j[stem]
        idx = int(dm.cached_train[j].get("image_idx", j))
        rot.apply_sdf_scene(scene, idx)
        sensor = sensor_gen(j)
        rot.apply_mi_sensor(sensor, idx)
        mask = HL.load_mask(stem, dm, cv2)
        T_stem = time.perf_counter()
        posts = {}
        pres = {}
        actives = {}
        raws = {}
        stats = {}
        recs = {}
        for mode in ("A", "O", "Z", "L"):
            mix59.MIX["mode"] = mode
            mix59.MIX["stats"] = {}
            CAP.clear()
            CAP["on"] = True
            t0 = time.perf_counter()
            raw = render_aggregate(scene, sensor=sensor, spp=args.spp,
                                   spp_per_batch=args.spp, power_of_two=False,
                                   seed=args.seed, denoise_no_gbuffer=False,
                                   params=pipeline.params)
            torch.cuda.synchronize()
            CAP["on"] = False
            raw_np = np.asarray(raw, np.float32)[..., :3].astype(np.float64)
            raws[mode] = raw_np
            posts[mode] = CAP["post"]
            pres[mode] = CAP["pre"]
            actives[mode] = CAP["active"]
            stats[mode] = dict(mix59.MIX.get("stats", {}))
            recs[mode] = {"wall_s": time.perf_counter() - t0,
                          "raw_mean": float(raw_np.mean()),
                          "n_post_rows": int(len(posts[mode]))}
            del raw
            torch.cuda.empty_cache()
            print(f"[zlcheck {args.host}] {stem} {mode} wall {recs[mode]['wall_s']:.2f}s "
                  f"stats { {k: stats[mode].get(k) for k in ('calls','U','U_zero','U_nonzero','N_queries')} }",
                  flush=True)
        pre_eq = {}
        for m in ("O", "Z", "L"):
            pre_eq[m] = {
                "bitwise_equal_to_A": bool(np.array_equal(pres[m], pres["A"])),
                "rel_l1_vs_A": rel_l1(pres[m], pres["A"]),
                "active_equal": bool(np.array_equal(actives[m], actives["A"])),
                "n_active": int(actives[m].sum())}
        # row-wise post identity on all rows
        lhs = posts["A"].astype(np.float64) + posts["O"].astype(np.float64)
        rhs = posts["Z"].astype(np.float64) + posts["L"].astype(np.float64)
        row_identity = {
            "n_rows": int(len(lhs)),
            "max_abs": float(np.abs(lhs - rhs).max()),
            "rel_l1": rel_l1(lhs, rhs),
            "sum_abs": float(np.abs(rhs).sum()),
            "bitwise_equal_frac": float((posts["A"].astype(np.float64) +
                                         posts["O"].astype(np.float64) ==
                                         posts["Z"].astype(np.float64) +
                                         posts["L"].astype(np.float64)).mean()),
            "A_post_sum": float(posts["A"].astype(np.float64).sum()),
            "O_post_sum": float(posts["O"].astype(np.float64).sum()),
            "Z_post_sum": float(posts["Z"].astype(np.float64).sum()),
            "L_post_sum": float(posts["L"].astype(np.float64).sum())}
        # raw image closure
        img_l = raws["A"] + raws["O"]
        img_r = raws["Z"] + raws["L"]
        raw_closure = {
            "rel_l1_full": rel_l1(img_l, img_r),
            "rel_l1_fg": rel_l1(img_l[mask], img_r[mask]),
            "max_abs_full": float(np.abs(img_l - img_r).max()),
            "max_abs_fg": float(np.abs(img_l[mask] - img_r[mask]).max()),
            "den_full": float(np.abs(img_r).sum()),
            "den_fg": float(np.abs(img_r[mask]).sum()),
            "A_plus_O_mean": float(img_l.mean()),
            "Z_plus_L_mean": float(img_r.mean())}
        partition = {}
        sA = stats["A"]
        for m in ("O", "Z", "L"):
            st = stats[m]
            partition[m] = {
                "U": int(st.get("U", -1)),
                "U_zero": int(st.get("U_zero", -1)),
                "U_nonzero": int(st.get("U_nonzero", -1)),
                "N_queries": int(st.get("N_queries", -1)),
                "partitions_complete": bool(st.get("partitions_complete", False)),
                "calls": int(st.get("calls", -1))}
        checks = {
            "pre_equal_all": all(pre_eq[m]["bitwise_equal_to_A"] and pre_eq[m]["active_equal"]
                                 for m in ("O", "Z", "L")),
            "row_identity_maxabs_le_1e5": bool(row_identity["max_abs"] <= 1e-5),
            "raw_full_le_1e4": bool(raw_closure["rel_l1_full"] <= 1e-4),
            "raw_fg_le_1e4": bool(raw_closure["rel_l1_fg"] <= 1e-4),
            "Z_N_eq_Uzero": bool(partition["Z"]["N_queries"] == partition["Z"]["U_zero"] ==
                                 partition["O"]["U_zero"]),
            "L_N_eq_Unonzero": bool(partition["L"]["N_queries"] == partition["L"]["U_nonzero"] ==
                                    partition["O"]["U_nonzero"]),
            "O_N_eq_U": bool(partition["O"]["N_queries"] == partition["O"]["U"]),
            "partition_complete": bool(partition["O"]["partitions_complete"] and
                                       partition["Z"]["U_zero"] + partition["Z"]["U_nonzero"] ==
                                       partition["Z"]["U"])}
        rec = {"group": float(rots[j]), "pre_identity": pre_eq,
               "row_identity": row_identity, "raw_closure": raw_closure,
               "partition": partition, "stats": stats, "records": recs,
               "checks": checks, "wall_s": time.perf_counter() - T_stem}
        out["frames"][stem] = rec
        print(f"[zlcheck {args.host}] {stem} pre {checks['pre_equal_all']} "
              f"rowmax {row_identity['max_abs']:.2e} "
              f"raw full/fg {raw_closure['rel_l1_full']:.2e}/{raw_closure['rel_l1_fg']:.2e} "
              f"checks {checks}", flush=True)
        with open(os.path.join(args.outdir, f"zlcheck59_{args.host}.json"), "w") as fh:
            json.dump(out, fh, indent=1)
    print(f"[zlcheck {args.host}] DONE", flush=True)


if __name__ == "__main__":
    main()
