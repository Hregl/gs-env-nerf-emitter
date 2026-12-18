"""Compare fast formal diagnostic route against full ledger route (both hosts).

For one frame/seed at 64 spp, renders CT,CZ,UC,UO in the full ledger path and
then in the fast formal path (fresh begin_unit, same tags order) and verifies
raw bitwise/rel equality, mask counts, diag counts, partition, selections,
source rows/calls and touch columns.  Writes validation/fastcheck512_{host}.json.
"""
import argparse, gc, hashlib, json, os, sys, time
import numpy as np

ROOT = r"D:/projPaperNew"
for _p in (ROOT + "/experiments", ROOT + "/Head_5_9/Head_5_9",
           ROOT + "/Head_5_10", ROOT + "/Head_5_11",
           ROOT + "/Head_5_12", ROOT + "/tools"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
JKEY = "6b498afb5eaae0c8411f0a3b12bc5bad2449e9863ea86480a16dc44b82bc7887"
MODES = ["CT", "CZ", "UC", "UO"]


def rel_l1(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    den = np.abs(b).sum()
    return float(np.abs(a - b).sum() / den) if den > 0 else None


def key_stats(st):
    dg = st.get("diag") or {}
    keys = ["C_rows", "C_touch_lit", "C_touch_1e12", "CT_rows", "CZ_rows",
            "CT1e12_rows", "CZ1e12_rows", "su_route_rows", "touch_cols",
            "C_blocked_detail", "su_route_by_label"]
    return {k: dg.get(k) for k in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True, choices=["gs", "nerf"])
    ap.add_argument("--frames", default="0004")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--spp", type=int, default=64)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    out_path = args.out or (ROOT + f"/results/head_shared_512/validation/fastcheck512_{args.host}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import torch
    import head_light59 as HL
    import head_dir59 as D59
    import head_mix512 as M
    from gs_env.shell_cuda import get_shell
    from gs_env import fast_query as fq
    from nerfstudio.utils.mi_util import render_aggregate
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator
    lock = json.load(open(ROOT + "/results/head_shared_512/lights512.lock.json", encoding="utf-8"))
    e_su = np.load(lock["lights"]["SU"]["e_path"], allow_pickle=False)
    e_j = np.load(lock["lights"]["J"]["e_path"], allow_pickle=False)
    delta = np.zeros((len(e_j) + 13, 3), np.float64)
    delta[:len(e_su)] = e_su - e_j
    d = HL.setup_host(args.host, HL.LIGHT, attach_nerf=(args.host == "gs"))
    pipeline, scene, dm, rot, env = (d["pipeline"], d["scene"], d["dm"], d["rot"], d["env"])
    if int(d["step"]) != 2319:
        raise SystemExit("host step")
    M.install(env, HL.TABLE)
    M.set_su_delta(delta)
    qc = get_shell(env.gs_env, fq.BOUNDARY)
    Jpath = ROOT + "/results/head_direction_59/lights/J.npz"
    info = D59.install_dir(env, Jpath)
    if info["kind"] != "J" or info["key"] != JKEY:
        raise SystemExit("J direction binding")
    stem2j, files = HL.frame_index_map(dm)
    box_gen = MitsubaSensorGenerator(
        dm.mi_train_dataset.cameras.to(pipeline.device),
        dm.train_dataparser_outputs.dataparser_scale,
        dm.train_camera_optimizer, filter_type="box")
    out = {"host": args.host, "seed": args.seed, "spp": args.spp, "step": int(d["step"]),
           "records": {}}
    for frame in [x.strip() for x in args.frames.split(",") if x.strip()]:
        j = stem2j[frame]
        idx_img = int(dm.cached_train[j].get("image_idx", j))
        sensor = box_gen(j)
        rot.apply_sdf_scene(scene, idx_img)
        rot.apply_mi_sensor(sensor, idx_img)
        cache = {"entries": {}}
        # ---- full ledger pass ----
        full_raw, full_st, full_mask = {}, {}, None
        M.begin_unit(args.host, frame, args.seed, cache=cache)
        for mode in MODES:
            sink = []
            M.set_tag(mode, expected_dir_key=JKEY, dir_kind="J",
                      capture_fp=False, capture_film=(mode == "CT"), ledger=True,
                      nocache=True, ledger_sink=sink.append)
            raw = render_aggregate(scene, sensor=sensor, spp=args.spp, spp_per_batch=args.spp,
                                   power_of_two=False, seed=args.seed,
                                   denoise_no_gbuffer=False, params=pipeline.params)
            torch.cuda.synchronize()
            if len(sink) != 1:
                raise SystemExit(f"full ledger sink count {len(sink)}")
            full_raw[mode] = np.asarray(raw, np.float32)[..., :3].copy()
            full_st[mode] = json.loads(json.dumps(M.MIX["stats"], default=str))
            if mode == "CT":
                full_mask = M.take_render_outputs()
            sink.clear()
            del raw
            gc.collect(); torch.cuda.empty_cache()
        # ---- fast formal pass ----
        fast_raw, fast_st, fast_mask = {}, {}, None
        M.begin_unit(args.host, frame, args.seed, cache=cache)
        for mode in MODES:
            M.set_tag(mode, expected_dir_key=JKEY, dir_kind="J",
                      capture_fp=False, capture_film=(mode == "CT"), ledger=False,
                      nocache=True, fast_formal=True)
            raw = render_aggregate(scene, sensor=sensor, spp=args.spp, spp_per_batch=args.spp,
                                   power_of_two=False, seed=args.seed,
                                   denoise_no_gbuffer=False, params=pipeline.params)
            torch.cuda.synchronize()
            fast_raw[mode] = np.asarray(raw, np.float32)[..., :3].copy()
            fast_st[mode] = json.loads(json.dumps(M.MIX["stats"], default=str))
            if mode == "CT":
                fast_mask = M.take_render_outputs()
            del raw
            gc.collect(); torch.cuda.empty_cache()
        rec = {"full_raw_mean": {m: float(full_raw[m].mean()) for m in MODES},
               "fast_raw_mean": {m: float(fast_raw[m].mean()) for m in MODES},
               "modes": {}, "mask": {}, "checks": {}}
        for m in MODES:
            fs, gs = full_st[m], fast_st[m]
            cmp = {
                "raw_rel_l1": rel_l1(fast_raw[m], full_raw[m]),
                "raw_max_abs": float(np.abs(fast_raw[m].astype(np.float64) -
                                            full_raw[m].astype(np.float64)).max()),
                "raw_bitwise": bool(np.array_equal(fast_raw[m], full_raw[m])),
                "n_active": [fs.get("n_active"), gs.get("n_active")],
                "selected_rows": [fs.get("selected_rows"), gs.get("selected_rows")],
                "source_rows": [fs.get("source_rows"), gs.get("source_rows")],
                "source_calls": [fs.get("source_calls"), gs.get("source_calls")],
                "partition511": [fs.get("partition511"), gs.get("partition511")],
                "regions": [fs.get("regions"), gs.get("regions")],
                "diag_full": key_stats(fs), "diag_fast": key_stats(gs),
                "diag_equal": bool(key_stats(fs) == key_stats(gs)),
                "partition_equal": bool(fs.get("partition511") == gs.get("partition511")),
                "selected_equal": bool(fs.get("selected_rows") == gs.get("selected_rows")),
                "source_rows_equal": bool(fs.get("source_rows") == gs.get("source_rows")),
                "source_calls_equal": bool(fs.get("source_calls") == gs.get("source_calls")),
                "fast_fp_count": len(gs.get("fingerprints", [])),
            }
            rec["modes"][m] = cmp
            rec["checks"][f"{m}_raw_exact"] = bool(cmp["raw_bitwise"] or
                                                   (cmp["raw_rel_l1"] is not None and
                                                    cmp["raw_rel_l1"] <= 1e-7 and
                                                    cmp["raw_max_abs"] <= 1e-6))
            rec["checks"][f"{m}_stats_equal"] = bool(
                cmp["diag_equal"] and cmp["partition_equal"] and cmp["selected_equal"] and
                cmp["source_rows_equal"] and cmp["source_calls_equal"] and
                cmp["fast_fp_count"] == 1)
        if full_mask is not None and fast_mask is not None:
            for k in ("cnt_obj", "cnt_cam", "cnt_all"):
                rec["mask"][k + "_equal"] = bool(np.array_equal(full_mask[k], fast_mask[k]))
                rec["checks"][k + "_equal"] = rec["mask"][k + "_equal"]
            rec["mask"]["mixed_pixels"] = [full_mask["mixed_pixels"], fast_mask["mixed_pixels"]]
            rec["mask"]["pure_obj_pixels"] = [full_mask["pure_obj_pixels"], fast_mask["pure_obj_pixels"]]
        rec["all_ok"] = bool(all(rec["checks"].values()))
        out["records"][frame] = rec
        print(f"[fastcheck {args.host} {frame}] all_ok={rec['all_ok']} checks={rec['checks']}",
              flush=True)
    out["all_ok"] = bool(all(r["all_ok"] for r in out["records"].values()))
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(f"[fastcheck {args.host}] DONE all_ok={out['all_ok']} {out_path}", flush=True)


if __name__ == "__main__":
    main()
