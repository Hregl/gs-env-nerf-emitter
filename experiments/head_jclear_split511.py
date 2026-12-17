"""JClear actual changed-light split by object vs camera path rows.

Run stage J and stage JClear in separate processes:
  --stage J      (ordinary J forward, ledger capture, no cache)
  --stage JClear (separate process, clear511.jclear context around render)
For each of 4 probe frames x host, accumulates raw linear film images from
rows with pre-light obj_comp true (object) vs false (camera), then stage
JClear reports signed/absolute/squared differences vs saved J in
results/head_partition_511/jclear_light_split.json.
"""
import argparse
import gc
import json
import os
import sys
import time

import av  # noqa: F401,E402
import numpy as np
import torch

ROOT = r"D:/projPaperNew"
for _p in (ROOT + "/experiments", ROOT + "/Head_5_9/Head_5_9",
           ROOT + "/Head_5_10", ROOT + "/Head_5_11", ROOT + "/tools"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")

HW = 512 * 512
FRAMES = ["0004", "0104", "0128", "0166"]
JKEY = "6b498afb5eaae0c8411f0a3b12bc5bad2449e9863ea86480a16dc44b82bc7887"
OUT = ROOT + "/results/head_partition_511"
SPLIT = OUT + "/jclear_split"


def split_images(ctx, dev="cuda"):
    T = torch.from_numpy(np.ascontiguousarray(ctx["pre_T_active"])).to(dev)
    L = torch.from_numpy(np.ascontiguousarray(ctx["L_active"])).to(dev)
    pix = torch.from_numpy(np.ascontiguousarray(ctx["pix"].astype(np.int64))).to(dev)
    inr = torch.from_numpy(np.ascontiguousarray(ctx["inrange"])).to(dev)
    bw = torch.from_numpy(np.ascontiguousarray(ctx["boxw"].astype(np.float32))).to(dev)
    obj = torch.from_numpy(np.ascontiguousarray(ctx["obj_comp"].astype(bool))).to(dev)
    counts = torch.from_numpy(np.maximum(ctx["counts"], 1).astype(np.float32)).to(dev)
    acc = {"obj": torch.zeros((3, HW), dtype=torch.float32, device=dev),
           "cam": torch.zeros((3, HW), dtype=torch.float32, device=dev)}
    CH = 1 << 21
    n = len(T)
    for st in range(0, n, CH):
        en = min(st + CH, n)
        w = (T[st:en] * L[st:en]) * bw[st:en, None]
        m = inr[st:en]
        pp = pix[st:en][m]
        ww = w[m]
        oo = obj[st:en][m]
        for name, sel in (("obj", oo), ("cam", ~oo)):
            if not bool(sel.any()):
                continue
            p2 = pp[sel]
            w2 = ww[sel]
            for c in range(3):
                acc[name][c].scatter_add_(0, p2, w2[:, c])
    out = {}
    for name in ("obj", "cam"):
        img = (acc[name] / counts[None, :]).T.cpu().numpy().reshape(512, 512, 3)
        out[name] = img
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["J", "JClear"])
    ap.add_argument("--host", required=True, choices=["gs", "nerf"])
    ap.add_argument("--frames", default=",".join(FRAMES))
    ap.add_argument("--spp", type=int, default=64)
    ap.add_argument("--jclear-cache", default=OUT + "/jclear_build")
    args = ap.parse_args()
    frames = [x.strip() for x in args.frames.split(",") if x.strip()]
    os.makedirs(SPLIT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import head_light59 as HL
    import head_dir59 as D59
    import head_mix511 as M511
    from nerfstudio.utils.mi_util import render_aggregate
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator
    from gs_env.shell_cuda import get_shell
    from gs_env import fast_query as fq
    d = HL.setup_host(args.host, HL.LIGHT, attach_nerf=(args.host == "gs"))
    pipeline, scene, dm, rot, env = (d["pipeline"], d["scene"], d["dm"],
                                     d["rot"], d["env"])
    M511.install(env, HL.TABLE)
    qc = get_shell(env.gs_env, fq.BOUNDARY)
    Jpath = os.path.join(HL.OUT, "lights", "J.npz")
    info = D59.install_dir(env, Jpath)
    if info["key"] != JKEY:
        raise SystemExit("J key mismatch")
    jclear_mod = None
    if args.stage == "JClear":
        import head_jclear511 as JCB
        import clear511
        jclear_mod, jc_meta = JCB.build_jclear(cache_dir=args.jclear_cache)
    box_gen = MitsubaSensorGenerator(
        dm.mi_train_dataset.cameras.to(pipeline.device),
        dm.train_dataparser_outputs.dataparser_scale,
        dm.train_camera_optimizer, filter_type="box")
    stem2j, _ = HL.frame_index_map(dm)
    if args.stage == "J":
        for stem in frames:
            j = stem2j[stem]
            idx_img = int(dm.cached_train[j].get("image_idx", j))
            sensor = box_gen(j)
            rot.apply_sdf_scene(scene, idx_img)
            rot.apply_mi_sensor(sensor, idx_img)
            sink = []
            M511.begin_unit(args.host, stem, 1, cache=None)
            M511.set_tag("J", expected_dir_key=JKEY, dir_kind="J",
                         capture_fp=False, capture_film=False, ledger=True,
                         nocache=True, ledger_sink=sink.append)
            t0 = time.perf_counter()
            render_aggregate(scene, sensor=sensor, spp=args.spp,
                             spp_per_batch=args.spp, power_of_two=False, seed=1,
                             denoise_no_gbuffer=False, params=pipeline.params)
            torch.cuda.synchronize()
            ctx = sink[0]
            im = split_images(ctx)
            p = os.path.join(SPLIT, f"{args.host}_{stem}_J.npz")
            np.savez_compressed(p, obj=im["obj"].astype(np.float32),
                                cam=im["cam"].astype(np.float32))
            print(f"[jclear_split J {args.host} {stem}] {time.perf_counter()-t0:.1f}s",
                  flush=True)
            del ctx, sink, im
            gc.collect()
            torch.cuda.empty_cache()
        return
    # JClear stage: separate process, only JClear under clear511 context
    allrec = {}
    jpath = os.path.join(OUT, "jclear_light_split.json")
    if os.path.exists(jpath):
        allrec = json.load(open(jpath, encoding="utf-8"))
    hostrec = allrec.setdefault(args.host, {"frames": {}})
    for stem in frames:
        j = stem2j[stem]
        idx_img = int(dm.cached_train[j].get("image_idx", j))
        sensor = box_gen(j)
        rot.apply_sdf_scene(scene, idx_img)
        rot.apply_mi_sensor(sensor, idx_img)
        sink = []
        M511.begin_unit(args.host, stem, 1, cache=None)
        M511.set_tag("JClear", expected_dir_key=JKEY, dir_kind="J",
                     capture_fp=False, capture_film=False, ledger=True,
                     nocache=True, ledger_sink=sink.append,
                     jclear_meta=jc_meta)
        import clear511
        dir_before = int(qc.dir_calls)
        t0 = time.perf_counter()
        with clear511.jclear(qc, jclear_mod, JKEY):
            render_aggregate(scene, sensor=sensor, spp=args.spp,
                             spp_per_batch=args.spp, power_of_two=False, seed=1,
                             denoise_no_gbuffer=False, params=pipeline.params)
            torch.cuda.synchronize()
        tw = time.perf_counter() - t0
        ctx = sink[0]
        imc = split_images(ctx)
        zj = np.load(os.path.join(SPLIT, f"{args.host}_{stem}_J.npz"))
        rec = {}
        for name in ("obj", "cam"):
            a = imc[name].astype(np.float64)
            b = zj[name].astype(np.float64)
            d = a - b
            rec[name] = {
                "sum_signed_Y": float((d @ np.array([.2126, .7152, .0722])).sum()),
                "sum_abs_Y": float(np.abs(d @ np.array([.2126, .7152, .0722])).sum()),
                "sum_signed_rgb": d.sum((0, 1)).tolist(),
                "sum_abs_rgb": np.abs(d).sum((0, 1)).tolist(),
                "sumsq_rgb": float((d * d).sum()),
                "max_abs": float(np.abs(d).max()),
                "base_sum_abs_Y": float(np.abs(b @ np.array([.2126, .7152, .0722])).sum()),
            }
        py = np.array([.2126, .7152, .0722])
        dlt = imc["obj"].astype(np.float64) + imc["cam"].astype(np.float64) \
            - zj["obj"].astype(np.float64) - zj["cam"].astype(np.float64)
        sobj = (imc["obj"].astype(np.float64) - zj["obj"].astype(np.float64)).sum((0, 1))
        scam = (imc["cam"].astype(np.float64) - zj["cam"].astype(np.float64)).sum((0, 1))
        rec["total"] = {
            "sum_signed_Y": float((dlt @ py).sum()),
            "sum_abs_Y": float(np.abs(dlt @ py).sum()),
            "sumsq_rgb": float((dlt * dlt).sum()),
            "max_abs": float(np.abs(dlt).max()),
            "rel_l1_objcam_closure": float(
                np.abs(sobj + scam - dlt.sum((0, 1))).sum() /
                max(np.abs(dlt.sum((0, 1))).sum(), 1e-30)),
        }
        rec.update({"wall_s": tw, "dir_calls_delta": int(qc.dir_calls) - dir_before,
                    "module_restored": bool(qc.mod is not jclear_mod),
                    "jclear_pyd_sha256": jc_meta.get("pyd_sha256")})
        hostrec["frames"][stem] = rec
        print(f"[jclear_split JClear {args.host} {stem}] {tw:.2f}s "
              f"obj signedY {rec['obj']['sum_signed_Y']:+.4f} "
              f"absY {rec['obj']['sum_abs_Y']:.4f} "
              f"cam signedY {rec['cam']['sum_signed_Y']:+.4f} "
              f"absY {rec['cam']['sum_abs_Y']:.4f}", flush=True)
        del ctx, sink, imc, zj
        gc.collect()
        torch.cuda.empty_cache()
    # aggregate host totals
    tot = {"obj": {}, "cam": {}, "total": {}}
    for name in tot:
        keys = [k for k in hostrec["frames"][frames[0]][name]
                if k.startswith("sum") or k == "max_abs"]
        for k in keys:
            vals = [hostrec["frames"][f][name][k] for f in frames]
            if isinstance(vals[0], list):
                tot[name][k] = np.sum(np.asarray(vals), 0).tolist()
            else:
                tot[name][k] = float(np.sum(vals))
    hostrec["aggregate"] = tot
    with open(jpath, "w", encoding="utf-8") as fh:
        json.dump(allrec, fh, indent=1)
    print("[jclear_split] wrote", jpath, flush=True)


if __name__ == "__main__":
    main()
