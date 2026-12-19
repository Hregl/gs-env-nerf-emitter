"""§5.14 native held-out 20-view renderer for one frozen arm per process.

Protocol (pre-registered in plan514.json):
  512x512, 256 spp, 4 batches x 64 spp, box filter, power_of_two=False,
  primal_spp_mult=1, average raw linear over the 4 batches, then one plain
  OptiX denoise (no G-buffer); eval_use_mask=True; seeds 0 and 1000 with
  sequences [0,1,2,3] and [1000,1001,1002,1003].
Each process installs the §5.14 restricted test whitelist (only the fixed 20
test frames), disables the eager training-image cache, reloads its own
step-2319 checkpoint and binds its own light/direction (no cross-host
substitution), renders the actual eval_dataset cameras/GT through
pipeline.get_mi_sensor, and exports the normalized evidence JSON.
"""
from __future__ import annotations
import argparse, gc, hashlib, json, math, os, shutil, sys, threading, time
from pathlib import Path

from head_common514 import *  # noqa: F401,F403
import head_guard514 as G
from head_common514 import (ROOT, REPO, RESULTS, TEST, GROUPS, SEEDS, SPP,
                            SPP_BATCH, ARMS, NEURAL, DATA_ROOT, dump, jsonify,
                            sha256_file, load_arm, srgb, clone_batch,
                            fg_metrics, rotation_record_novel,
                            expected_raw_sensor_matrix, sensor_to_world,
                            env_to_world, NERF_COUNTER, gs_stats, ge_stats,
                            dir_stats, peak_rss_mib, write_json_atomic,
                            T_MODULE, torch_param_digest)

EXPORT = RESULTS / "export" / "novel"
TIMING = RESULTS / "timing"
GT_DIR = RESULTS / "novel" / "gt"


class PeakMeter(threading.Thread):
    def __init__(self, period=0.25):
        super().__init__(daemon=True)
        self.period = period
        self.peak = 0
        self._stop_evt = threading.Event()

    def run(self):
        while not self._stop_evt.is_set():
            try:
                out = os.popen("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits").read()
                vals = [int(x.strip()) for x in out.strip().splitlines() if x.strip().isdigit()]
                if vals:
                    self.peak = max(self.peak, vals[0])
            except Exception:
                pass
            self._stop_evt.wait(self.period)

    def stop(self):
        self._stop_evt.set()
        self.join(timeout=3)


def ensure_gt_copy(stem):
    """Copy the paired held-out GT image/mask into the evidence directory."""
    GT_DIR.mkdir(parents=True, exist_ok=True)
    gt = GT_DIR / f"{stem}.exr"
    gm = GT_DIR / f"{stem}.png"
    src_img = DATA_ROOT / "images" / f"{stem}.exr"
    src_mask = DATA_ROOT / "masks" / f"{stem}.png"
    if not gt.exists():
        shutil.copyfile(str(src_img), str(gt))
    if not gm.exists():
        shutil.copyfile(str(src_mask), str(gm))
    return {"gt_exr": str(gt), "gt_exr_sha256": sha256_file(gt),
            "gt_mask": str(gm), "gt_mask_sha256": sha256_file(gm),
            "source_image": str(src_img), "source_mask": str(src_mask)}


def render_one(ctx, i, stem, seed, batch, expected_raw, rot_rec, timing=True):
    pipeline = ctx["pipeline"]
    scene = ctx["scene"]
    dm = ctx["dm"]
    qc = ctx["qc"]
    device = pipeline.device
    # verify local dataloader batch pairing
    if int(batch["image_idx"]) != int(i):
        raise RuntimeError(("batch image_idx mismatch", i, batch["image_idx"]))
    obs = batch["image"].detach().cpu().numpy().astype(np.float32)
    m = batch["mask"].detach().cpu().numpy()
    if m.ndim == 3:
        m = m[..., 0]
    mask_bool = m > 0.5
    fg_pixels = int(mask_bool.sum())
    if fg_pixels <= 0:
        raise RuntimeError(("empty foreground mask", stem))
    nerf0 = int(NERF_COUNTER["calls"])
    gs0 = gs_stats()
    ge0 = ge_stats()
    dir0 = int(getattr(qc, "dir_calls", 0)) if qc is not None else 0
    sensor_t0 = time.perf_counter()
    sensor = pipeline.get_mi_sensor(ctx["eval_cameras"], int(i), filter_type="box")
    t0 = time.perf_counter()
    pm_pre = PeakMeter(); pm_full = PeakMeter()
    pm_pre.start(); pm_full.start()
    try:
        from nerfstudio.utils.mi_util import render_aggregate
        with __import__("nerfstudio.utils.mi_util", fromlist=["disable_aabb"]).disable_aabb(pipeline.model):
            raw = render_aggregate(
                scene, sensor=sensor, spp=SPP, spp_per_batch=SPP_BATCH,
                power_of_two=False, seed=int(seed), denoise_no_gbuffer=False)
        torch.cuda.synchronize()
    finally:
        pm_pre.stop()
    render_end = time.perf_counter()
    den = mi.OptixDenoiser(input_size=(raw.shape[1], raw.shape[0]))
    img = den(raw)
    torch.cuda.synchronize()
    pm_full.stop()
    end = time.perf_counter()
    hot_total = float(end - sensor_t0)
    wall = float(end - t0)
    # rotation sensor/scene verification after stopping the timer
    actual_mat = sensor_to_world(sensor)
    rot_mat = rot_rec["_rotation_matrix"]
    exp_applied = rot_mat @ expected_raw
    pose_err = float(np.max(np.abs(actual_mat - exp_applied)))
    env_mat = env_to_world(pipeline)
    env_err = (float(np.max(np.abs(env_mat - rot_mat)))
               if env_mat is not None else float("nan"))
    rotation_ok = bool(pose_err <= 5e-4 and env_err <= 5e-4)
    if not rotation_ok:
        raise RuntimeError(("rotation verification failed", stem, seed, pose_err, env_err))
    nerf_queries = int(NERF_COUNTER["calls"] - nerf0)
    gs1 = gs_stats()
    ge1 = ge_stats()
    gs_calls = int(gs1["calls"] - gs0["calls"])
    gs_rays = int(gs1["rays"] - gs0["rays"])
    ge_calls = int(ge1["calls"] - ge0["calls"])
    dir_calls = int((getattr(qc, "dir_calls", 0) if qc is not None else 0) - dir0)
    if ctx["arm"] in NEURAL:
        if nerf_queries != 4:
            raise RuntimeError((ctx["arm"], "expected 4 native NeRF batches", nerf_queries))
        if gs_calls != 0 or gs_rays != 0:
            raise RuntimeError((ctx["arm"], "unexpected GS query", gs_calls, gs_rays))
    else:
        if nerf_queries != 0:
            raise RuntimeError((ctx["arm"], "GS arm issued NeRF query", nerf_queries, ge_calls))
        if gs_calls <= 0 or gs_rays <= 0:
            raise RuntimeError((ctx["arm"], "GS arm issued no GS query", gs_calls, gs_rays))
        if ge_calls <= 0:
            raise RuntimeError((ctx["arm"], "GS environment eval not called", ge_calls))
    if ctx["arm"] in ("J", "SF", "SU"):
        if dir_calls <= 0:
            raise RuntimeError((ctx["arm"], "direction calls missing", dir_calls))
    else:
        if dir_calls != 0:
            raise RuntimeError((ctx["arm"], "unexpected direction calls", dir_calls))

    raw_np = np.asarray(raw, dtype=np.float32)
    den_np = np.asarray(img, dtype=np.float32)
    raw_rgb = raw_np[..., :3]
    den_rgb = den_np[..., :3]
    if raw_rgb.shape[:2] != (512, 512) or den_rgb.shape[:2] != (512, 512):
        raise RuntimeError(("resolution", raw_rgb.shape, den_rgb.shape))
    # official metrics on denoised and raw linear predictions
    b2 = clone_batch(batch)
    out_den = {"rgb": torch.as_tensor(den_rgb, dtype=torch.float32, device=device)}
    met_den, _ = pipeline.model.get_image_metrics_and_images(out_den, b2)
    b2r = clone_batch(batch)
    out_raw = {"rgb": torch.as_tensor(raw_rgb, dtype=torch.float32, device=device)}
    met_raw, _ = pipeline.model.get_image_metrics_and_images(out_raw, b2r)
    fgm_den = fg_metrics(den_rgb, obs[..., :3], mask_bool)
    fgm_raw = fg_metrics(raw_rgb, obs[..., :3], mask_bool)
    for k, v in list(met_den.items()) + list(met_raw.items()):
        if isinstance(v, (float, int)) and not math.isfinite(float(v)):
            raise RuntimeError(("non-finite metric", stem, seed, k, v))
    # save linear EXRs (raw and denoised), BGR reversal matches historical cv2 EXR
    arm_dir = RESULTS / "novel" / ctx["arm"]
    raw_dir = arm_dir / "exr" / "raw"
    den_dir = arm_dir / "exr" / "den"
    raw_dir.mkdir(parents=True, exist_ok=True); den_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / f"{stem}_seed{seed}.exr"
    den_path = den_dir / f"{stem}_seed{seed}.exr"
    import cv2
    cv2.imwrite(str(raw_path), raw_rgb[..., ::-1])
    cv2.imwrite(str(den_path), den_rgb[..., ::-1])
    gt_info = ensure_gt_copy(stem)
    met = {
        "psnr": float(met_den["psnr"]), "ssim": float(met_den["ssim"]),
        "lpips": float(met_den["lpips"]), "mape": float(met_den.get("mape", float("nan"))),
        "raw_psnr": float(met_raw["psnr"]), "raw_ssim": float(met_raw["ssim"]),
        "raw_lpips": float(met_raw["lpips"]),
        "raw_mape": float(met_raw.get("mape", float("nan"))),
        "fg_srgb_mae": float(fgm_den["fg_srgb_mae"]),
        "fg_srgb_psnr": float(fgm_den["fg_srgb_psnr"]),
        "raw_fg_srgb_mae": float(fgm_raw["fg_srgb_mae"]),
        "raw_fg_srgb_psnr": float(fgm_raw["fg_srgb_psnr"]),
        "fg_pixels": fg_pixels,
        "nerf_queries": nerf_queries, "gs_query_rays": gs_rays,
        "gs_query_calls": gs_calls, "dir_calls": dir_calls,
        "sensor_index": int(i), "group": int(GROUPS[stem]),
        "rotation_ok": rotation_ok,
        "seed_sequence": list(range(int(seed), int(seed) + 4)),
        "ft_rotation_value": float(rot_rec["rotation_value"]),
        "ft_rotation_id": int(rot_rec["rotation_id"]),
        "ft_mapped_train_index": int(rot_rec["mapped_train_index"]),
        "raw_exr": str(raw_path), "den_exr": str(den_path),
        "raw_exr_sha256": sha256_file(raw_path),
        "den_exr_sha256": sha256_file(den_path),
        **gt_info,
        "timing": {
            "hot_total_s": hot_total, "wall_s": wall,
            "render_s": float(render_end - t0),
            "denoise_s": float(end - render_end),
            "sensor_s": float(t0 - sensor_t0),
            "peak_mib": int(pm_pre.peak), "peak_full_mib": int(pm_full.peak),
            "host_peak_rss_mib": peak_rss_mib(),
            "rotation_pose_max_abs_err": pose_err,
            "env_rotation_max_abs_err": env_err,
        },
        "rotation_matrices": {
            "expected_raw_to_world": expected_raw.tolist(),
            "applied_rotation_matrix": rot_mat.tolist(),
            "actual_sensor_to_world": actual_mat.tolist(),
            "environment_to_world": (None if env_mat is None else env_mat.tolist()),
        },
        "camera": {
            "local_index": int(i),
            "image_filename": ctx["eval_files"][int(i)],
            "mask_filename": ctx["eval_masks"][int(i)],
            "pose_max_abs_diff_meta": ctx["eval_meta_checks"][int(i)]["pose_max_abs_diff"],
        },
    }
    row = {k: met[k] for k in (
        "frame", "seed")} if False else None
    row = {
        "frame": stem, "seed": int(seed),
        "psnr": met["psnr"], "ssim": met["ssim"], "lpips": met["lpips"],
        "fg_srgb_mae": met["fg_srgb_mae"], "fg_pixels": met["fg_pixels"],
        "nerf_queries": met["nerf_queries"], "gs_query_rays": met["gs_query_rays"],
        "sensor_index": met["sensor_index"], "group": met["group"],
        "rotation_ok": met["rotation_ok"], "seed_sequence": met["seed_sequence"],
        "dir_calls": met["dir_calls"],
        "raw_psnr": met["raw_psnr"], "raw_ssim": met["raw_ssim"],
        "raw_lpips": met["raw_lpips"], "raw_fg_srgb_mae": met["raw_fg_srgb_mae"],
        "raw_fg_srgb_psnr": met["raw_fg_srgb_psnr"],
        "fg_srgb_psnr": met["fg_srgb_psnr"],
        "mape": met["mape"], "raw_mape": met["raw_mape"],
        "ft_rotation_value": met["ft_rotation_value"],
        "ft_rotation_id": met["ft_rotation_id"],
        "ft_mapped_train_index": met["ft_mapped_train_index"],
        "raw_exr": met["raw_exr"], "den_exr": met["den_exr"],
        "gt_exr": met["gt_exr"], "gt_mask": met["gt_mask"],
        "raw_exr_sha256": met["raw_exr_sha256"], "den_exr_sha256": met["den_exr_sha256"],
        "gt_exr_sha256": met["gt_exr_sha256"], "gt_mask_sha256": met["gt_mask_sha256"],
        "timing": met["timing"],
    }
    return row, met


def setup_ctx(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    G.install("novel")
    ctx = load_arm(arm, "novel", witness_dir=RESULTS / "novel" / "credentials",
                   require_guard=False)
    dm = ctx["dm"]
    pipeline = ctx["pipeline"]
    edp = dm.eval_dataset._dataparser_outputs
    ctx["eval_cameras"] = dm.eval_dataset.cameras.to(pipeline.device)
    ctx["eval_files"] = [os.path.basename(str(x)) for x in edp.image_filenames]
    ctx["eval_masks"] = [os.path.basename(str(x)) for x in edp.mask_filenames]
    ctx["eval_meta_checks"] = ctx["cred"]["eval_dataset"]["camera_pose_checks"]
    scale = float(dm.train_dataparser_outputs.dataparser_scale)
    if abs(scale - float(ctx["cred"]["eval_dataset"]["dataset_scale"])) > 1e-9:
        raise RuntimeError("dataset scale mismatch")
    # precompute raw sensor matrices and rotation mappings without image reads
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator
    gen = MitsubaSensorGenerator(ctx["eval_cameras"], scale, dm.train_camera_optimizer,
                                 filter_type="box")
    raw_mats = {}
    rot_recs = {}
    for i, stem in enumerate(TEST):
        s = gen(int(i))
        raw_mats[stem] = np.asarray(mi.traverse(s)["to_world"].matrix, dtype=np.float64)
        rec = rotation_record_novel(pipeline, i, stem)
        rot_recs[stem] = rec
    ctx["expected_raw_mats"] = raw_mats
    ctx["rotation_recs"] = rot_recs
    ctx["cred"]["rotation_mapping"] = {
        st: {k: v for k, v in rot_recs[st].items() if not k.startswith("_")}
        for st in TEST
    }
    ctx["cred"]["precomputed_sensor_check"] = "raw sensor matrices computed with MitsubaSensorGenerator on eval_dataset cameras"
    dump(ctx["cred"], RESULTS / "novel" / "credentials" / f"credentials_{arm}.json")
    return ctx


def export_obj(ctx, rows, timing_rows):
    arm = ctx["arm"]
    lk = lock_for(arm)
    return {
        "arm": arm, "mode": "novel", "step": 2319,
        "checkpoint_sha256": ctx["checkpoint_sha"],
        "source_config_sha256": ctx["source"]["source_config_sha256"],
        "reloaded": True, "training_updates": 0, "eval_use_mask": True,
        "spp": SPP, "spp_per_batch": SPP_BATCH,
        "width": 512, "height": 512, "filter": "box",
        "power_of_two": False, "primal_spp_mult": 1,
        "denoise": "optix_plain_no_gbuffer",
        "light_sha256": lk["light"], "dir_key": lk["direction"],
        "rows": rows,
        "timing": timing_rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--smoke", type=int, default=0,
                    help="technical smoke only: render first N frames seed0 to smoke dir (not export)")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    arm = args.arm
    t_all = time.time()
    ctx = setup_ctx(arm)
    arm_dir = RESULTS / "novel" / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    partial_path = arm_dir / "partial.json"
    rows_by_key = {}
    timing_by_frame = {}
    if args.resume and partial_path.exists():
        old = json.loads(partial_path.read_text(encoding="utf8"))
        for r in old.get("rows", []):
            if r.get("frame") in TEST and int(r.get("seed", -1)) in SEEDS:
                rows_by_key[(r["frame"], int(r["seed"]))] = r
        for x in old.get("timing", []):
            if x.get("frame") in TEST and float(x.get("seed", -1)) == 0:
                timing_by_frame[x["frame"]] = float(x["hot_total_s"])
        print(f"[novel {arm}] resume rows={len(rows_by_key)} timing={len(timing_by_frame)}", flush=True)

    frames = TEST[:args.smoke] if args.smoke else TEST
    seeds = [0] if args.smoke else SEEDS
    # warmup on first frame, seed 0 (not scored; warms kernels/denoiser)
    if not args.smoke or args.smoke > 0:
        i0 = 0
        stem0 = TEST[0]
        # warmup does not read GT batch
        sensor = ctx["pipeline"].get_mi_sensor(ctx["eval_cameras"], i0, filter_type="box")
        t0 = time.perf_counter()
        from nerfstudio.utils.mi_util import render_aggregate, disable_aabb
        with disable_aabb(ctx["pipeline"].model):
            raw = render_aggregate(ctx["scene"], sensor=sensor, spp=SPP,
                                   spp_per_batch=SPP_BATCH, power_of_two=False,
                                   seed=0, denoise_no_gbuffer=False)
        torch.cuda.synchronize()
        den = mi.OptixDenoiser(input_size=(raw.shape[1], raw.shape[0]))
        _ = den(raw)
        torch.cuda.synchronize()
        print(f"[novel {arm}] warmup {stem0} seed=0 {time.perf_counter()-t0:.2f}s", flush=True)

    # formal loop
    for i, stem in enumerate(frames):
        if args.smoke:
            _, batch = ctx["dm"].fixed_indices_eval_dataloader.get_data_from_image_idx(i)
        else:
            _, batch = ctx["dm"].fixed_indices_eval_dataloader.get_data_from_image_idx(i)
        for seed in seeds:
            key = (stem, int(seed))
            if key in rows_by_key and args.resume:
                row = rows_by_key[key]
                if not os.path.exists(row["den_exr"]) or not os.path.exists(row["raw_exr"]):
                    raise RuntimeError(("resume missing EXR", key))
                print(f"[novel {arm}] skip {stem} seed={seed} (resume)", flush=True)
                continue
            row, met = render_one(ctx, i, stem, int(seed), batch,
                                  ctx["expected_raw_mats"][stem],
                                  ctx["rotation_recs"][stem])
            rows_by_key[key] = row
            if int(seed) == 0:
                timing_by_frame[stem] = float(met["timing"]["hot_total_s"])
            print(f"[novel {arm}] {stem} seed={seed} psnr={row['psnr']:.6f} "
                  f"ssim={row['ssim']:.6f} lpips={row['lpips']:.6f} "
                  f"fgmae={row['fg_srgb_mae']:.6f} hot={met['timing']['hot_total_s']:.3f}s "
                  f"nerfq={row['nerf_queries']} gsq={row['gs_query_rays']} dir={row['dir_calls']} "
                  f"rot_ok={row['rotation_ok']}", flush=True)
            # save partial after each row
            rows_now = [rows_by_key[(f, s)] for f in TEST for s in SEEDS
                        if (f, s) in rows_by_key]
            dump({"arm": arm, "rows": rows_now,
                  "timing": [{"frame": f, "seed": 0, "hot_total_s": timing_by_frame[f]}
                             for f in TEST if f in timing_by_frame]},
                 partial_path)
            gc.collect(); torch.cuda.empty_cache()
    if args.smoke:
        print(f"[novel {arm}] SMOKE DONE rows={len(rows_by_key)}", flush=True)
        return
    rows = [rows_by_key[(f, s)] for f in TEST for s in SEEDS]
    missing = [(f, s) for f in TEST for s in SEEDS if (f, s) not in rows_by_key]
    if missing:
        raise RuntimeError(("missing rows", arm, missing))
    timing_rows = [{"frame": f, "seed": 0, "hot_total_s": float(timing_by_frame[f])}
                   for f in TEST]
    if len(timing_rows) != 20 or any(not (x["hot_total_s"] > 0) for x in timing_rows):
        raise RuntimeError("incomplete timing rows")
    export = export_obj(ctx, rows, timing_rows)
    EXPORT.mkdir(parents=True, exist_ok=True)
    dump(export, EXPORT / f"{arm}.json")
    after_td = torch_param_digest(ctx["pipeline"])
    before_td = ctx["cred"]["torch_param_digest_before_eval"]
    if after_td != before_td:
        raise RuntimeError(("model parameters changed during evaluation", before_td, after_td))
    ctx["cred"]["torch_param_digest_after_eval"] = after_td
    # timing detail (same clean process; seed0 interval excludes GT/metrics/export)
    hot = np.array([timing_by_frame[f] for f in TEST], dtype=float)
    peaks = [int(r["timing"]["peak_full_mib"]) for r in rows if int(r["seed"]) == 0]
    peak_pre = [int(r["timing"]["peak_mib"]) for r in rows if int(r["seed"]) == 0]
    tdetail = {
        "arm": arm, "mode": "novel_timing", "seed": 0, "frames": TEST,
        "caliber": "same clean per-arm process; warmup on 0009 seed0; hot_total_s = "
                   "pipeline.get_mi_sensor + rotation + render_aggregate(4x64 spp) + sync + "
                   "OptixDenoiser + sync; excludes GT/metrics/export/disk",
        "warmup_frame": TEST[0],
        "per_frame": [{"frame": f, "seed": 0,
                       "hot_total_s": float(timing_by_frame[f])} for f in TEST],
        "stats": {"mean": float(hot.mean()), "median": float(np.median(hot)),
                  "p90": float(np.percentile(hot, 90)), "min": float(hot.min()),
                  "max": float(hot.max()), "std": float(hot.std()), "n": int(len(hot))},
        "peak_gpu_mib": int(max(peaks)) if peaks else None,
        "peak_render_mib": int(max(peak_pre)) if peak_pre else None,
        "host_peak_rss_mib": peak_rss_mib(),
        "cold_start_s": float(time.time() - T_MODULE),
        "setup_s": float(ctx["load_s"]),
        "process_wall_s": float(time.time() - t_all),
        "checkpoint_sha256": ctx["checkpoint_sha"],
        "source_config_sha256": ctx["source"]["source_config_sha256"],
        "guard": G.summary(),
    }
    TIMING.mkdir(parents=True, exist_ok=True)
    dump(tdetail, TIMING / f"novel_timing_{arm}.json")
    ctx["cred"]["guard"] = G.summary()
    ctx["cred"]["process"] = {
        "rows": len(rows), "completed": True,
        "mean_psnr": float(np.mean([r["psnr"] for r in rows])),
        "mean_ssim": float(np.mean([r["ssim"] for r in rows])),
        "mean_lpips": float(np.mean([r["lpips"] for r in rows])),
        "mean_fg_srgb_mae": float(np.mean([r["fg_srgb_mae"] for r in rows])),
        "hot_mean_s": float(hot.mean()), "peak_gpu_mib": tdetail["peak_gpu_mib"],
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "process_wall_s": float(time.time() - t_all),
    }
    dump(ctx["cred"], RESULTS / "novel" / "credentials" / f"credentials_{arm}.json")
    print(f"[novel {arm}] DONE mean_psnr={np.mean([r['psnr'] for r in rows]):.6f} "
          f"hot_mean={hot.mean():.3f}s peak={tdetail['peak_gpu_mib']}MiB", flush=True)


if __name__ == "__main__":
    main()
