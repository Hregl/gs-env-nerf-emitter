"""§5.16R Hotdog held-out novel-view renderer for one frozen (root, arm).

Protocol (RUN_5_16R.md):
  fresh process, one root/arm; root=results/hotdog_transfer_516r/s<seed>
  (arms SU/J) or root=results/hotdog_transfer_516r/HR (arm N);
  installs the hotdog_guard516r novel whitelist (20 sealed TEST frames only),
  disables the eager training-image cache, reloads the frozen step-2319
  checkpoint from this arm's own config and binds its own frozen light /
  direction (GS arms) or its own native NeRF emitter (HR arm);
  512x512, 256 spp = 4 batches x 64 spp, box filter, power_of_two=False,
  primal_spp_mult=1, average raw linear over the 4 batches then one plain
  OptiX denoise (no G-buffer); render seeds 0 and 1000 with seed sequences
  [0,1,2,3] and [1000,1001,1002,1003]; eval_use_mask=True.
Exports root/export/novel/<arm>.json and root/novel/credentials/credentials_<arm>.json.
"""
from __future__ import annotations
import argparse, gc, json, math, os, sys, threading, time
from pathlib import Path

T_MODULE = time.time()
import hotdog_common516r as C
C.setup_runtime()
import numpy as np
import torch
import mitsuba as mi
import hotdog_guard516r as G

SPP = C.SPP
SPP_BATCH = C.SPP_BATCH
TEST = C.TEST
SEEDS = (0, 1000)
META = ("psnr", "ssim", "lpips", "fg_srgb_mae")
NERF_COUNTER = {"calls": 0, "rays": 0}


def install_nerf_counter():
    from emitters.nerf import NeRFEmitter
    if getattr(NeRFEmitter.eval, "_hotdog516r_counted", False):
        return
    orig = NeRFEmitter.eval

    def counted(self, si, active=True):
        NERF_COUNTER["calls"] += 1
        try:
            import drjit as dr
            NERF_COUNTER["rays"] += int(dr.width(si.p))
        except Exception:
            pass
        return orig(self, si, active)

    counted._hotdog516r_counted = True
    NeRFEmitter.eval = counted


def gs_stats():
    import emitters.gs_env_op as g
    return {"calls": int(g.GS_OP_STATS["calls"]),
            "rays": int(g.GS_OP_STATS["rays"])}


def ge_stats():
    try:
        import emitters.vMF as v
        return {"calls": int(v.GS_EVAL_STATS["calls"]),
                "N": int(v.GS_EVAL_STATS["N"]),
                "active": int(v.GS_EVAL_STATS["active"])}
    except Exception:
        return {"calls": 0, "N": 0, "active": 0}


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


def sensor_to_world(sensor):
    return np.asarray(mi.traverse(sensor)["to_world"].matrix, dtype=np.float64)


def env_to_world(pipeline):
    try:
        p = mi.traverse(pipeline.sdf_scene.environment())
        return np.asarray(p["to_world"].matrix, dtype=np.float64)
    except Exception:
        return None


def resolve_arm(root, arm):
    root = Path(root).resolve()
    if arm == "N":
        if root != (C.R / "HR").resolve():
            raise RuntimeError(("HR arm root must be results/hotdog_transfer_516r/HR", str(root)))
        hr = C.read(C.R / "hr516r.json")
        C.need(hr.get("name") == "HR" and hr.get("fresh") is True, "HR identity")
        C.need(list(hr.get("locks", {}).keys()) == ["N"], "HR lock key")
        lock = hr["locks"]["N"]
        C.need(lock["light"] is None and lock["direction"] is None, "HR lock light/direction")
        base = C.HR_DIR
        return {
            "root": root, "arm": "N", "lock": lock, "seed": None,
            "config": base / "config.yml",
            "checkpoint": base / "nerfstudio_models" / "step-000002319.ckpt",
            "light": None, "direction": None,
        }
    if arm not in ("SU", "J"):
        raise ValueError(arm)
    name = root.name
    if len(name) < 2 or name[0] != "s" or not name[1:].isdigit():
        raise RuntimeError(("GS root must be results/hotdog_transfer_516r/s<seed>", str(root)))
    seed = int(name[1:])
    if seed not in C.SEEDS:
        raise RuntimeError(("unknown formal seed", seed))
    ep = C.read(C.R / "endpoints516.json")
    C.need(int(ep["seeds"][str(seed)]["paired_steps_verified"] is True), "paired steps not verified")
    lock = ep["seeds"][str(seed)]["locks"][arm]
    base = C.GS_ROOT / f"s{seed}" / arm / "sdf-nerfacto" / "v1"
    light = C.LIGHT_DIR / ("A0.pt" if arm == "J" else "HU.pt")
    direction = C.LIGHT_DIR / "J.npz"
    return {
        "root": root, "arm": arm, "lock": lock, "seed": seed,
        "config": base / "config.yml",
        "checkpoint": base / "nerfstudio_models" / "step-000002319.ckpt",
        "light": light, "direction": direction,
    }


def setup_ctx(root, arm):
    info = resolve_arm(root, arm)
    root = info["root"]
    lock = info["lock"]
    for p in (info["config"], info["checkpoint"]):
        if not p.exists():
            raise RuntimeError(("missing frozen asset", str(p)))
    if C.sha256_file(info["config"]) != lock["config"]:
        raise RuntimeError(("source config sha mismatch", info["config"]))
    if C.sha256_file(info["checkpoint"]) != lock["checkpoint"]:
        raise RuntimeError(("checkpoint sha mismatch", info["checkpoint"]))
    if info["light"] is not None:
        if C.sha256_file(info["light"]) != lock["light"]:
            raise RuntimeError(("frozen light sha mismatch", info["light"]))
        if not info["direction"].exists():
            raise RuntimeError(("missing direction", str(info["direction"])))
    t0 = time.time()
    entry = C.load_train_pipeline(
        light_path=info["light"], cfg_path=info["config"], step=2319,
        direction_path=info["direction"],
        expected_light_sha=lock["light"], expected_dir_key=lock["direction"],
        expected_cfg_sha=lock["config"], mode="novel", env=None,
        witness_dir=root / "novel" / "credentials", guard=True)
    load_s = time.time() - t0
    pipeline = entry["pipeline"]
    scene = entry["scene"]
    dm = entry["dm"]
    qc = entry["qc"]
    cred = entry["cred"]
    ckpt_path = Path(entry["ckpt_path"]).resolve()
    if ckpt_path != info["checkpoint"].resolve():
        raise RuntimeError(("loaded checkpoint path mismatch", str(ckpt_path)))
    if C.sha256_file(ckpt_path) != lock["checkpoint"]:
        raise RuntimeError("loaded checkpoint sha changed")
    if C.sha256_file(info["config"]) != lock["config"]:
        raise RuntimeError("source config changed during load")
    env_obj = entry["env_obj"]
    arm_ok = arm in ("SU", "J", "N")
    if not arm_ok:
        raise RuntimeError(arm)
    # route verification at load
    if arm in ("SU", "J"):
        if getattr(env_obj, "gs_env", None) is None:
            raise RuntimeError((arm, "GS env not loaded"))
        if qc is None or qc._dir is None or qc.dir_key != lock["direction"]:
            raise RuntimeError((arm, "direction not installed with lock key"))
    else:
        if getattr(env_obj, "gs_env", None) is not None:
            raise RuntimeError("HR unexpectedly has gs_env")
        op = getattr(env_obj, "nerf_emitter_op", None)
        if op is None:
            raise RuntimeError("HR native NeRF emitter op missing")
        kw = getattr(op, "keywords", {})
        if "pipeline" in kw and kw.get("pipeline") is not pipeline:
            raise RuntimeError("HR NeRF emitter op not bound to loaded pipeline")
        if qc is not None:
            raise RuntimeError("HR unexpectedly has fast query")
    ev = C.verify_eval_dataset(pipeline, "novel", env=None)
    if ev["data_root"].replace("\\", "/").rstrip("/").endswith("/" + C.DATA.name) is False:
        raise RuntimeError("eval data_root mismatch")
    ctx = {
        "root": root, "arm": arm, "info": info, "lock": lock, "entry": entry,
        "pipeline": pipeline, "scene": scene, "dm": dm, "qc": qc, "cred": cred,
        "load_s": load_s, "eval_dataset": ev,
    }
    pipeline_device = pipeline.device
    ed = dm.eval_dataset
    ctx["eval_cameras"] = ed.cameras.to(pipeline_device)
    edp = ed._dataparser_outputs
    ctx["eval_files"] = [os.path.basename(str(x)) for x in edp.image_filenames]
    ctx["eval_masks"] = [os.path.basename(str(x)) for x in edp.mask_filenames]
    if ctx["eval_files"] != [f"{s}.exr" for s in TEST]:
        raise RuntimeError(("eval file order", ctx["eval_files"]))
    ctx["eval_meta_checks"] = {x["frame"]: x for x in ev["camera_pose_checks"]}
    scale = float(dm.train_dataparser_outputs.dataparser_scale)
    if abs(scale - float(ev["dataset_scale"])) > 1e-9:
        raise RuntimeError("dataset scale mismatch")
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator
    gen = MitsubaSensorGenerator(ctx["eval_cameras"], scale,
                                 dm.train_camera_optimizer, filter_type="box")
    raw_mats = {}
    rot_recs = {}
    for i, stem in enumerate(TEST):
        s = gen(int(i))
        raw_mats[stem] = np.asarray(mi.traverse(s)["to_world"].matrix, dtype=np.float64)
        rec = C.rotation_record_novel(pipeline, i, stem)
        rot_recs[stem] = rec
    ctx["expected_raw_mats"] = raw_mats
    ctx["rotation_recs"] = rot_recs
    cred["arm"] = arm
    cred["step"] = 2319
    cred["mode"] = "novel"
    cred["reloaded"] = True
    cred["training_updates"] = 0
    cred["eval_use_mask"] = True
    cred["eval_dataset"] = ev
    cred["rotation_mapping"] = {
        st: {k: v for k, v in rot_recs[st].items() if not k.startswith("_")}
        for st in TEST
    }
    cred["precomputed_sensor_check"] = (
        "raw sensor matrices computed with MitsubaSensorGenerator on eval_dataset cameras")
    cred["param_digest"] = C.param_digest(pipeline)
    cred["object_summary"] = {
        "note": "checkpoint/epoch identity verified by hashes; parameter digest recorded before/after evaluation",
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": cred["checkpoint_sha256"],
    }
    cred["torch_param_digest_before_eval"] = C.torch_param_digest(pipeline)
    fs = C.freeze_eval_state(pipeline)
    cred["freeze_state"] = fs
    ctx["cold_start_s"] = float(time.time() - T_MODULE)
    # record setup peak then reset torch peak for the formal render loop
    ctx["torch_peak_setup_mib"] = float(torch.cuda.max_memory_allocated() / 2**20)
    torch.cuda.reset_peak_memory_stats()
    C.dump(C.jsonify(cred), root / "novel" / "credentials" / f"credentials_{arm}.json")
    return ctx


def render_one(ctx, i, stem, seed, batch, expected_raw, rot_rec, raw_dir, den_dir):
    pipeline = ctx["pipeline"]
    scene = ctx["scene"]
    qc = ctx["qc"]
    arm = ctx["arm"]
    device = pipeline.device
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
    gs0 = gs_stats(); ge0 = ge_stats()
    dir0 = int(getattr(qc, "dir_calls", 0)) if qc is not None else 0
    sensor_t0 = time.perf_counter()
    sensor = pipeline.get_mi_sensor(ctx["eval_cameras"], int(i), filter_type="box")
    t0 = time.perf_counter()
    pm_pre = PeakMeter(); pm_full = PeakMeter()
    pm_pre.start(); pm_full.start()
    try:
        from nerfstudio.utils.mi_util import render_aggregate, disable_aabb
        with disable_aabb(pipeline.model):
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
    nerf_queries = int(NERF_COUNTER["calls"] - nerf0)
    gs1 = gs_stats(); ge1 = ge_stats()
    gs_rays = int(gs1["rays"] - gs0["rays"])
    gs_calls = int(gs1["calls"] - gs0["calls"])
    ge_calls = int(ge1["calls"] - ge0["calls"])
    dir_calls = int((getattr(qc, "dir_calls", 0) if qc is not None else 0) - dir0)
    # rotation verification after stopping timer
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
    if arm in ("N",):
        if nerf_queries != 4:
            raise RuntimeError((arm, "expected 4 native NeRF batches", nerf_queries))
        if gs_calls != 0 or gs_rays != 0:
            raise RuntimeError((arm, "unexpected GS query", gs_calls, gs_rays))
        if dir_calls != 0:
            raise RuntimeError((arm, "unexpected direction calls", dir_calls))
    else:
        if nerf_queries != 0:
            raise RuntimeError((arm, "GS arm issued NeRF query", nerf_queries))
        if gs_calls <= 0 or gs_rays <= 0:
            raise RuntimeError((arm, "GS arm issued no GS query", gs_calls, gs_rays))
        if ge_calls <= 0:
            raise RuntimeError((arm, "GS environment eval not called", ge_calls))
        if dir_calls <= 0:
            raise RuntimeError((arm, "direction calls missing", dir_calls))

    raw_np = np.asarray(raw, dtype=np.float32)
    den_np = np.asarray(img, dtype=np.float32)
    raw_rgb = raw_np[..., :3]
    den_rgb = den_np[..., :3]
    if raw_rgb.shape[:2] != (512, 512) or den_rgb.shape[:2] != (512, 512):
        raise RuntimeError(("resolution", raw_rgb.shape, den_rgb.shape))
    b2 = C.clone_batch(batch)
    out_den = {"rgb": torch.as_tensor(den_rgb, dtype=torch.float32, device=device)}
    met_den, _ = pipeline.model.get_image_metrics_and_images(out_den, b2)
    b2r = C.clone_batch(batch)
    out_raw = {"rgb": torch.as_tensor(raw_rgb, dtype=torch.float32, device=device)}
    met_raw, _ = pipeline.model.get_image_metrics_and_images(out_raw, b2r)
    fgm_den = C.fg_metrics(den_rgb, obs[..., :3], mask_bool)
    fgm_raw = C.fg_metrics(raw_rgb, obs[..., :3], mask_bool)
    for k, v in list(met_den.items()) + list(met_raw.items()):
        if isinstance(v, (float, int)) and not math.isfinite(float(v)):
            raise RuntimeError(("non-finite metric", stem, seed, k, v))
    import cv2
    raw_dir.mkdir(parents=True, exist_ok=True)
    den_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / f"{stem}_seed{seed}.exr"
    den_path = den_dir / f"{stem}_seed{seed}.exr"
    cv2.imwrite(str(raw_path), raw_rgb[..., ::-1])
    cv2.imwrite(str(den_path), den_rgb[..., ::-1])
    src_img = Path(ctx["eval_meta_checks"][stem]["image"])
    src_mask = Path(ctx["eval_meta_checks"][stem]["mask"])
    gt_exr_sha = C.sha256_file(src_img)
    gt_mask_sha = C.sha256_file(src_mask)
    timing = {
        "hot_total_s": hot_total, "wall_s": wall,
        "render_s": float(render_end - t0),
        "denoise_s": float(end - render_end),
        "sensor_s": float(t0 - sensor_t0),
        "peak_mib": int(pm_pre.peak), "peak_full_mib": int(pm_full.peak),
        "host_peak_rss_mib": C.peak_rss_mib(),
        "rotation_pose_max_abs_err": pose_err,
        "env_rotation_max_abs_err": env_err,
    }
    e_meta = ctx["eval_meta_checks"][stem]
    row = {
        "frame": stem, "seed": int(seed),
        "psnr": float(met_den["psnr"]), "ssim": float(met_den["ssim"]),
        "lpips": float(met_den["lpips"]),
        "fg_srgb_mae": float(fgm_den["fg_srgb_mae"]),
        "fg_srgb_psnr": float(fgm_den["fg_srgb_psnr"]),
        "fg_pixels": fg_pixels,
        "nerf_queries": nerf_queries, "gs_query_rays": gs_rays,
        "gs_query_calls": gs_calls, "dir_calls": dir_calls,
        "sensor_index": int(i), "group": int(C.GROUPS[stem]),
        "rotation_ok": rotation_ok,
        "seed_sequence": list(range(int(seed), int(seed) + 4)),
        "raw_psnr": float(met_raw["psnr"]), "raw_ssim": float(met_raw["ssim"]),
        "raw_lpips": float(met_raw["lpips"]),
        "raw_fg_srgb_mae": float(fgm_raw["fg_srgb_mae"]),
        "raw_fg_srgb_psnr": float(fgm_raw["fg_srgb_psnr"]),
        "mape": float(met_den.get("mape", 0.0)),
        "raw_mape": float(met_raw.get("mape", 0.0)),
        "ft_rotation_value": float(rot_rec["rotation_value"]),
        "ft_rotation_id": int(rot_rec["rotation_id"]),
        "ft_mapped_train_index": int(rot_rec["mapped_train_index"]),
        "raw_exr": str(raw_path), "den_exr": str(den_path),
        "raw_exr_sha256": C.sha256_file(raw_path),
        "den_exr_sha256": C.sha256_file(den_path),
        "gt_exr": str(src_img), "gt_mask": str(src_mask),
        "gt_exr_sha256": gt_exr_sha, "gt_mask_sha256": gt_mask_sha,
        "camera": {
            "local_index": int(i),
            "image_filename": ctx["eval_files"][int(i)],
            "mask_filename": ctx["eval_masks"][int(i)],
            "pose_max_abs_diff_meta": e_meta["pose_max_abs_diff"],
        },
        "timing": timing,
    }
    return row, timing


def export_obj(ctx, rows, timing_rows, tdetail):
    arm = ctx["arm"]
    lock = ctx["lock"]
    return {
        "arm": arm, "mode": "novel", "step": 2319,
        "checkpoint_sha256": ctx["cred"]["checkpoint_sha256"],
        "source_config_sha256": ctx["cred"]["source_config_sha256"],
        "reloaded": True, "training_updates": 0, "eval_use_mask": True,
        "spp": SPP, "spp_per_batch": SPP_BATCH,
        "width": 512, "height": 512, "filter": "box",
        "power_of_two": False, "primal_spp_mult": 1,
        "denoise": "optix_plain_no_gbuffer",
        "light_sha256": lock["light"], "dir_key": lock["direction"],
        "rows": rows,
        "timing": timing_rows,
        "timing_summary": {
            "mean": tdetail["stats"]["mean"], "median": tdetail["stats"]["median"],
            "p90": tdetail["stats"]["p90"], "min": tdetail["stats"]["min"],
            "max": tdetail["stats"]["max"], "std": tdetail["stats"]["std"],
            "n": tdetail["stats"]["n"],
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--arm", required=True, choices=["SU", "J", "N"])
    ap.add_argument("--smoke", type=int, default=0,
                    help="technical smoke only: first N TEST frames seed0, no export")
    args = ap.parse_args()
    t_all = time.time()
    ctx = setup_ctx(args.root, args.arm)
    root = ctx["root"]; arm = ctx["arm"]
    raw_base = C.WORK / "eval_raw" / root.name / arm / "novel"
    install_nerf_counter()
    frames = TEST[:args.smoke] if args.smoke else TEST
    seeds = (0,) if args.smoke else SEEDS
    rows = []
    timing_by_frame = {}
    # warmup on first TEST frame seed 0 (not scored)
    i0 = 0; stem0 = TEST[0]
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
    print(f"[novel {root.name}/{arm}] warmup {stem0} seed=0 {time.perf_counter()-t0:.2f}s", flush=True)
    for i, stem in enumerate(frames):
        _, batch = ctx["dm"].fixed_indices_eval_dataloader.get_data_from_image_idx(i)
        for seed in seeds:
            row, timing = render_one(
                ctx, i, stem, int(seed), batch,
                ctx["expected_raw_mats"][stem], ctx["rotation_recs"][stem],
                raw_base / "raw", raw_base / "den")
            rows.append(row)
            if int(seed) == 0:
                timing_by_frame[stem] = float(timing["hot_total_s"])
            print(f"[novel {root.name}/{arm}] {stem} seed={seed} psnr={row['psnr']:.6f} "
                  f"ssim={row['ssim']:.6f} lpips={row['lpips']:.6f} "
                  f"fgmae={row['fg_srgb_mae']:.6f} hot={timing['hot_total_s']:.3f}s "
                  f"nerfq={row['nerf_queries']} gsq={row['gs_query_rays']} "
                  f"ge={ge_stats()['calls']} dir={row['dir_calls']} "
                  f"rawpsnr={row['raw_psnr']:.6f} rot_ok={row['rotation_ok']}", flush=True)
            C.dump(C.jsonify(row), root / "novel" / "partial" /
                   f"{arm}_{stem}_seed{seed}.json")
            gc.collect()
            torch.cuda.empty_cache()
    if args.smoke:
        print(f"[novel {root.name}/{arm}] SMOKE DONE rows={len(rows)}", flush=True)
        return
    missing = [(f, s) for f in TEST for s in SEEDS
               if not any(r["frame"] == f and int(r["seed"]) == s for r in rows)]
    if missing:
        raise RuntimeError(("missing rows", arm, missing))
    if len(rows) != 40:
        raise RuntimeError(("novel row count", len(rows)))
    timing_rows = [{"frame": f, "seed": 0,
                    "hot_total_s": float(timing_by_frame[f])} for f in TEST]
    if len(timing_rows) != 20 or any(not (x["hot_total_s"] > 0) for x in timing_rows):
        raise RuntimeError("incomplete timing rows")
    after_td = C.torch_param_digest(ctx["pipeline"])
    before_td = ctx["cred"]["torch_param_digest_before_eval"]
    if after_td != before_td:
        raise RuntimeError(("model parameters changed during evaluation", before_td, after_td))
    ctx["cred"]["torch_param_digest_after_eval"] = after_td
    ctx["cred"]["param_digest_after_eval"] = C.param_digest(ctx["pipeline"])
    if ctx["cred"]["param_digest_after_eval"] != ctx["cred"]["param_digest"]:
        raise RuntimeError("param_digest changed during evaluation")
    hot = np.array([timing_by_frame[f] for f in TEST], dtype=float)
    seed0_rows = [r for r in rows if int(r["seed"]) == 0]
    peaks = [int(r["timing"]["peak_full_mib"]) for r in seed0_rows]
    peak_pre = [int(r["timing"]["peak_mib"]) for r in seed0_rows]
    torch_peak_eval = float(torch.cuda.max_memory_allocated() / 2**20)
    torch_peak_mib = max(float(ctx["torch_peak_setup_mib"]), torch_peak_eval)
    tdetail = {
        "arm": arm, "root": root.name, "mode": "novel_timing", "seed": 0,
        "frames": TEST,
        "caliber": ("same clean per-arm process; warmup on 0009 seed0 (excluded); "
                    "hot_total_s = pipeline.get_mi_sensor + rotation + "
                    "render_aggregate(256 spp, 4x64, box) + sync + OptixDenoiser(plain) + sync; "
                    "excludes GT/metrics/export/disk/scoring"),
        "warmup_frame": TEST[0],
        "per_frame": timing_rows,
        "stats": {"mean": float(hot.mean()), "median": float(np.median(hot)),
                  "p90": float(np.percentile(hot, 90)), "min": float(hot.min()),
                  "max": float(hot.max()), "std": float(hot.std()), "n": len(hot)},
        "peak_gpu_mib": int(max(peaks)) if peaks else None,
        "peak_render_mib": int(max(peak_pre)) if peak_pre else None,
        "torch_peak_setup_mib": ctx["torch_peak_setup_mib"],
        "torch_peak_eval_mib": torch_peak_eval,
        "torch_peak_mib": torch_peak_mib,
        "host_peak_rss_mib": C.peak_rss_mib(),
        "cold_start_s": float(time.time() - T_MODULE),
        "setup_s": float(ctx["load_s"]),
        "setup_cold_start_s": float(ctx["cold_start_s"]),
        "process_wall_s": float(time.time() - t_all),
        "checkpoint_sha256": ctx["cred"]["checkpoint_sha256"],
        "source_config_sha256": ctx["cred"]["source_config_sha256"],
        "guard": G.summary(),
    }
    export = export_obj(ctx, rows, timing_rows, tdetail)
    C.dump(C.jsonify(export), root / "export" / "novel" / f"{arm}.json")
    C.dump(C.jsonify(tdetail), root / "timing" / f"novel_timing_{arm}.json")
    ctx["cred"]["guard"] = G.summary()
    ctx["cred"]["process"] = {
        "rows": len(rows), "completed": True,
        "mean_psnr": float(np.mean([r["psnr"] for r in rows])),
        "mean_ssim": float(np.mean([r["ssim"] for r in rows])),
        "mean_lpips": float(np.mean([r["lpips"] for r in rows])),
        "mean_fg_srgb_mae": float(np.mean([r["fg_srgb_mae"] for r in rows])),
        "hot_mean_s": float(hot.mean()), "hot_median_s": float(np.median(hot)),
        "hot_p90_s": float(np.percentile(hot, 90)),
        "peak_gpu_mib": tdetail["peak_gpu_mib"],
        "torch_peak_mib": torch_peak_mib,
        "host_peak_rss_mib": tdetail["host_peak_rss_mib"],
        "cold_start_s": tdetail["cold_start_s"],
        "setup_s": tdetail["setup_s"],
        "process_wall_s": tdetail["process_wall_s"],
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    C.dump(C.jsonify(ctx["cred"]), root / "novel" / "credentials" / f"credentials_{arm}.json")
    print(f"[novel {root.name}/{arm}] DONE mean_psnr={ctx['cred']['process']['mean_psnr']:.6f} "
          f"hot_mean={hot.mean():.3f}s median={np.median(hot):.3f}s "
          f"p90={np.percentile(hot, 90):.3f}s peak={tdetail['peak_gpu_mib']}MiB "
          f"torch_peak={torch_peak_mib:.1f}MiB wall={time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
