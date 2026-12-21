"""§5.16R Hotdog GS trainer adapter.

Adapts experiments/head_train513.py to the original Hotdog recipe:
  diffuse-12-relativel1-hqq, load_mask=False, Hotdog initial voxel,
  2000 pretrain + 320 MI updates, fixed score515.schedule(seed) camera order,
  explicit shell-mask / keep-all GS light binding and sealed-view guard.

Modes:
  pretrain --seed S [--role fit|formal]     -> u0 checkpoint at step 1999
  arm --seed S --arm CAL|J|SU [--role ...]  -> paired arm from that seed's u0
                                               to step 2319 (320 MI updates)

Calibration object (role fit, arm CAL) uses A0 with DC/C4 and no direction;
formal J/SU arms use the frozen lights516.json (A0/HU + shared J.npz).
"""
from __future__ import annotations
import argparse, copy, hashlib, json, os, random, shutil, sys, time
from pathlib import Path

# Ensure the adapter package is importable when launched by absolute path.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import hotdog_common516r as HC  # noqa: E402
import hotdog_common516r as C  # noqa: E402


def make_config(mode, arm, seed, role, out_root, light_path=None, direction_path=None):
    import yaml
    import torch
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    # Resolve python-object YAML tags used by the historical project config.
    from nerfstudio.scripts import train as _train  # noqa: F401
    plan, ph = C.plan_and_sha()
    cfg_bytes = Path(plan["config"]).read_bytes()
    if hashlib.sha256(cfg_bytes).hexdigest() != C.read(HC.R / "plan516r.json")["config_sha256"]:
        raise RuntimeError("config sha mismatch")
    cfg = yaml.load(cfg_bytes.decode("utf-8-sig"), Loader=yaml.Loader)
    name = "u0" if mode == "pretrain" else arm
    cfg.experiment_name = name
    cfg.output_dir = Path(out_root)
    cfg.timestamp = "v1"
    cfg.vis = "none"
    cfg.data = None
    cfg.load_checkpoint = None
    cfg.load_config = None
    cfg.load_dir = None
    cfg.load_step = None
    cfg.override_start_step = None
    cfg.machine.seed = int(seed)
    cfg.machine.num_devices = 1
    cfg.machine.num_machines = 1
    cfg.machine.machine_rank = 0
    cfg.machine.device_type = "cuda"
    cfg.max_num_iterations = 2320
    cfg.save_only_latest_checkpoint = False
    cfg.steps_per_save = 200
    cfg.steps_per_eval_batch = 100000
    cfg.steps_per_eval_image = 100000
    cfg.steps_per_eval_all_images = 100000
    p = cfg.pipeline
    dm = p.datamanager
    dp = dm.dataparser
    dm.data = None
    dp.data = HC.DATA
    dp.data_sub = -1
    dp.eval_interval = 8
    dp.eval_mode = "fraction"
    dp.load_mask = False
    dp.mi_data = None
    dp.scene_scale = 0.3333
    dp.test_data = None
    dp.tone_mapping = False
    dp.train_split_fraction = 0.9
    dp.val_data = None
    dm.eval_num_images_to_sample_from = 0
    dm.eval_num_times_to_repeat_images = 0
    dm.train_num_images_to_sample_from = -1
    dm.train_num_times_to_repeat_images = -1
    dm.load_dir = None
    dm.load_step = None
    p.load_voxel_path = C.REPO / "scenes" / "init_voxels" / "hotdog-diffuse"
    p.load_mean_step = 2319
    p.takeover_step = 2000
    p.mi_opt_config_name = "diffuse-12-relativel1-hqq"
    p.override_trainer_config = True
    p.gs_env_checkpoint = None
    p.env_map_path = None
    p.emitter_xml_path = None
    p.no_update_nerf = False
    if mode == "arm":
        p.no_update_nerf = True
        p.gs_env_checkpoint = str(Path(light_path).resolve())
    return cfg


def load_logs(steps_path):
    rows = []
    with open(steps_path, encoding="utf8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pretrain", "arm"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--role", choices=["fit", "formal"], default="formal")
    ap.add_argument("--arm", choices=["CAL", "J", "SU"], default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--limit-updates", type=int, default=0)
    args = ap.parse_args()
    if args.mode == "arm" and args.arm is None:
        raise SystemExit("--arm required for arm mode")
    if args.mode == "pretrain" and args.arm is not None:
        raise SystemExit("arm must be omitted for pretrain")
    if args.role == "fit" and args.seed != 42:
        raise SystemExit("fit role is seed 42 only")
    if args.role == "formal" and args.seed not in C.SEEDS:
        raise SystemExit("formal seed must be 123/2027/3407")
    if args.role == "fit" and args.mode == "arm" and args.arm != "CAL":
        raise SystemExit("fit arm must be CAL")

    C.setup_runtime()
    import numpy as np
    import torch
    import drjit as dr
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from head_train513 import (capture_sidecar, restore_sidecar, PeakMeter,
                               peak_rss_mib, sha256_file, write_json_atomic)
    import hotdog_guard516r as HGuard
    SEALED_STEMS = set(HGuard.TEST)
    from score515 import schedule as schedule515, schedule_hash
    rv = __import__("revision516")
    plan, ph = C.plan_and_sha()

    if args.out_root:
        out_root = Path(args.out_root)
    elif args.role == "fit":
        out_root = C.CALIB_ROOT
    else:
        out_root = C.GS_ROOT / f"s{args.seed}"
    name = "u0" if args.mode == "pretrain" else args.arm
    tag = f"{'fit42' if args.role == 'fit' else 's%d' % args.seed}_{name}"
    logs_dir = HC.R / "logs" / tag
    logs_dir.mkdir(parents=True, exist_ok=True)

    # Resolve frozen light/direction for this run BEFORE building trainer.
    light_path = None; dir_path = None; expected_light_sha = None; expected_dir_key = None
    lights_doc = None
    if args.mode == "arm":
        if args.arm == "CAL":
            light_path = HC.LIGHT_DIR / "A0.pt"
            expected_light_sha = C.sha256_file(light_path)
        else:
            lights_doc = C.read(HC.LIGHT_DIR.parent / "lights516.json")
            if args.arm == "J":
                light_path = HC.LIGHT_DIR / "A0.pt"
                expected_light_sha = lights_doc["J"]
            else:
                light_path = HC.LIGHT_DIR / "HU.pt"
                expected_light_sha = lights_doc["SU"]
            dir_path = HC.LIGHT_DIR / "J.npz"
            expected_dir_key = lights_doc["direction"]
            if C.sha256_file(light_path) != expected_light_sha:
                raise RuntimeError("frozen light file hash mismatch")
            if C.sha256_file(dir_path) != lights_doc["direction_file_sha256"]:
                raise RuntimeError("frozen direction file hash mismatch")
        if C.sha256_file(light_path) != expected_light_sha:
            raise RuntimeError("light hash mismatch")

    cfg = make_config(args.mode, args.arm, args.seed, args.role, out_root,
                      light_path=light_path, direction_path=dir_path)
    run_dir = cfg.get_base_dir()
    ckpt_dir = cfg.get_checkpoint_dir()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_config()
    config_path = run_dir / "config.yml"
    config_sha = sha256_file(config_path)
    print(f"[{tag}] config {config_path} sha {config_sha[:16]} seed {args.seed}", flush=True)

    # ---- checkpoint source / isolated copy of this seed's u0 ----
    u0_ckpt_dir = out_root / "u0" / "sdf-nerfacto" / "v1" / "nerfstudio_models"
    load_dir = None; load_step = None
    if args.mode == "pretrain":
        if args.resume:
            ck = sorted(ckpt_dir.glob("step-*.ckpt"))
            if ck:
                latest = max(int(p.stem.split("-")[-1]) for p in ck)
                load_dir = ckpt_dir; load_step = latest
    else:
        if args.resume:
            ck = sorted(ckpt_dir.glob("step-*.ckpt"))
            if not ck:
                raise SystemExit("resume requested but no checkpoint")
            latest = max(int(p.stem.split("-")[-1]) for p in ck)
            load_dir = ckpt_dir; load_step = latest
        else:
            src_ck = u0_ckpt_dir / "step-000001999.ckpt"
            src_sc = u0_ckpt_dir / "sidecar-000001999.pt"
            if not src_ck.exists() or not src_sc.exists():
                raise SystemExit(f"missing seed u0 checkpoint/sidecar: {src_ck} {src_sc}")
            dst_ck = ckpt_dir / src_ck.name
            dst_sc = ckpt_dir / src_sc.name
            if not dst_ck.exists():
                shutil.copy2(src_ck, dst_ck)
            if not dst_sc.exists():
                shutil.copy2(src_sc, dst_sc)
            if sha256_file(dst_ck) != sha256_file(src_ck) or sha256_file(dst_sc) != sha256_file(src_sc):
                raise SystemExit("u0 copy checksum mismatch")
            load_dir = ckpt_dir; load_step = 1999
    cfg.load_dir = Path(load_dir) if load_dir is not None else None
    cfg.load_step = load_step

    # ---- deterministic setup ----
    HGuard.install("train")
    random.seed(cfg.machine.seed)
    np.random.seed(cfg.machine.seed)
    torch.manual_seed(cfg.machine.seed)
    t_proc0 = time.time()
    peak = PeakMeter(); peak.start()
    trainer = cfg.setup(local_rank=0, world_size=1)
    trainer.setup()
    loaded_step = int(trainer._start_step) - 1
    if load_step is not None and loaded_step != int(load_step):
        raise RuntimeError(("loaded step mismatch", loaded_step, load_step))
    if args.mode == "arm":
        if loaded_step != 1999:
            raise RuntimeError(("arm must start at 1999", loaded_step))
    # restore sidecar after trainer/optimizer load
    sc_payload = None
    if load_dir is not None:
        sc_path = Path(load_dir) / f"sidecar-{loaded_step:09d}.pt"
        if not sc_path.exists():
            raise RuntimeError(f"missing sidecar {sc_path}")
        sc_payload = restore_sidecar(trainer, sc_path)
        sc_info = {"path": str(sc_path), "sha256": sha256_file(sc_path),
                   "bytes": sc_path.stat().st_size,
                   "opt_state_keys": sorted(sc_payload["opt_state"].keys()),
                   "opt_lr": sc_payload.get("opt_lr"),
                   "opt_t": {str(k): int(v) for k, v in sc_payload.get("opt_t", {}).items()}}
    else:
        sc_info = None

    # ---- verify train/eval split and caches ----
    dm = trainer.pipeline.datamanager
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    stems = [f[:-4] for f in files]
    if len(stems) != 180 or sorted(stems) != C.TRAIN:
        raise RuntimeError(("train split mismatch", len(stems)))
    if any(s in SEALED_STEMS for s in stems):
        raise RuntimeError("sealed frame in training split")
    eval_files = [os.path.basename(str(x)) for x in dm.eval_dataset._dataparser_outputs.image_filenames]
    eval_stems = [f[:-4] for f in eval_files]
    if len(eval_stems) != 20 or set(eval_stems) != set(C.TEST):
        raise RuntimeError(("eval split mismatch", eval_stems))
    evl = getattr(dm, "eval_image_dataloader", None)
    if evl is not None:
        if (bool(getattr(evl, "cache_all_images", False))
                or int(getattr(evl, "num_images_to_sample_from", -1)) != 0
                or getattr(evl, "cached_collated_batch", None) is not None):
            raise RuntimeError("sealed-view guard failed: eval CacheDataloader cached data")
    if int(getattr(trainer.pipeline.opt_config, "batch_size", 0)) != 6:
        raise RuntimeError(("unexpected opt batch_size", getattr(trainer.pipeline.opt_config, "batch_size", None)))

    # ---- install/verify frozen light & direction before any GS query ----
    qc = None; light_witness = None
    if args.mode == "arm":
        from gs_env import fast_query as fq
        if "GS_ENV_CHECKPOINT" in os.environ:
            raise RuntimeError("GS_ENV_CHECKPOINT must be unset")
        if Path(str(trainer.pipeline.config.gs_env_checkpoint)).resolve() != Path(light_path).resolve():
            raise RuntimeError(("pipeline gs_env_checkpoint mismatch", trainer.pipeline.config.gs_env_checkpoint, str(light_path)))
        geom_t, geom_meta = C.load_geometry_meta()
        qc, light_witness = C.install_gs_binding(
            trainer.pipeline, light_path,
            direction_path=(dir_path if args.arm in ("J", "SU") else None),
            expected_light_sha=expected_light_sha,
            expected_dir_key=(expected_dir_key if args.arm in ("J", "SU") else None),
            geom_t=geom_t, strict=True)
        if args.arm in ("J", "SU"):
            if qc._dir is None or qc.dir_key != expected_dir_key:
                raise RuntimeError("direction table not active")
        else:
            if qc._dir is not None:
                raise RuntimeError("CAL must use fixed DC")
        write_json_atomic(light_witness, logs_dir / f"train_{name}_light_witness.json")
    else:
        if getattr(trainer.pipeline.config, "gs_env_checkpoint", None) is not None:
            raise RuntimeError("pretrain must not attach a GS light")
        light_witness = {"host": "pretrain", "light": None, "direction": None}

    # ---- starting object / voxel / config witness ----
    opt = trainer.pipeline.opt
    opt_keys = sorted(list(opt.keys()))
    start_params = {}
    for k in opt_keys:
        if k.endswith(".data") and any(w in k for w in ("sdf", "reflectance", "diffuse")):
            a = np.array(opt[k])
            start_params[k] = {"shape": list(a.shape), "dtype": str(a.dtype),
                               "sha256": hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest(),
                               "mean": float(np.mean(a)), "min": float(np.min(a)),
                               "max": float(np.max(a))}
    if not any("sdf" in k.lower() for k in start_params):
        raise RuntimeError(("SDF data not in optimizer at start", opt_keys))
    voxel_path = C.REPO / "scenes" / "init_voxels" / "hotdog-diffuse" / "sdf-data-.vol"
    sched = schedule515(args.seed)
    start_rec = {
        "tag": tag, "name": name, "mode": args.mode, "arm": args.arm,
        "role": args.role, "seed": int(args.seed),
        "utc": C.now_utc(), "loaded_step": loaded_step,
        "config_path": str(config_path), "config_sha256": config_sha,
        "original_config_sha256": plan["config_sha256"],
        "voxel_file": str(voxel_path), "voxel_sha256": sha256_file(voxel_path),
        "params_sha256_start": start_params,
        "u0_source_checkpoint": str(u0_ckpt_dir / "step-000001999.ckpt") if args.mode == "arm" else None,
        "u0_source_checkpoint_sha256": (sha256_file(ckpt_dir / "step-000001999.ckpt")
                                        if args.mode == "arm" else None),
        "sidecar_restored": sc_info,
        "light_witness": light_witness,
        "lr": {k: float(v) for k, v in dict(opt.lr).items()},
        "t": {str(k): int(v) for k, v in dict(getattr(opt, "t", {})).items()},
        "mi_step_1999": int(trainer.pipeline.mi_step(1999)),
        "train_files": files, "eval_files": eval_files,
        "sealed_stems_count": len(SEALED_STEMS),
        "schedule_sha256_expected": schedule_hash(args.seed),
        "schedule_first": sched[0], "schedule_last": sched[-1],
        "opt_keys": opt_keys,
        "initial_voxel_loaded_in_optimizer": bool(
            any("sdf" in k.lower() for k in start_params)),
    }
    write_json_atomic(start_rec, logs_dir / f"train_{name}_start.json")

    # ---- schedule / training hooks ----
    sched_state = {"slot": 0, "meta": [], "step": 0}
    orig_next = dm.next_train_mitsuba

    def next_train_mitsuba(step, pose_optimizer=None):
        slot = int(sched_state["slot"])
        if slot >= 6:
            raise RuntimeError("more than 6 train_mitsuba calls in one step")
        if step < 2000 or step > 2319:
            raise RuntimeError(("scheduled MI call outside 2000..2319", step))
        idx = int(sched[step - 2000][slot])
        sched_state["slot"] = slot + 1
        batch = dm.cached_train[idx]
        sensor = dm.mi_train_sensor_generator(idx)
        try:
            film_sz = [int(x) for x in sensor.film().size()]
        except Exception:
            film_sz = None
        try:
            seed_before = int(np.array(trainer.pipeline.seed))
        except Exception:
            seed_before = None
        p4 = int(trainer.pipeline.mi_config.primal_spp_mult)
        ib = int(batch.get("image_idx", idx)) if isinstance(batch, dict) else idx
        sched_state["meta"].append({
            "slot": slot, "image_idx": idx, "batch_image_idx": ib,
            "file": files[idx], "stem": stems[idx],
            "sensor_film_size": film_sz,
            "pipeline_seed_before": seed_before,
            "render_seed_base": None if seed_before is None else seed_before + idx * p4,
            "primal_spp_mult": p4,
            "spp": int(trainer.pipeline.mi_config.spp * p4),
            "spp_per_batch": int(trainer.pipeline.mi_config.spp),
        })
        return orig_next(step, pose_optimizer) if False else (sensor, batch)

    dm.next_train_mitsuba = next_train_mitsuba

    # counters for GS/direction
    try:
        from emitters import gs_env_op as gsop_mod
    except Exception:
        gsop_mod = None

    def snap_gs_state():
        out = {}
        if gsop_mod is not None:
            out["dir_stats"] = dict(gsop_mod.GS_DIR_STATS)
            out["gs_shell_stats"] = dict(gsop_mod._GSHELL_STATS)
        try:
            gs = trainer.pipeline.sdf_scene.environment().gs_env
            if gs is not None:
                se = getattr(gs, "_shell_cuda", None)
                if se is not None:
                    out["shell"] = {
                        "n_calls": int(se.n_calls), "n_fallback_calls": int(se.n_fallback_calls),
                        "fallback_rays": int(se.fallback_rays),
                        "dir_calls": int(se.dir_calls),
                        "dir_forward_rays": int(se.dir_forward_rays),
                        "dir_fallback_rays": int(se.dir_fallback_rays),
                        "dir_backward_calls": int(se.dir_backward_calls),
                        "dir_backward_rays": int(se.dir_backward_rays),
                        "dir_bwd_grad_abs": float(getattr(se, "dir_bwd_grad_abs", 0.0)),
                        "dir_bwd_grad_sq": float(getattr(se, "dir_bwd_grad_sq", 0.0)),
                        "dir_bwd_grad_n": int(getattr(se, "dir_bwd_grad_n", 0)),
                        "dir_backend": getattr(se, "direction_vjp_backend", "torch"),
                        "has_dir": se._dir is not None, "dir_key": se.dir_key,
                        "n_shell": int(se.n_s), "near_min": int(se.near_min),
                    }
        except Exception as exc:
            out["snap_error"] = repr(exc)[:200]
        return out

    saved_steps = set()
    step_times = {}
    t_pretrain_start = time.time()
    t_arm_start = {"value": None}

    class StopTrain(Exception):
        pass

    orig_save = trainer.save_checkpoint

    def save_wrapper(step):
        step = int(step)
        if args.mode == "pretrain":
            if step != 1999 or step in saved_steps:
                return
            orig_save(step); saved_steps.add(step)
            sc = capture_sidecar(trainer, step, ckpt_dir / f"sidecar-{step:09d}.pt",
                                 extra={"phase": "pretrain_u0", "seed": args.seed, "role": args.role})
            ck = ckpt_dir / f"step-{step:09d}.ckpt"
            rec = {
                "tag": tag, "step": step, "checkpoint": str(ck),
                "checkpoint_sha256": sha256_file(ck), "checkpoint_bytes": ck.stat().st_size,
                "sidecar": sc, "config_path": str(config_path),
                "config_sha256": sha256_file(config_path),
                "pretrain_wall_s": time.time() - t_pretrain_start,
                "gpu_peak_mib": int(peak.peak), "host_peak_rss_mib": peak_rss_mib(),
                "light_witness": light_witness, "seed": args.seed, "role": args.role,
                "utc": C.now_utc(),
            }
            write_json_atomic(rec, logs_dir / "u0_witness.json")
            write_json_atomic(rec, HC.R / "logs" / f"u0_witness_{tag}.json")
            print(f"[{tag}] saved u0 step {step} sha {rec['checkpoint_sha256'][:12]} "
                  f"wall {rec['pretrain_wall_s']:.1f}s", flush=True)
            raise StopTrain("pretrain_done")
        if step < 2000:
            return
        u = step - 1999
        if args.limit_updates:
            if u != int(args.limit_updates):
                return
        elif step != 2319:
            return
        if step in saved_steps:
            return
        orig_save(step); saved_steps.add(step)
        sc = capture_sidecar(trainer, step, ckpt_dir / f"sidecar-{step:09d}.pt",
                             extra={"phase": "arm_end", "arm": args.arm, "seed": args.seed, "u": u})
        ck = ckpt_dir / f"step-{step:09d}.ckpt"
        sc_path = Path(sc["path"])
        rec = {
            "tag": tag, "step": step, "u": u, "mi_step": step - 2000,
            "checkpoint": str(ck), "checkpoint_sha256": sha256_file(ck),
            "checkpoint_bytes": ck.stat().st_size,
            "sidecar": sc["path"], "sidecar_sha256": sha256_file(sc_path),
            "sidecar_bytes": sc["bytes"],
            "arm": args.arm, "seed": args.seed, "role": args.role,
            "config_path": str(config_path), "config_sha256": sha256_file(config_path),
            "wall_since_arm_start_s": time.time() - t_arm_start["value"] if t_arm_start["value"] else None,
            "gpu_peak_mib": int(peak.peak), "host_peak_rss_mib": peak_rss_mib(),
            "utc": C.now_utc(),
        }
        ck_json = logs_dir / "checkpoints.json"
        existing = {}
        if ck_json.exists():
            try:
                existing = C.read(ck_json)
            except Exception:
                existing = {}
        existing[str(step)] = rec
        write_json_atomic(existing, ck_json)
        print(f"[{tag}] saved step {step} u={u} sha {rec['checkpoint_sha256'][:12]}", flush=True)
        if args.limit_updates and u >= args.limit_updates:
            raise StopTrain(f"limit_updates_{args.limit_updates}")

    trainer.save_checkpoint = save_wrapper

    def rng_digest():
        h = hashlib.sha256()
        try:
            h.update(np.ascontiguousarray(torch.get_rng_state().numpy()).tobytes())
        except Exception:
            pass
        try:
            for st in torch.cuda.get_rng_state_all():
                h.update(np.ascontiguousarray(st.cpu().numpy()).tobytes())
        except Exception:
            pass
        try:
            h.update(repr(random.getstate()).encode())
            ns = np.random.get_state()
            h.update(np.ascontiguousarray(ns[1]).tobytes()); h.update(str(ns[2:]).encode())
        except Exception:
            pass
        return h.hexdigest()

    progress_path = logs_dir / "progress.json"
    stepjsonl = logs_dir / "steps.jsonl"

    def write_progress(extra):
        rec = {"tag": tag, "name": name, "mode": args.mode, "arm": args.arm,
               "seed": args.seed, "updated_utc": C.now_utc(),
               "elapsed_s": time.time() - t_proc0, "loaded_step": loaded_step,
               "saved_steps": sorted(saved_steps), "gpu_peak_mib": int(peak.peak),
               "host_peak_rss_mib": peak_rss_mib(), "run_dir": str(run_dir),
               "checkpoint_dir": str(ckpt_dir), "config_path": str(config_path),
               "light_witness": light_witness, **extra}
        write_json_atomic(rec, progress_path)

    orig_ti = trainer.train_iteration

    def ti_wrapper(step):
        sched_state["slot"] = 0; sched_state["meta"] = []; sched_state["step"] = int(step)
        t0 = time.time()
        pre = snap_gs_state()
        rng_before = rng_digest()
        lr_before = {}
        try:
            lr_before = {k: float(v) for k, v in dict(trainer.pipeline.opt.lr).items()}
        except Exception:
            pass
        if args.mode == "arm" and step >= 2000:
            if step == 2000:
                t_arm_start["value"] = t0
        res = orig_ti(step)
        dt = time.time() - t0
        post = snap_gs_state()
        lr_after = {}
        try:
            lr_after = {k: float(v) for k, v in dict(trainer.pipeline.opt.lr).items()}
        except Exception:
            pass
        meta = list(sched_state["meta"])
        rec = {"step": int(step), "u": (int(step) - 1999) if step >= 2000 else None,
               "wall_s": dt, "images": meta, "lr_before": lr_before,
               "lr_after": lr_after, "rng_sha_before": rng_before,
               "rng_sha_after": rng_digest(),
               "gs_dir_stats": post.get("dir_stats"),
               "gs_shell": post.get("shell"),
               "gs_diff": {
                   "dir_backward_calls": int(post.get("shell", {}).get("dir_backward_calls", 0)) - int(pre.get("shell", {}).get("dir_backward_calls", 0)),
                   "dir_backward_rays": int(post.get("shell", {}).get("dir_backward_rays", 0)) - int(pre.get("shell", {}).get("dir_backward_rays", 0)),
                   "dir_forward_rays": int(post.get("shell", {}).get("dir_forward_rays", 0)) - int(pre.get("shell", {}).get("dir_forward_rays", 0)),
                   "fallback_rays": int(post.get("shell", {}).get("fallback_rays", 0)) - int(pre.get("shell", {}).get("fallback_rays", 0)),
               },
               "gpu_peak_mib": int(peak.peak)}
        step_times[step] = dt
        with open(stepjsonl, "a", encoding="utf8") as fh:
            fh.write(json.dumps(C.jsonify(rec), ensure_ascii=False) + "\n")
        if args.mode == "arm":
            u = step - 1999
            if u % 20 == 0 or (args.limit_updates and u >= args.limit_updates):
                write_progress({"last_step": int(step), "mi_step": int(step) - 2000,
                                "u": int(u), "last_step_wall_s": dt,
                                "mean_step_wall_s": float(np.mean([step_times[k] for k in step_times if k >= 2000])),
                                "phase": "mi"})
                print(f"[{tag}] progress step={step} u={u} wall={dt:.2f}s "
                      f"total={(time.time()-t_proc0)/60:.1f}m peak={int(peak.peak)}MiB", flush=True)
        else:
            if step % 20 == 0:
                write_progress({"last_step": int(step), "phase": "pretrain",
                                "last_step_wall_s": dt,
                                "mean_step_wall_s": float(np.mean([step_times[k] for k in step_times if k < 2000]))})
                if step % 100 == 0 or step == 0:
                    print(f"[{tag}] pretrain step={step} wall={dt:.2f}s total={(time.time()-t_proc0)/60:.1f}m "
                          f"peak={int(peak.peak)}MiB", flush=True)
        return res

    trainer.train_iteration = ti_wrapper
    extras = set()
    if args.mode == "pretrain":
        extras = {1999}
    else:
        extras = {2319}
        if args.limit_updates:
            extras.add(1999 + int(args.limit_updates))
    os.environ["EXTRA_SAVE_STEPS"] = ",".join(str(x) for x in sorted(extras))

    exit_code = 0; stop_reason = None
    try:
        trainer.train(); stop_reason = "completed"
    except StopTrain as exc:
        stop_reason = str(exc)
    except BaseException as exc:
        exit_code = 2; stop_reason = f"ERROR {type(exc).__name__}: {exc}"
        import traceback; traceback.print_exc()
    finally:
        peak.stop()
        try:
            write_progress({"last_step": max(step_times) if step_times else None,
                            "phase": args.mode, "stop_reason": stop_reason})
        except Exception:
            pass

    # ---- verify recorded camera schedule for MI range ----
    rows = []
    if stepjsonl.exists():
        rows = load_logs(stepjsonl)
    mi_rows = [r for r in rows if 2000 <= int(r["step"]) <= 2319]
    expected_u = list(range(0, 321 if args.mode == "arm" else 0))
    actual_steps = [int(r["step"]) for r in mi_rows]
    actual_seq = [[int(x["image_idx"]) for x in r["images"]] for r in mi_rows]
    if args.mode == "arm":
        exp_steps = list(range(2000, 2320))
        exp_seq = [list(map(int, row)) for row in sched]
        ok = (actual_steps == exp_steps and actual_seq == exp_seq and
              all(len(r["images"]) == 6 for r in mi_rows))
        sched_rec = {
            "tag": tag, "seed": args.seed, "arm": args.arm,
            "expected_schedule_sha256": schedule_hash(args.seed),
            "actual_schedule_sha256": hashlib.sha256(json.dumps(actual_seq, separators=(",", ":")).encode()).hexdigest(),
            "actual_steps_ok": actual_steps == exp_steps,
            "actual_sequence_ok": actual_seq == exp_seq,
            "n_mi_updates": len(mi_rows), "ok": bool(ok),
            "first_step": actual_steps[0] if actual_steps else None,
            "last_step": actual_steps[-1] if actual_steps else None,
            "utc": C.now_utc(),
        }
        write_json_atomic(sched_rec, logs_dir / "schedule_check.json")
        if not ok and exit_code == 0:
            exit_code = 3; stop_reason = "schedule_check_failed"
    print(f"[{tag}] exit={exit_code} stop={stop_reason} elapsed={(time.time()-t_proc0)/60:.2f}m peak={peak.peak}MiB", flush=True)
    if exit_code != 0:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
