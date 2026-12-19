"""§5.13 native reload evaluation and clean timing for five new arms + Nold.

Each invocation is one independent process for one arm. It loads only its own
u320 checkpoint/config (or the historical v3 Nold checkpoint/config), binds its
own light/direction without cross-host substitution, asserts provenance, and
renders the locked 16 internal views with two seeds at 256 spp using the
official render_aggregate + native get_image_metrics_and_images protocol.
Sealed frames are never touched. Timing mode is a separate clean process with
one warmup and uncaptured 16-frame seed1 hot timing.
"""
from __future__ import annotations
import argparse, ctypes, gc, json, os, subprocess, sys, threading, time, hashlib
from pathlib import Path

ROOT = Path("D:/projPaperNew")
REPO = ROOT / "third_party/nerf-emitter-main"
RESULTS = ROOT / "results" / "head_paired_513"
EVAL = RESULTS / "eval"
LOGS = RESULTS / "logs"
TIMING = RESULTS / "timing"
ARTIFACTS = REPO / "outputs" / "synthetic" / "head_paired_513_eval_artifacts"
OUT_ROOT = REPO / "outputs" / "synthetic" / "head_paired_513"
FRAMES = "0004 0016 0028 0041 0054 0066 0078 0091 0104 0116 0128 0141 0154 0166 0178 0191".split()
SEEDS = [1, 1001]
SPP = 256
SPP_BATCH = 64
J_EXPECTED_KEY = "6b498afb5eaae0c8411f0a3b12bc5bad2449e9863ea86480a16dc44b82bc7887"
SEALED_STEMS = frozenset(["0009", "0019", "0029", "0039", "0049", "0059", "0069",
                          "0079", "0089", "0099", "0109", "0119", "0129", "0139",
                          "0149", "0159", "0169", "0179", "0189", "0198"])
NERF = {"calls": 0, "rays": 0}
T_MODULE = time.time()


def _setup_paths_env():
    os.chdir(str(REPO))
    # Drop the unrelated Python-3.10 Mitsuba3 entry inherited from the shell
    # PYTHONPATH; it shadows the env's own CUDA-capable mitsuba/drjit build.
    sys.path[:] = [q for q in sys.path
                   if "Mitsuba3" not in q and not q.lower().startswith("f:\\mitsuba")
                   and "Falcor" not in q]
    for p in [str(ROOT), str(REPO), str(REPO / "differentiable-sdf-rendering/python"),
              str(ROOT / "tools"), str(ROOT / "experiments"),
              str(ROOT / "Head_5_9/Head_5_9"), str(ROOT / "Head_5_10"),
              str(ROOT / "Head_5_11"), str(ROOT / "Head_5_12"),
              str(ROOT / "Head_5_13")]:
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        import head_train513 as HT
        HT.scrub_env()
    except Exception:
        pass


_setup_paths_env()
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
os.environ["PYTHONUTF8"] = "1"
os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
for _k, _v in {
    "GS_FAST_QUERY": "1", "GS_FAST_MODE": "cuda_shell",
    "GS_FAST_BACKWARD": "cuda", "GS_MAX_DEPTH": "2",
    "GS_CANDIDATE_K": "64", "GS_QUERY_CHUNK": "8192",
    "GS_OP_FORWARD_CHUNK": "65536", "GS_OP_BACKWARD_CHUNK": "32768",
    "GS_DIR_VJP_CHUNK": "65536",
}.items():
    os.environ[_k] = _v
os.environ.pop("GS_ENV_CHECKPOINT", None)

import numpy as np
import torch
import mitsuba as mi
mi.set_variant("cuda_ad_rgb")
import drjit as dr
import head_train513 as HT

ROT_GROUPS = [0.0, 90.0, 180.0, 270.0]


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


def sha256_file(p):
    return HT.sha256_file(p)


def atomic_json(obj, path):
    HT.write_json_atomic(obj, path)


def jsonify(o):
    if isinstance(o, dict):
        return {str(k): jsonify(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonify(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return jsonify(o.tolist())
    return o


def install_nerf_counter():
    from emitters.nerf import NeRFEmitter
    if getattr(NeRFEmitter.eval, "_head513_counted", False):
        return
    orig = NeRFEmitter.eval

    def counted(self, si, active=True):
        NERF["calls"] += 1
        try:
            NERF["rays"] += int(dr.width(si.p))
        except Exception:
            pass
        return orig(self, si, active)

    counted._head513_counted = True
    NeRFEmitter.eval = counted


def load_nold_cfg():
    import yaml
    import head_light59 as HL
    p = Path(HL.CFG["nerf"])
    cfg = yaml.load(p.read_text(encoding="utf8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(HL.CFG["nerf"]).parent / "nerfstudio_models"
    cfg.load_step = 2319
    cfg.pipeline.model.eval_use_mask = True
    cfg.pipeline.datamanager.dataparser.load_mask = True
    cfg.pipeline.datamanager.eval_num_images_to_sample_from = 0
    cfg.pipeline.datamanager.eval_num_times_to_repeat_images = 0
    return cfg, p, cfg.load_dir / "step-000002319.ckpt"


def load_new_cfg(arm, out_root):
    import yaml
    run_dir = Path(out_root) / arm / "sdf-nerfacto" / "v1"
    cfg_path = run_dir / "config.yml"
    if not cfg_path.exists():
        raise RuntimeError(f"missing arm config {cfg_path}")
    cfg = yaml.load(cfg_path.read_text(encoding="utf8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = run_dir / "nerfstudio_models"
    cfg.load_step = 2319
    cfg.pipeline.model.eval_use_mask = True
    cfg.pipeline.datamanager.dataparser.load_mask = True
    cfg.pipeline.datamanager.eval_num_images_to_sample_from = 0
    cfg.pipeline.datamanager.eval_num_times_to_repeat_images = 0
    return cfg, cfg_path, cfg.load_dir / "step-000002319.ckpt"


def load_logs(arm):
    start = json.loads((LOGS / f"train_{arm}_start.json").read_text(encoding="utf8"))
    ckpts = json.loads((LOGS / f"train_{arm}_checkpoints.json").read_text(encoding="utf8"))
    steps_path = LOGS / f"train_{arm}_steps.jsonl"
    rows = []
    with open(steps_path, encoding="utf8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    mi_rows = [r for r in rows if 2000 <= int(r["step"]) <= 2319]
    step_set = [int(r["step"]) for r in mi_rows]
    if sorted(step_set) != list(range(2000, 2320)):
        raise RuntimeError(f"step log does not contain 320 MI updates: {len(step_set)}")
    return start, ckpts, mi_rows


def resolve_path(p):
    p = Path(p)
    if not p.is_absolute():
        p = (Path.cwd() / p).resolve()
    return p


def setup_arm(arm, out_root=OUT_ROOT):
    """Fresh process setup + loader/provenance assertions for one system."""
    t0 = time.time()
    HT.register_boundary()
    HT.install_sealed_guard()
    install_nerf_counter()
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator

    cred = {"arm": arm, "process_pid": os.getpid(), "cwd": os.getcwd(),
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "import_plus_env_s": float(time.time() - T_MODULE)}
    if arm == "Nold":
        cfg, cfg_path, exp_ckpt = load_nold_cfg()
        host = "nerf"
        mix = "full"
        light_label = "N256"
    else:
        if arm not in ("N", "A", "J", "SF", "SU"):
            raise ValueError(arm)
        cfg, cfg_path, exp_ckpt = load_new_cfg(arm, out_root)
        host = "nerf" if arm == "N" else "gs"
        mix = arm
        light_label = arm + "256"
    exp_ckpt = exp_ckpt.resolve()
    cred["host"] = host
    cred["config_path"] = str(cfg_path)
    cred["config_sha256"] = sha256_file(cfg_path)
    cred["expected_checkpoint"] = str(exp_ckpt)
    cred["eval_overrides"] = {
        "vis": "none", "load_step": 2319,
        "load_mi_var": bool(getattr(cfg, "load_mi_var", True)),
        "pipeline.model.eval_use_mask": True,
        "pipeline.datamanager.dataparser.load_mask": True,
        "eval_num_images_to_sample_from": 0,
        "eval_num_times_to_repeat_images": 0,
        "output_dir": str(cfg.output_dir),
    }
    cred["method_name"] = cfg.method_name
    cred["machine_seed"] = int(cfg.machine.seed)
    cred["dataparser_data"] = str(cfg.pipeline.datamanager.dataparser.data)
    cred["gs_env_checkpoint_cfg"] = (None if cfg.pipeline.gs_env_checkpoint is None
                                      else str(cfg.pipeline.gs_env_checkpoint))
    cred["takeover_step"] = int(cfg.pipeline.takeover_step)
    cred["load_mean_step"] = int(cfg.pipeline.load_mean_step)

    t_load = time.time()
    config, pipeline, ckpt_path, step = eval_setup(None, _config=cfg, test_mode="test")
    load_s = time.time() - t_load
    ckpt_resolved = resolve_path(ckpt_path)
    if int(step) != 2319:
        raise RuntimeError(f"loaded step {step} != 2319")
    if ckpt_resolved != exp_ckpt:
        raise RuntimeError(f"loaded checkpoint {ckpt_resolved} != expected {exp_ckpt}")
    ckpt_sha = sha256_file(ckpt_resolved)
    cred["checkpoint_loaded"] = str(ckpt_resolved)
    cred["checkpoint_step"] = int(step)
    cred["checkpoint_sha256"] = ckpt_sha
    cred["load_s"] = float(load_s)
    cred["config_after_load_load_dir"] = str(Path(config.load_dir).resolve())
    if Path(config.load_dir).resolve() != exp_ckpt.parent:
        raise RuntimeError(("config.load_dir mismatch", config.load_dir, exp_ckpt.parent))

    import emitters.gs_env_op as gsop_mod
    cred["gs_dir_stats_start"] = dict(gsop_mod.GS_DIR_STATS)

    env = pipeline.sdf_scene.environment()
    cred["env_class"] = type(env).__name__
    cred["query_path"] = {}
    qc = None
    witness_path = EVAL / f"credentials_{arm}_light_witness.json"

    if arm == "Nold":
        if getattr(env, "gs_env", None) is not None:
            raise RuntimeError("Nold unexpectedly has gs_env")
        op = getattr(env, "nerf_emitter_op", None)
        if op is None or getattr(op, "keywords", {}).get("pipeline") is not pipeline:
            raise RuntimeError("Nold native emitter op is not bound to loaded v3 pipeline")
        cred["query_path"] = {
            "kind": "native_nerf_emitter_old_v3", "ns_env_gs_env": None,
            "emitter_op_bound_to_loaded_pipeline": True,
            "light_source": "historical v3 checkpoint neural emitter weights",
        }
        cred["light_sha256"] = None
        cred["direction_model"] = None
        cred["run513"] = {
            "arm": "Nold", "step": 2319, "reloaded": True,
            "checkpoint_sha256": ckpt_sha,
        }
        cred["old_eval_config_note"] = (
            "historical v3 eval_config.yml reconstructed from source; original "
            "training config/loss is not asserted")
    elif arm == "N":
        light_rec, qc0 = HT.install_and_check_light(pipeline, "N", witness_path)
        op = getattr(env, "nerf_emitter_op", None)
        if op is None or getattr(op, "keywords", {}).get("pipeline") is not pipeline:
            raise RuntimeError("N native emitter op is not bound to new N pipeline")
        if getattr(env, "gs_env", None) is not None:
            raise RuntimeError("N must not attach a GS environment")
        cred["light_witness"] = light_rec
        cred["light_sha256"] = None
        cred["query_path"] = {
            "kind": "native_nerf_emitter_new_N", "env_class": type(env).__name__,
            "gs_env": None, "emitter_op_bound_to_loaded_pipeline": True,
        }
        cred["direction_model"] = None
    else:
        light_rec, qc = HT.install_and_check_light(pipeline, arm, witness_path)
        if getattr(env, "gs_env", None) is None:
            raise RuntimeError(f"{arm} GS environment not loaded")
        cred["light_witness"] = light_rec
        cred["light_sha256"] = light_rec["light_sha256"]
        cred["query_path"] = {
            "kind": "gs_env_cuda_shell" if arm == "A" else "gs_env_cuda_shell_direction",
            "env_class": type(env).__name__,
            "gs_env_present": True,
            "has_dir": bool(qc is not None and qc._dir is not None),
            "dir_key": (qc.dir_key if qc is not None else None),
            "dir_backend": getattr(qc, "direction_vjp_backend", "torch") if qc else None,
            "shell_cuda": getattr(getattr(env, "gs_env", None), "_shell_cuda", None) is not None,
        }
        if arm in ("J", "SF", "SU"):
            if qc is None or qc._dir is None or qc.dir_key != J_EXPECTED_KEY:
                raise RuntimeError(f"{arm} direction model not installed")
            cred["direction_model"] = light_rec["direction"]
        elif arm == "A":
            if qc is not None and qc._dir is not None:
                raise RuntimeError("A must remain DC with no direction table")
            cred["direction_model"] = None
    if arm != "Nold":
        start, ckpts, mi_rows = load_logs(arm)
        if start.get("config_sha256") != cred["config_sha256"]:
            raise RuntimeError("saved config hash != training start witness")
        ep_rec = ckpts.get("2319")
        if ep_rec is None:
            raise RuntimeError("training checkpoint log missing u320 endpoint")
        if ep_rec.get("checkpoint_sha256") != ckpt_sha:
            raise RuntimeError("loaded checkpoint hash != training endpoint log")
        u0_recorded = start.get("u0_checkpoint_sha256")
        u0_copy = exp_ckpt.parent / "step-000001999.ckpt"
        if not u0_copy.exists():
            raise RuntimeError("arm isolated u0 copy missing")
        u0_sha = sha256_file(u0_copy)
        if u0_sha != u0_recorded:
            raise RuntimeError("u0 copy hash != training start witness")
        n_mi = len(mi_rows)
        if n_mi != 320:
            raise RuntimeError(f"n_mi_updates {n_mi} != 320")
        cred["u0_sha256"] = u0_sha
        cred["n_mi_updates"] = n_mi
        cred["train_seed"] = cred["machine_seed"]
        cred["run513"] = {
            "arm": arm, "step": 2319, "reloaded": True,
            "checkpoint_sha256": ckpt_sha,
            "u0_sha256": u0_sha, "train_seed": int(cfg.machine.seed),
            "n_mi_updates": int(n_mi),
        }
        cred["training_log_sha256"] = {
            "start": sha256_file(LOGS / f"train_{arm}_start.json"),
            "checkpoints": sha256_file(LOGS / f"train_{arm}_checkpoints.json"),
            "steps": sha256_file(LOGS / f"train_{arm}_steps.jsonl"),
        }

    st = torch.load(ckpt_resolved, map_location="cpu")
    sp = st["pipeline"]
    obj_summary = {}
    for k in ("SamplingIntegrator.sdf.data",
              "diffuse-bsdf.reflectance.volume.data"):
        if k in sp:
            cp_arr = sp[k].detach().cpu().numpy()
            try:
                loaded_arr = np.array(pipeline.opt[k])
            except Exception:
                loaded_arr = None
            rec = {"checkpoint_shape": list(cp_arr.shape),
                   "checkpoint_sha256": hashlib.sha256(
                       np.ascontiguousarray(cp_arr).tobytes()).hexdigest()}
            if loaded_arr is not None:
                rec["loaded_shape"] = list(loaded_arr.shape)
                rec["loaded_sha256"] = hashlib.sha256(
                    np.ascontiguousarray(loaded_arr).tobytes()).hexdigest()
                rec["max_abs_diff"] = float(np.max(
                    np.abs(loaded_arr.astype(np.float64) - cp_arr.astype(np.float64))))
                if not np.allclose(loaded_arr, cp_arr, atol=1e-6, rtol=1e-5):
                    raise RuntimeError(f"loaded object {k} differs from checkpoint")
            obj_summary[k] = rec
    cred["object_summary"] = obj_summary
    try:
        pipeline.params.update()
    except Exception:
        pass
    del st

    dm = pipeline.datamanager
    _edl = getattr(dm, "eval_image_dataloader", None)
    if _edl is not None:
        if (bool(getattr(_edl, "cache_all_images", False))
                or int(getattr(_edl, "num_images_to_sample_from", -1)) != 0
                or getattr(_edl, "cached_collated_batch", None) is not None):
            raise RuntimeError("sealed-view guard failed: eval CacheDataloader cached data")
    scene = pipeline.sdf_scene
    rot = pipeline.rotater
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    stem2j = {f[:-4]: j for j, f in enumerate(files)}
    missing = [f for f in FRAMES if f not in stem2j]
    if missing:
        raise RuntimeError(f"internal frames missing from training set: {missing}")
    sealed = {"0009", "0019", "0029", "0039", "0049", "0059", "0069", "0079", "0089",
              "0099", "0109", "0119", "0129", "0139", "0149", "0159", "0169", "0179",
              "0189", "0198"}
    if any(s in stem2j for s in sealed):
        raise RuntimeError("sealed view present in dataset list")
    rots = []
    for j in range(len(files)):
        try:
            g = float(rot.unique_rotations[int(rot.map_rotation_ids(j))])
        except Exception:
            g = float("nan")
        rots.append(g)
    groups = {f: float(rots[stem2j[f]]) for f in FRAMES}
    for i, f in enumerate(FRAMES):
        want = ROT_GROUPS[i // 4]
        got = groups[f] % 360.0 if np.isfinite(groups[f]) else groups[f]
        if abs(got - want) > 1e-6:
            raise RuntimeError(("rotation group mismatch", f, groups[f], want))
    scale = float(dm.train_dataparser_outputs.dataparser_scale)
    box_gen = MitsubaSensorGenerator(
        dm.mi_train_dataset.cameras.to(pipeline.device), scale,
        dm.train_camera_optimizer, filter_type="box")
    cred["frames_checked"] = {f: {"j": int(stem2j[f]), "group": groups[f]} for f in FRAMES}
    cred["dataset_scale"] = scale
    cred["setup_total_s"] = float(time.time() - t0)

    return {
        "arm": arm, "cfg": config, "pipeline": pipeline, "scene": scene,
        "dm": dm, "rot": rot, "env": env, "qc": qc, "host": host,
        "mix": mix, "light_label": light_label, "checkpoint": ckpt_resolved,
        "checkpoint_sha": ckpt_sha, "step": int(step), "cred": cred,
        "stem2j": stem2j, "files": files, "rots": rots, "groups": groups,
        "box_gen": box_gen,
    }


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def load_mask_for(ctx, j, stem, H, W):
    import cv2
    if stem in SEALED_STEMS:
        raise RuntimeError(f"sealed view mask access blocked: {stem}")
    try:
        pth = Path(str(ctx["dm"].mi_train_dataparser_outputs.image_filenames[j]))
        m = cv2.imread(str(pth.parent.parent / "masks" / (pth.stem + ".png")),
                       cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise RuntimeError("mask read failed")
        if m.shape[:2] != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA)
        return m > 127
    except Exception:
        b = ctx["dm"].cached_train[j]
        if "mask" in b:
            return np.array(b["mask"]).reshape(H, W) > 0.5
        raise


def render_once(ctx, j, stem, seed, capture_metrics=True, save_arrays=False):
    """Run one official-protocol image and return arrays/metrics/timing."""
    pipeline = ctx["pipeline"]
    box_gen = ctx["box_gen"]
    scene = ctx["scene"]
    rot = ctx["rot"]
    dm = ctx["dm"]
    import cv2
    sensor_t0 = time.perf_counter()
    pm_pre = PeakMeter(); pm_full = PeakMeter()
    sensor = box_gen(int(j))
    idx = int(dm.cached_train[int(j)].get("image_idx", int(j)))
    rot.apply_sdf_scene(scene, idx)
    rot.apply_mi_sensor(sensor, idx)
    t0 = time.perf_counter()
    pm_pre.start(); pm_full.start()
    nerf_before = dict(NERF)
    from nerfstudio.utils.mi_util import render_aggregate
    try:
        raw = render_aggregate(
            scene, sensor=sensor, spp=SPP, spp_per_batch=SPP_BATCH,
            power_of_two=False, seed=int(seed), denoise_no_gbuffer=False,
            params=pipeline.params)
        torch.cuda.synchronize()
    finally:
        pm_pre.stop()
    render_end = time.perf_counter()
    den = mi.OptixDenoiser(input_size=(raw.shape[1], raw.shape[0]))
    img = den(raw)
    torch.cuda.synchronize()
    pm_full.stop()
    end = time.perf_counter()
    wall = end - t0
    hot_total = end - sensor_t0
    prgb = np.asarray(raw, dtype=np.float32)[..., :3]
    pd = np.asarray(img, dtype=np.float32)[..., :3]
    tm = {"wall_s": float(wall), "render_s": float(render_end - t0),
          "denoise_s": float(end - render_end),
          "sensor_s": float(t0 - sensor_t0),
          "image_ready_s": float(render_end - t0),
          "hot_total_s": float(hot_total), "full_wall_s": float(hot_total),
          "peak_mib": int(pm_pre.peak), "peak_full_mib": int(pm_full.peak),
          "host_peak_rss_mib": HT.peak_rss_mib(),
          "nerf_queries": int(NERF["calls"] - nerf_before["calls"]),
          "nerf_rays": int(NERF["rays"] - nerf_before["rays"]),
          "stats": {}}
    res = {"prgb": prgb, "pd": pd, "tm": tm}
    if capture_metrics:
        batch = dm.cached_train[int(j)]
        obs = batch["image"].float().cpu().numpy()
        Hh, Ww = obs.shape[:2]
        if prgb.shape[:2] != (Hh, Ww):
            prgb2 = cv2.resize(prgb, (Ww, Hh), interpolation=cv2.INTER_AREA)
            pd2 = cv2.resize(pd, (Ww, Hh), interpolation=cv2.INTER_AREA)
        else:
            prgb2, pd2 = prgb, pd
        mask = load_mask_for(ctx, int(j), stem, Hh, Ww)
        b2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
        if "mask" not in b2:
            b2["mask"] = torch.as_tensor(mask[..., None].astype(np.float32),
                                         device=pipeline.device)
        out = {"rgb": torch.as_tensor(pd2, dtype=torch.float32, device=pipeline.device)}
        t_score = time.perf_counter()
        metrics, _ = pipeline.model.get_image_metrics_and_images(out, b2)
        met = {k: float(v) for k, v in metrics.items()}
        dd = srgb(pd2)[mask] - srgb(obs[..., :3])[mask]
        met["fg_srgb_psnr"] = float(10 * np.log10(1.0 / max(float(np.mean(dd * dd)), 1e-12)))
        met["fg_srgb_mae"] = float(np.abs(dd).mean())
        ddr = srgb(prgb2)[mask] - srgb(obs[..., :3])[mask]
        met["fg_srgb_psnr_raw"] = float(10 * np.log10(1.0 / max(float(np.mean(ddr * ddr)), 1e-12)))
        met["image_mean_raw"] = float(prgb2.mean())
        met["image_mean_den"] = float(pd2.mean())
        met.update({k: v for k, v in tm.items() if k != "stats"})
        met["stats"] = tm["stats"]
        met["score_s"] = time.perf_counter() - t_score
        met["wall_total_s"] = time.perf_counter() - sensor_t0
        res["met"] = met
        if save_arrays:
            res["raw_resized"] = prgb2
            res["den_resized"] = pd2
    return res


def protocol_fields(ctx):
    return {
        "host": ctx["host"], "light": ctx["light_label"], "mix": ctx["mix"],
        "mode": "eval", "spp": SPP, "spp_per_batch": SPP_BATCH,
        "seeds": SEEDS,
        "seed_sequences": {str(s): [s + i for i in range(SPP // SPP_BATCH)] for s in SEEDS},
        "frames_list": FRAMES, "filter": "box", "primal_spp_mult": 1,
        "power_of_two": False, "denoise": "optix_plain_no_gbuffer",
        "eval_use_mask": True,
    }


def run_eval_arm(arm, out_root=OUT_ROOT, outdir=EVAL, resume=False):
    t_all = time.time()
    ctx = setup_arm(arm, out_root=out_root)
    cred = ctx["cred"]
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    atomic_json(jsonify(cred), outdir / f"credentials_{arm}.json")
    rep = protocol_fields(ctx)
    rep.update({
        "light_sha256": cred.get("light_sha256"),
        "direction_model": cred.get("direction_model"),
        "table_sha256": None,
        "backend": {k: os.environ.get(k) for k in (
            "GS_FAST_QUERY", "GS_FAST_MODE", "GS_FAST_BACKWARD",
            "GS_MAX_DEPTH", "GS_CANDIDATE_K", "GS_QUERY_CHUNK")},
        "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "mitsuba": mi.__version__, "drjit": dr.__version__,
        "argv": sys.argv, "cwd": os.getcwd(),
        "query_path": cred["query_path"],
        "saved_config_path": cred["config_path"],
        "saved_config_sha256": cred["config_sha256"],
        "train_checkpoint_sha256": cred.get("run513", {}).get("checkpoint_sha256"),
        "frames": {},
        "timing_caliber": {
            "wall_s": "render+sync+denoise+sync after sensor/rotation built",
            "hot_total_s": "sensor creation + rotation + render + sync + denoise + sync",
            "full_wall_s": "same full scope as hot_total_s",
            "render_s": "render_aggregate 256spp (4x64) + sync",
            "denoise_s": "one plain OptiX denoiser + sync",
            "sensor_s": "sensor creation + cached batch + rotation"},
        "protocol_note": "§5.13 internal 16 views x 2 seeds x 256 spp; native metrics via get_image_metrics_and_images on cloned batch",
        "run513": cred["run513"],
    })
    json_path = outdir / f"{arm}256.json"
    if resume and json_path.exists():
        try:
            old = json.loads(json_path.read_text(encoding="utf8"))
            if (old.get("light") == rep["light"] and old.get("host") == rep["host"]
                    and old.get("spp") == SPP and old.get("seeds") == SEEDS
                    and old.get("run513", {}).get("checkpoint_sha256") == ctx["checkpoint_sha"]):
                rep["frames"] = old.get("frames", {})
        except Exception:
            pass
    atomic_json(jsonify(rep), json_path)

    for i, stem in enumerate(FRAMES):
        j = ctx["stem2j"][stem]
        group = ctx["groups"][stem]
        rec = rep["frames"].get(stem) or {"group": float(group), "file": stem, "seeds": {}}
        for seed in SEEDS:
            if str(seed) in rec.get("seeds", {}):
                continue
            res = render_once(ctx, j, stem, seed, capture_metrics=True)
            rec["seeds"][str(seed)] = jsonify(res["met"])
            rep["frames"][stem] = rec
            atomic_json(jsonify(rep), json_path)
            print(f"[eval {arm}] {stem} seed={seed} psnr={res['met'].get('psnr'):.4f} "
                  f"wall={res['tm']['wall_s']:.2f}s hot={res['tm']['hot_total_s']:.2f}s "
                  f"nerfq={res['tm']['nerf_queries']} py={res['tm']['peak_mib']}MiB", flush=True)
            if stem == "0004" and int(seed) == 1:
                ap = ARTIFACTS / f"{arm}_0004_1.npz"
                tmp = str(ap) + ".tmp.npz"
                np.savez_compressed(tmp, raw=res["prgb"].astype(np.float32),
                                    den=res["pd"].astype(np.float32),
                                    psnr=np.array(res["met"]["psnr"]),
                                    ssim=np.array(res["met"]["ssim"]),
                                    lpips=np.array(res["met"]["lpips"]),
                                    fg_srgb_psnr=np.array(res["met"]["fg_srgb_psnr"]),
                                    fg_srgb_mae=np.array(res["met"]["fg_srgb_mae"]))
                os.replace(tmp, ap)
                cred["replay_reference_npz"] = str(ap)
                cred["replay_reference_record"] = {
                    k: res["met"][k] for k in ("psnr", "ssim", "lpips", "fg_srgb_psnr",
                                               "fg_srgb_mae", "wall_s", "nerf_queries")
                }
                atomic_json(jsonify(cred), outdir / f"credentials_{arm}.json")
            gc.collect(); torch.cuda.empty_cache()

    mean = {}
    for s in SEEDS:
        vals = [r["seeds"][str(s)]["psnr"] for r in rep["frames"].values()
                if str(s) in r.get("seeds", {}) and "psnr" in r["seeds"][str(s)]]
        mean[str(s)] = {"psnr": float(np.mean(vals)) if vals else None,
                        "n_frames": len(vals)}
    rep["mean"] = mean
    rep["nerf_queries_total"] = int(sum(
        int(r["seeds"][str(s)].get("nerf_queries", 0))
        for r in rep["frames"].values() for s in SEEDS
        if str(s) in r.get("seeds", {})))
    rep["completed"] = all(
        all(str(s) in rep["frames"].get(f, {}).get("seeds", {}) for s in SEEDS)
        for f in FRAMES)
    rep["written_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rep["host_peak_rss_mib"] = HT.peak_rss_mib()
    rep["eval_process_wall_s"] = float(time.time() - t_all)
    if arm in ("N", "Nold"):
        if rep["nerf_queries_total"] <= 0:
            raise RuntimeError(f"{arm} eval issued no neural radiance queries")
    else:
        if rep["nerf_queries_total"] != 0:
            raise RuntimeError(f"{arm} GS eval issued NeRF radiance queries")
    atomic_json(jsonify(rep), json_path)
    print(f"[eval {arm}] DONE complete={rep['completed']} mean={mean} "
          f"nerfq_total={rep['nerf_queries_total']} wall={rep['eval_process_wall_s']:.1f}s",
          flush=True)
    return rep


def run_replay_arm(arm, out_root=OUT_ROOT, outdir=EVAL):
    """Fresh second-process reload replay of canonical frame 0004 seed1."""
    ctx = setup_arm(arm, out_root=out_root)
    cred = ctx["cred"]
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    canon_path = outdir / f"{arm}256.json"
    canon = json.loads(canon_path.read_text(encoding="utf8"))
    cseed = canon["frames"]["0004"]["seeds"]["1"]
    ref_npz = ARTIFACTS / f"{arm}_0004_1.npz"
    if not ref_npz.exists():
        raise RuntimeError(f"missing canonical replay arrays {ref_npz}")
    z = np.load(str(ref_npz))
    raw_ref = z["raw"].astype(np.float64)
    den_ref = z["den"].astype(np.float64)
    j = ctx["stem2j"]["0004"]
    res = render_once(ctx, j, "0004", 1, capture_metrics=True,
                      save_arrays=True)
    raw_new = res["prgb"].astype(np.float64)
    den_new = res["pd"].astype(np.float64)
    if raw_new.shape != raw_ref.shape or den_new.shape != den_ref.shape:
        raise RuntimeError(("replay shape mismatch", raw_ref.shape, raw_new.shape))

    def adiff(a, b):
        d = np.abs(a - b)
        return {"max_abs": float(d.max()), "l1": float(d.sum()),
                "mean_abs": float(d.mean()),
                "rel_l1": float(d.sum() / max(float(np.abs(b).sum()), 1e-30)),
                "equal": bool(np.array_equal(a, b))}

    met_new = res["met"]
    keys = ["psnr", "ssim", "lpips", "mape", "fg_srgb_psnr", "fg_srgb_mae",
            "fg_srgb_psnr_raw"]
    mdiff = {}
    for k in keys:
        mdiff[k] = {"canonical": float(cseed.get(k)),
                    "replay": float(met_new.get(k)),
                    "diff": float(met_new.get(k)) - float(cseed.get(k))}
    out = {
        "arm": arm, "frame": "0004", "seed": 1, "host": ctx["host"],
        "reloaded": True,
        "checkpoint_sha256": ctx["checkpoint_sha"],
        "canonical_checkpoint_sha256": canon["run513"]["checkpoint_sha256"],
        "config_sha256": cred["config_sha256"],
        "raw_replay_diff": adiff(raw_new, raw_ref),
        "den_replay_diff": adiff(den_new, den_ref),
        "official_metric_replay_diff": mdiff,
        "canonical_nerf_queries": int(cseed.get("nerf_queries", -1)),
        "replay_nerf_queries": int(met_new.get("nerf_queries", -1)),
        "replay_peak_mib": int(res["tm"]["peak_mib"]),
        "credential": cred,
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if ctx["checkpoint_sha"] != canon["run513"]["checkpoint_sha256"]:
        raise RuntimeError("replay checkpoint differs from canonical")
    atomic_json(jsonify(out), outdir / f"replay_{arm}.json")
    print(f"[replay {arm}] raw rel_l1={out['raw_replay_diff']['rel_l1']:.3e} "
          f"den rel_l1={out['den_replay_diff']['rel_l1']:.3e} "
          f"psnr_diff={mdiff['psnr']['diff']:.3e}", flush=True)
    return out


def run_timing_arm(arm, out_root=OUT_ROOT, outdir=TIMING, repeat=0):
    """Clean uncaptured process timing: one warmup + 16 frames seed1."""
    ctx = setup_arm(arm, out_root=out_root)
    cred = ctx["cred"]
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    j0 = ctx["stem2j"][FRAMES[0]]
    wz = render_once(ctx, j0, FRAMES[0], 1, capture_metrics=False)
    torch.cuda.synchronize()
    time.sleep(0.5)
    cold_start_s = float(time.time() - T_MODULE)
    per = []
    process_peak = 0
    for stem in FRAMES:
        j = ctx["stem2j"][stem]
        r = render_once(ctx, j, stem, 1, capture_metrics=False)
        tm = r["tm"]
        process_peak = max(process_peak, int(tm["peak_full_mib"]))
        rec = {"frame": stem, "seed": 1, "group": float(ctx["groups"][stem]),
               "hot_total_s": tm["hot_total_s"], "wall_s": tm["wall_s"],
               "full_wall_s": tm["full_wall_s"], "sensor_s": tm["sensor_s"],
               "render_s": tm["render_s"], "denoise_s": tm["denoise_s"],
               "image_ready_s": tm["image_ready_s"],
               "peak_mib": tm["peak_mib"], "peak_full_mib": tm["peak_full_mib"],
               "host_peak_rss_mib": tm["host_peak_rss_mib"],
               "nerf_queries": tm["nerf_queries"], "nerf_rays": tm["nerf_rays"]}
        per.append(rec)
        print(f"[timing {arm}] {stem} hot={rec['hot_total_s']:.3f}s "
              f"render={rec['render_s']:.3f}s den={rec['denoise_s']:.3f}s "
              f"peak={rec['peak_full_mib']}MiB nerfq={rec['nerf_queries']}", flush=True)
        gc.collect(); torch.cuda.empty_cache()
    hot = np.array([x["hot_total_s"] for x in per], dtype=float)
    wall = np.array([x["full_wall_s"] for x in per], dtype=float)
    render_only = np.array([x["wall_s"] for x in per], dtype=float)
    train_wall = None
    if arm != "Nold":
        start, ckpts, mi_rows = load_logs(arm)
        train_wall = {
            "mi_steps_wall_s": float(sum(float(r["wall_s"]) for r in mi_rows)),
            "mi_steps_mean_s": float(np.mean([float(r["wall_s"]) for r in mi_rows])),
            "mi_steps_min_s": float(np.min([float(r["wall_s"]) for r in mi_rows])),
            "mi_steps_max_s": float(np.max([float(r["wall_s"]) for r in mi_rows])),
        }
        prog = LOGS / f"progress_{arm}.json"
        if prog.exists():
            try:
                pj = json.loads(prog.read_text(encoding="utf8"))
                train_wall["process_elapsed_s"] = pj.get("elapsed_s")
            except Exception:
                pass

    def stats(a):
        return {"mean": float(a.mean()), "median": float(np.median(a)),
                "p90": float(np.percentile(a, 90)), "min": float(a.min()),
                "max": float(a.max()), "std": float(a.std()), "n": int(len(a))}

    out = {
        "arm": arm, "mode": "timing_clean", "repeat": int(repeat),
        "host": ctx["host"], "light": ctx["light_label"],
        "spp": SPP, "spp_per_batch": SPP_BATCH, "seed": 1, "frames": FRAMES,
        "protocol": "uncaptured clean separate process; one warmup frame; seed1; "
                    "render_aggregate 4x64 spp with plain OptiX denoise; no metrics/npz",
        "warmup": {"frame": FRAMES[0], "seed": 1,
                   "hot_total_s": float(wz["tm"]["hot_total_s"]),
                   "wall_s": float(wz["tm"]["wall_s"])},
        "cold_start_s": cold_start_s,
        "cold_start_caliber": "module start through setup, load, index build, warmup and sync (before timed frames)",
        "process_total_wall_s": float(time.time() - T_MODULE),
        "load_s": float(cred["load_s"]),
        "setup_s": float(cred.get("setup_total_s", 0.0)),
        "per_frame": per,
        "stats": {"hot_total_s": stats(hot), "full_wall_s": stats(wall),
                  "render_plus_denoise_wall_s": stats(render_only)},
        "peak_mib": int(max(x["peak_full_mib"] for x in per)),
        "peak_render_mib": int(max(x["peak_mib"] for x in per)),
        "host_peak_rss_mib": HT.peak_rss_mib(),
        "process_peak_gpu_mib": int(process_peak),
        "nerf_queries_total": int(sum(x["nerf_queries"] for x in per)),
        "credential": cred,
        "training_wall": train_wall,
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if arm in ("N", "Nold") and out["nerf_queries_total"] <= 0:
        raise RuntimeError(f"{arm} timing issued no NeRF queries")
    if arm not in ("N", "Nold") and out["nerf_queries_total"] != 0:
        raise RuntimeError(f"{arm} GS timing issued NeRF queries")
    fn = (outdir / f"{arm}_timing.json" if int(repeat) == 0
          else outdir / f"{arm}_timing_r{int(repeat)}.json")
    atomic_json(jsonify(out), fn)
    print(f"[timing {arm}] DONE repeat={repeat} "
          f"hot_mean={out['stats']['hot_total_s']['mean']:.3f}s "
          f"median={out['stats']['hot_total_s']['median']:.3f} "
          f"p90={out['stats']['hot_total_s']['p90']:.3f} "
          f"peak={out['peak_mib']}MiB", flush=True)
    return out


def run_all(args):
    """Orchestrator: each arm/mode in a brand new subprocess, serial."""
    py = sys.executable
    script = str(Path(__file__).resolve())
    order = ["N", "SF", "SU", "J", "A", "Nold"]

    def sh(cmd, logname):
        LOGS.mkdir(parents=True, exist_ok=True)
        print(f"[eval-dispatcher] {' '.join(cmd)}", flush=True)
        with open(LOGS / logname, "a", encoding="utf8") as fh:
            fh.write(f"\n===== {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} "
                     f"{' '.join(cmd)} =====\n")
            fh.flush()
            rc = subprocess.call(cmd, cwd=str(ROOT))
        if rc != 0:
            raise SystemExit(f"command failed rc={rc}: {cmd}")

    if args.mode == "all_eval":
        for arm in order:
            sh([py, script, "--arm", arm, "--mode", "eval"], f"run_eval_{arm}.log")
            sh([py, script, "--arm", arm, "--mode", "replay"], f"run_eval_{arm}.log")
    elif args.mode == "all_timing":
        for arm in order:
            sh([py, script, "--arm", arm, "--mode", "timing"], f"run_timing_{arm}.log")
    elif args.mode == "all_timing_repeat":
        for arm in reversed(order):
            sh([py, script, "--arm", arm, "--mode", "timing",
                "--repeat", str(int(args.repeat))], f"run_timing_{arm}.log")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["N", "A", "J", "SF", "SU", "Nold"])
    ap.add_argument("--mode", choices=["eval", "replay", "timing",
                                       "all_eval", "all_timing",
                                       "all_timing_repeat"], default="eval")
    ap.add_argument("--out-root", default=str(OUT_ROOT))
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--repeat", type=int, default=0)
    args = ap.parse_args()
    if args.mode.startswith("all_"):
        run_all(args)
        return
    if not args.arm:
        raise SystemExit("--arm required")
    outroot = Path(args.out_root)
    if args.mode == "eval":
        od = Path(args.outdir) if args.outdir else EVAL
        run_eval_arm(args.arm, out_root=outroot, outdir=od, resume=args.resume)
    elif args.mode == "replay":
        od = Path(args.outdir) if args.outdir else EVAL
        run_replay_arm(args.arm, out_root=outroot, outdir=od)
    elif args.mode == "timing":
        od = Path(args.outdir) if args.outdir else TIMING
        run_timing_arm(args.arm, out_root=outroot, outdir=od, repeat=args.repeat)


if __name__ == "__main__":
    main()
