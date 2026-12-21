"""§5.16R Hotdog three-environment official XML relight evaluation.

One fresh process per (root, arm, environment):
  root = results/hotdog_transfer_516r/s<seed> (SU/J) or .../HR (N);
  installs hotdog_guard516r relight whitelist for exactly 20 frames of that
  environment, disables training cache, loads the official XML environment
  scenes/emitters/<env>/scene.xml with gs_env_checkpoint explicitly cleared,
  test_data = data/instant-ngp/relight_evaluate/hotdog-diffuse_in_<env>;
  runs the official nerfstudio/scripts/eval.py ComputePSNR.main with
  effective 512 spp = base 128 x primal_spp_mult 4, seed 0,
  mock_zero_rotation=True, pre_mult_mask=False, eval_mode=all, load_mask=True,
  eval_use_mask=True;
  records per-frame metrics/fg MAE/mask/query counts and adds actual GT
  file SHA256s; cross-checks official aggregate mean against row mean <=1e-4;
  exports root/export/<env>/<arm>.json and
  root/relight/credentials/credentials_<env>_<arm>.json.
"""
from __future__ import annotations
import argparse, gc, hashlib, json, math, os, sys, threading, time
from pathlib import Path

T_MODULE = time.time()
import hotdog_common516r as C
C.setup_runtime()
import numpy as np
import torch
import mitsuba as mi
import drjit as dr
import yaml
from nerfstudio.scripts import train as _train  # noqa: F401 (YAML tags)
mi.set_variant("cuda_ad_rgb")
import hotdog_guard516r as G

REL = C.REL
ENVS = C.ENVS
REL_BASE_SPP = C.REL_BASE_SPP
REL_PRIMAL_SPP_MULT = C.REL_PRIMAL_SPP_MULT
REL_EFFECTIVE_SPP = C.REL_EFFECTIVE_SPP
NERF_COUNTER = {"calls": 0, "rays": 0}
TEX_FILES = {"lythwood": "textures/lythwood.exr",
             "ballroom": "textures/ballroom.hdr",
             "cathedral_prerotate": "textures/env.exr"}


def install_nerf_counter():
    from emitters.nerf import NeRFEmitter
    if getattr(NeRFEmitter.eval, "_hotdog516r_counted", False):
        return
    orig = NeRFEmitter.eval

    def counted(self, si, active=True):
        NERF_COUNTER["calls"] += 1
        try:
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
        return {"root": root, "arm": "N", "lock": lock, "seed": None,
                "config": base / "config.yml",
                "checkpoint": base / "nerfstudio_models" / "step-000002319.ckpt"}
    if arm not in ("SU", "J"):
        raise ValueError(arm)
    name = root.name
    if len(name) < 2 or name[0] != "s" or not name[1:].isdigit():
        raise RuntimeError(("GS root must be results/hotdog_transfer_516r/s<seed>", str(root)))
    seed = int(name[1:])
    if seed not in C.SEEDS:
        raise RuntimeError(("unknown formal seed", seed))
    ep = C.read(C.R / "endpoints516.json")
    C.need(ep["seeds"][str(seed)]["paired_steps_verified"] is True, "paired steps not verified")
    lock = ep["seeds"][str(seed)]["locks"][arm]
    base = C.GS_ROOT / f"s{seed}" / arm / "sdf-nerfacto" / "v1"
    return {"root": root, "arm": arm, "lock": lock, "seed": seed,
            "config": base / "config.yml",
            "checkpoint": base / "nerfstudio_models" / "step-000002319.ckpt"}


def load_cfg_for_relight(cfg_path, env, expected_cfg_sha, expected_ckpt_sha):
    cfg_path = Path(cfg_path).resolve()
    if C.sha256_file(cfg_path) != expected_cfg_sha:
        raise RuntimeError(("source config sha mismatch", str(cfg_path)))
    src_text = cfg_path.read_text(encoding="utf8")
    cfg = yaml.load(src_text, Loader=yaml.Loader)
    overrides = {}
    cfg.vis = "none"
    cfg.load_dir = cfg_path.parent / "nerfstudio_models"
    cfg.load_step = 2319
    overrides.update({"vis": "none", "load_dir": str(cfg.load_dir), "load_step": 2319})
    cfg.pipeline.model.eval_use_mask = True
    cfg.pipeline.datamanager.dataparser.load_mask = True
    cfg.pipeline.datamanager.eval_num_images_to_sample_from = 0
    cfg.pipeline.datamanager.eval_num_times_to_repeat_images = 0
    cfg.pipeline.datamanager.train_num_images_to_sample_from = 0
    cfg.pipeline.datamanager.train_num_times_to_repeat_images = 0
    cfg.pipeline.override_eval_images_metrics = False
    cfg.pipeline.use_nerf_render = False
    cfg.pipeline.datamanager.use_test_rotations = False
    test_root = (C.REL_ROOT / f"hotdog-diffuse_in_{env}").resolve()
    xml_path = (C.XML_ROOT / env / "scene.xml").resolve()
    cfg.pipeline.datamanager.dataparser.test_data = test_root
    cfg.pipeline.datamanager.dataparser.eval_mode = "all"
    cfg.pipeline.datamanager.dataparser.load_mask = True
    cfg.pipeline.model.eval_use_mask = True
    cfg.pipeline.datamanager.mock_zero_rotation = True
    cfg.pipeline.datamanager.pre_mult_mask = False
    cfg.pipeline.emitter_xml_path = xml_path
    cfg.pipeline.env_map_path = None
    cfg.pipeline.gs_env_checkpoint = None
    cfg.pipeline.guiding_type = "emitter_xml"
    cfg.pipeline.spp = REL_BASE_SPP
    cfg.pipeline.primal_spp_mult = REL_PRIMAL_SPP_MULT
    cfg.pipeline.spp_per_batch = 256
    cfg.pipeline.power_of_two = False
    cfg.pipeline.denoise = False
    cfg.pipeline.hide_emitters = False
    cfg.pipeline.override_eval_images_metrics = False
    cfg.pipeline.use_nerf_render = False
    overrides.update({
        "pipeline.model.eval_use_mask": True,
        "pipeline.datamanager.dataparser.load_mask": True,
        "pipeline.datamanager.eval_num_images_to_sample_from": 0,
        "pipeline.datamanager.eval_num_times_to_repeat_images": 0,
        "pipeline.datamanager.train_num_images_to_sample_from": 0,
        "pipeline.datamanager.train_num_times_to_repeat_images": 0,
        "pipeline.override_eval_images_metrics": False,
        "pipeline.use_nerf_render": False,
        "pipeline.datamanager.use_test_rotations": False,
        "pipeline.datamanager.dataparser.test_data": str(test_root),
        "pipeline.datamanager.dataparser.eval_mode": "all",
        "pipeline.datamanager.mock_zero_rotation": True,
        "pipeline.datamanager.pre_mult_mask": False,
        "pipeline.emitter_xml_path": str(xml_path),
        "pipeline.env_map_path": None,
        "pipeline.gs_env_checkpoint": None,
        "pipeline.guiding_type": "emitter_xml",
        "pipeline.spp": REL_BASE_SPP,
        "pipeline.primal_spp_mult": REL_PRIMAL_SPP_MULT,
        "pipeline.spp_per_batch": 256,
        "pipeline.power_of_two": False,
        "pipeline.denoise": False,
        "pipeline.hide_emitters": False,
    })
    return cfg, src_text, overrides, test_root, xml_path


def _rows_mean(rows, key):
    return float(np.mean([float(r[key]) for r in rows]))


def run_one(root, arm, env):
    t_proc = time.time()
    if env not in ENVS:
        raise ValueError(env)
    info = resolve_arm(root, arm)
    root = info["root"]; lock = info["lock"]
    cfg_path = info["config"]; ckpt_path = info["checkpoint"]
    if not cfg_path.exists() or not ckpt_path.exists():
        raise RuntimeError(("missing frozen asset", str(cfg_path), str(ckpt_path)))
    if C.sha256_file(cfg_path) != lock["config"]:
        raise RuntimeError("source config sha mismatch")
    if C.sha256_file(ckpt_path) != lock["checkpoint"]:
        raise RuntimeError("checkpoint sha mismatch")
    plan, ph = C.plan_and_sha()
    exp = plan["data"]["relight"][env]
    G.install("relight", env)
    install_nerf_counter()
    C.register_hotdog_boundary()
    cfg, src_text, overrides, test_root, xml_path = load_cfg_for_relight(
        cfg_path, env, lock["config"], lock["checkpoint"])
    import nerfstudio.scripts.eval as eval_mod
    orig_yaml_load = yaml.load
    orig_eval_setup = eval_mod.eval_setup
    CAP = {"pipeline": None, "config": None, "checkpoint": None, "step": None,
           "rows": [], "pending": None, "cred": None, "yaml_shim_hits": 0,
           "before_td": None, "before_dd": None}

    def yaml_load_shim(stream, Loader=None, **kw):
        if isinstance(stream, str) and stream.strip() == src_text.strip():
            CAP["yaml_shim_hits"] += 1
            return cfg
        return orig_yaml_load(stream, Loader=Loader, **kw)

    def wrap_pipeline(config, pipeline, ckpt, step):
        ck_res = Path(ckpt).resolve()
        if int(step) != 2319:
            raise RuntimeError(("loaded step", step))
        if ck_res != ckpt_path.resolve():
            raise RuntimeError(("checkpoint path mismatch", str(ck_res)))
        ck_sha = C.sha256_file(ck_res)
        if ck_sha != lock["checkpoint"]:
            raise RuntimeError(("checkpoint sha mismatch", ck_sha))
        if C.sha256_file(cfg_path) != lock["config"]:
            raise RuntimeError("source config changed during load")
        env_obj = pipeline.sdf_scene.environment()
        dm = pipeline.datamanager
        ev = C.verify_eval_dataset(pipeline, "relight", env=env)
        if not ev["data_root"].replace("\\", "/").rstrip("/").endswith("/hotdog-diffuse_in_" + env):
            raise RuntimeError(("relight data_root mismatch", ev["data_root"]))
        if ev["transforms_sha256"] != exp["transforms_sha256"]:
            raise RuntimeError(("relight transforms sha mismatch", env))
        if getattr(dm, "cached_train", []) != []:
            raise RuntimeError("train cache not empty")
        if getattr(env_obj, "gs_env", None) is not None:
            raise RuntimeError("relight loaded GS capture light")
        if getattr(env_obj, "nerf_emitter_op", None) is not None:
            raise RuntimeError("relight loaded NeRF capture light")
        if config.pipeline.gs_env_checkpoint is not None:
            raise RuntimeError("relight gs_env_checkpoint not cleared")
        if getattr(config.pipeline, "env_map_path", None) is not None:
            raise RuntimeError("relight env_map_path not cleared")
        if type(env_obj).__name__ in ("VonMisesFisherEmitter", "NeRFEmitter"):
            raise RuntimeError(("relight neural environment", type(env_obj).__name__))
        if str(Path(config.pipeline.emitter_xml_path).resolve()) != str(xml_path):
            raise RuntimeError(("XML override mismatch", config.pipeline.emitter_xml_path))
        if str(config.pipeline.guiding_type) != "emitter_xml":
            raise RuntimeError(("guiding_type", config.pipeline.guiding_type))
        if pipeline.path_guiding.__class__.__name__ != "EmitterXMLGuiding":
            raise RuntimeError(("guiding class", pipeline.path_guiding.__class__.__name__))
        # protocol value checks
        if int(config.pipeline.spp) != REL_BASE_SPP or int(config.pipeline.primal_spp_mult) != REL_PRIMAL_SPP_MULT:
            raise RuntimeError(("spp protocol", config.pipeline.spp, config.pipeline.primal_spp_mult))
        if int(config.pipeline.spp_per_batch) != 256 or bool(config.pipeline.power_of_two) is not False:
            raise RuntimeError(("spp batch protocol", config.pipeline.spp_per_batch, config.pipeline.power_of_two))
        if bool(config.pipeline.denoise) is not False or bool(config.pipeline.hide_emitters) is not False:
            raise RuntimeError(("renderer protocol", config.pipeline.denoise, config.pipeline.hide_emitters))
        if bool(config.pipeline.override_eval_images_metrics) is not False:
            raise RuntimeError("override eval metrics unexpectedly on")
        if bool(config.pipeline.datamanager.mock_zero_rotation) is not True:
            raise RuntimeError("mock_zero_rotation not active")
        if bool(config.pipeline.datamanager.pre_mult_mask) is not False:
            raise RuntimeError("pre_mult_mask not False")
        if bool(config.pipeline.datamanager.dataparser.load_mask) is not True:
            raise RuntimeError("load_mask not True")
        if bool(config.pipeline.model.eval_use_mask) is not True:
            raise RuntimeError("eval_use_mask not True")
        if str(config.pipeline.datamanager.dataparser.eval_mode) != "all":
            raise RuntimeError(("eval_mode", config.pipeline.datamanager.dataparser.eval_mode))
        tex = (C.XML_ROOT / env / TEX_FILES[env]).resolve()
        xml_sha = C.sha256_file(xml_path); tex_sha = C.sha256_file(tex)
        if xml_sha != exp["xml_sha256"] or tex_sha != exp["texture_sha256"]:
            raise RuntimeError(("XML/texture sha mismatch vs plan", env, xml_sha, tex_sha))
        rot = pipeline.rotater
        rot_ids = sorted(set(int(x) for x in rot.rotation_ids.cpu().tolist()))
        zero_id = int(rot.id_mapping[0.0])
        rot_rec = {
            "mock_zero_rotation": bool(dm.config.mock_zero_rotation),
            "rotation_ids_unique": rot_ids,
            "zero_rotation_id": zero_id,
            "zero_rotation_value": float(rot.unique_rotations[zero_id]),
            "rotation_transform_is_identity": bool(np.allclose(
                rot.get_mi_transform(zero_id).matrix, np.eye(4), atol=1e-6)),
        }
        if rot_ids != [zero_id] or abs(rot_rec["zero_rotation_value"]) > 1e-9:
            raise RuntimeError(("mock zero rotation not effective", rot_rec))
        if not rot_rec["rotation_transform_is_identity"]:
            raise RuntimeError(("zero rotation transform not identity", rot_rec))
        env_info = {
            "env_class": type(env_obj).__name__,
            "xml_path": str(xml_path), "xml_sha256": xml_sha,
            "texture_path": str(tex), "texture_sha256": tex_sha,
            "guiding_class": pipeline.path_guiding.__class__.__name__,
            "config_guiding_type": str(config.pipeline.guiding_type),
            "config_emitter_xml_path": str(config.pipeline.emitter_xml_path),
            "config_gs_env_checkpoint": (None if config.pipeline.gs_env_checkpoint is None
                                         else str(config.pipeline.gs_env_checkpoint)),
            "config_env_map_path": (None if getattr(config.pipeline, "env_map_path", None) is None
                                    else str(config.pipeline.env_map_path)),
        }
        cred = {
            "arm": arm, "mode": "relight", "env": env, "pid": os.getpid(),
            "python": sys.version.split()[0], "torch": torch.__version__,
            "mitsuba": mi.__version__, "drjit": dr.__version__,
            "cwd": os.getcwd(),
            "source_config_path": str(cfg_path),
            "source_config_sha256": lock["config"],
            "checkpoint_path": str(ck_res), "checkpoint_sha256": ck_sha,
            "step": 2319, "reloaded": True, "training_updates": 0,
            "eval_use_mask": True, "eval_overrides": overrides,
            "config_load_dir_after": str(Path(config.load_dir).resolve()),
            "model_class": pipeline.model.__class__.__name__,
            "env_class": type(env_obj).__name__,
            "guiding_class": pipeline.path_guiding.__class__.__name__,
            "guiding_type": str(config.pipeline.guiding_type),
            "relight_env": env_info,
            "rotation_state": rot_rec,
            "param_digest": C.param_digest(pipeline),
            "object_summary": {
                "note": "checkpoint identity verified by hashes; parameter digest recorded before/after evaluation",
                "checkpoint_path": str(ck_res), "checkpoint_sha256": ck_sha,
            },
            "eval_dataset": ev,
            "official_eval_entry": "nerfstudio/scripts/eval.py ComputePSNR.main",
            "official_eval_config_shim": ("in-memory preloaded cfg returned for exact source text; "
                                          "source file untouched; only eval overrides applied"),
            "protocol": {
                "effective_spp": REL_EFFECTIVE_SPP, "base_spp": REL_BASE_SPP,
                "primal_spp_mult": REL_PRIMAL_SPP_MULT,
                "spp_per_batch": int(config.pipeline.spp_per_batch),
                "power_of_two": bool(config.pipeline.power_of_two),
                "denoise": bool(config.pipeline.denoise),
                "filter": "gaussian", "mock_zero_rotation": True,
                "pre_mult_mask": False, "eval_mode": "all", "load_mask": True,
                "eval_use_mask": True, "seed": 0,
            },
        }
        orig_render = pipeline.render_camera_outputs
        orig_metric = pipeline.model.get_image_metrics_and_images
        eval_files = ev["image_filenames"]
        data_root = C.REL_ROOT / f"hotdog-diffuse_in_{env}"
        raw_dir = C.WORK / "eval_raw" / root.name / arm / "relight" / env
        raw_dir.mkdir(parents=True, exist_ok=True)

        def render_wrapped(cameras, camera_idx, crop_data=None):
            nerf0 = int(NERF_COUNTER["calls"])
            gs0 = gs_stats(); ge0 = ge_stats()
            pm = PeakMeter(); pm.start()
            t0 = time.perf_counter()
            try:
                out = orig_render(cameras, camera_idx, crop_data)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
            finally:
                pm.stop()
            nerf1 = int(NERF_COUNTER["calls"])
            gs1 = gs_stats(); ge1 = ge_stats()
            CAP["pending"] = {
                "camera_idx": int(camera_idx),
                "nerf_queries": int(nerf1 - nerf0),
                "gs_query_rays": int(gs1["rays"] - gs0["rays"]),
                "gs_query_calls": int(gs1["calls"] - gs0["calls"]),
                "gs_eval_calls": int(ge1["calls"] - ge0["calls"]),
                "hot_total_s": float(dt),
                "peak_mib": int(pm.peak),
            }
            return out

        def metric_wrapped(outputs, batch):
            metrics, images = orig_metric(outputs, batch)
            counts = CAP["pending"] or {}
            CAP["pending"] = None
            idx = int(batch["image_idx"])
            if counts.get("camera_idx") != idx:
                raise RuntimeError(("camera idx mismatch in official loop",
                                    counts.get("camera_idx"), idx))
            stem = os.path.splitext(eval_files[idx])[0]
            if stem != REL[idx]:
                raise RuntimeError(("relight local idx/stem mismatch", idx, stem))
            pred = outputs["rgb"].detach().cpu().numpy().astype(np.float32)
            obs = batch["image"].detach().cpu().numpy().astype(np.float32)
            mask = batch["mask"].detach().cpu().numpy()
            if mask.ndim == 3:
                mask = mask[..., 0]
            mask_bool = mask > 0.5
            fg_pixels = int(mask_bool.sum())
            if fg_pixels <= 0:
                raise RuntimeError(("empty relight mask", env, arm, stem))
            fg = C.fg_metrics(pred, obs[..., :3], mask_bool)
            if (counts.get("nerf_queries", 0) != 0 or counts.get("gs_query_rays", 0) != 0
                    or counts.get("gs_query_calls", 0) != 0 or counts.get("gs_eval_calls", 0) != 0):
                raise RuntimeError(("capture light query leak in relight", env, arm, stem, counts))
            raw_path = raw_dir / f"{stem}.npy"
            np.save(str(raw_path), pred)
            src_img = data_root / "images" / f"{stem}.exr"
            src_mask = data_root / "masks" / f"{stem}.png"
            rec = {
                "frame": stem, "seed": 0,
                "psnr": float(metrics["psnr"]), "ssim": float(metrics["ssim"]),
                "lpips": float(metrics["lpips"]),
                "fg_srgb_mae": float(fg["fg_srgb_mae"]),
                "fg_srgb_psnr": float(fg["fg_srgb_psnr"]),
                "fg_pixels": fg_pixels,
                "nerf_queries": int(counts["nerf_queries"]),
                "gs_query_rays": int(counts["gs_query_rays"]),
                "gs_query_calls": int(counts["gs_query_calls"]),
                "gs_eval_calls": int(counts["gs_eval_calls"]),
                "dir_calls": 0,
                "mape": float(metrics.get("mape", 0.0)),
                "local_index": idx,
                "raw_rgb_npy": str(raw_path),
                "gt_exr": str(src_img), "gt_mask": str(src_mask),
                "gt_exr_sha256": C.sha256_file(src_img),
                "gt_mask_sha256": C.sha256_file(src_mask),
                "hot_total_s": float(counts["hot_total_s"]),
                "peak_mib": int(counts["peak_mib"]),
            }
            for k, v in rec.items():
                if isinstance(v, float) and not math.isfinite(v):
                    raise RuntimeError(("non-finite relight metric", env, arm, stem, k, v))
            CAP["rows"].append(rec)
            return metrics, images

        pipeline.render_camera_outputs = render_wrapped
        pipeline.model.get_image_metrics_and_images = metric_wrapped
        CAP["pipeline"] = pipeline
        CAP["config"] = config
        CAP["checkpoint"] = ck_res
        CAP["step"] = int(step)
        CAP["cred"] = cred
        CAP["load_s"] = float(time.time() - t_proc)
        before_dd = C.param_digest(pipeline)
        before_td = C.torch_param_digest(pipeline)
        fs = C.freeze_eval_state(pipeline)
        cred["param_digest_before_eval"] = before_dd
        cred["torch_param_digest_before_eval"] = before_td
        cred["freeze_state"] = fs
        CAP["before_dd"] = before_dd
        CAP["before_td"] = before_td
        cred["cold_start_s"] = float(time.time() - T_MODULE)
        return config, pipeline, ck_res, step

    def ev_setup_wrapped(*a, **kw):
        config, pipeline, ckpt, step = orig_eval_setup(*a, **kw)
        return wrap_pipeline(config, pipeline, ckpt, step)

    eval_mod.eval_setup = ev_setup_wrapped
    yaml.load = yaml_load_shim
    official_path = root / "relight" / "official" / env / f"{arm}.json"
    try:
        from nerfstudio.scripts.eval import ComputePSNR
        official_path.parent.mkdir(parents=True, exist_ok=True)
        job = ComputePSNR(
            load_config=cfg_path,
            output_path=official_path,
            render_output_path=None,
            mesh_xml_path=None,
            emitter_xml_path=xml_path,
            test_data=test_root,
            camera_res_scale_factor=None,
            hide_emitters=False,
            pre_mult_mask=False,
            load_mask=True,
            eval_use_mask=True,
            use_test_rotations=None,
            spp=REL_BASE_SPP,
            mi_data_split=None,
            override_eval_images_metrics=False,
            mock_zero_rotation=True,
            eval_mode="all",
            load_occlusion=False,
            safe_exp_max=None,
            mesh_path=None,
        )
        job.main()
    finally:
        yaml.load = orig_yaml_load
        eval_mod.eval_setup = orig_eval_setup

    if CAP["pipeline"] is None:
        raise RuntimeError("official eval did not call eval_setup")
    if CAP["yaml_shim_hits"] != 1:
        raise RuntimeError(("official eval config shim not hit exactly once",
                            CAP["yaml_shim_hits"]))
    rows = sorted(CAP["rows"], key=lambda r: r["frame"])
    if [r["frame"] for r in rows] != REL:
        raise RuntimeError(("relight row frames", [r["frame"] for r in rows]))
    if len(rows) != 20:
        raise RuntimeError(("relight row count", len(rows)))
    after_td = C.torch_param_digest(CAP["pipeline"])
    after_dd = C.param_digest(CAP["pipeline"])
    if after_td != CAP["before_td"]:
        raise RuntimeError(("relight torch parameters changed during evaluation",
                            CAP["before_td"], after_td))
    if after_dd != CAP["before_dd"]:
        raise RuntimeError(("relight param digest changed during evaluation",
                            CAP["before_dd"], after_dd))
    CAP["cred"]["param_digest_after_eval"] = after_dd
    CAP["cred"]["torch_param_digest_after_eval"] = after_td
    if any(r["nerf_queries"] != 0 or r["gs_query_rays"] != 0 or
           r["gs_query_calls"] != 0 or r["gs_eval_calls"] != 0 for r in rows):
        raise RuntimeError("relight capture-light query count nonzero")
    official = json.loads(Path(official_path).read_text(encoding="utf8"))
    off_means = official["results"]
    mean_rows = {k: _rows_mean(rows, k) for k in ("psnr", "ssim", "lpips", "mape")}
    diffs = {k: float(mean_rows[k] - float(off_means[k])) for k in mean_rows}
    if any(abs(v) > 1e-4 for v in diffs.values()):
        raise RuntimeError(("official vs row mean mismatch", env, arm, diffs))
    export = {
        "arm": arm, "mode": env, "step": 2319,
        "checkpoint_sha256": lock["checkpoint"],
        "source_config_sha256": lock["config"],
        "reloaded": True, "training_updates": 0, "eval_use_mask": True,
        "emitter": env, "effective_spp": REL_EFFECTIVE_SPP,
        "mock_zero_rotation": True, "pre_mult_mask": False, "eval_mode": "all",
        "rows": rows,
    }
    C.dump(C.jsonify(export), root / "export" / env / f"{arm}.json")
    cred = CAP["cred"]
    cred["guard"] = G.summary()
    if not (cred["guard"]["installed"] and cred["guard"]["train_cache_disabled"]
            and cred["guard"]["blocked"] == []):
        raise RuntimeError(("guard state invalid", cred["guard"]))
    cred["process"] = {
        "rows": len(rows), "complete": True,
        "official_result_path": str(official_path),
        "official_result_sha256": C.sha256_file(official_path),
        "row_mean": mean_rows,
        "official_mean": {k: float(off_means[k]) for k in mean_rows},
        "row_minus_official_mean": diffs,
        "mean_fg_srgb_mae": _rows_mean(rows, "fg_srgb_mae"),
        "mean_hot_s": _rows_mean(rows, "hot_total_s"),
        "cold_start_s": cred["cold_start_s"],
        "setup_s": CAP["load_s"],
        "process_wall_s": float(time.time() - t_proc),
        "host_peak_rss_mib": C.peak_rss_mib(),
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    C.dump(C.jsonify(cred), root / "relight" / "credentials" /
           f"credentials_{env}_{arm}.json")
    print(f"[relight {root.name}/{arm}/{env}] DONE n={len(rows)} "
          f"psnr={mean_rows['psnr']:.6f} ssim={mean_rows['ssim']:.6f} "
          f"lpips={mean_rows['lpips']:.6f} fgmae={_rows_mean(rows,'fg_srgb_mae'):.6f} "
          f"official_diff={max(abs(v) for v in diffs.values()):.2e} "
          f"wall={time.time()-t_proc:.1f}s", flush=True)


def main():
    os.environ["PAIR_EVAL_SEED"] = "0"
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--arm", required=True, choices=["SU", "J", "N"])
    ap.add_argument("--env", required=True, choices=ENVS)
    args = ap.parse_args()
    run_one(args.root, args.arm, args.env)


if __name__ == "__main__":
    main()
