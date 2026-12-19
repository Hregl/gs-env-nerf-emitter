"""Shared §5.14 frozen-system loader, binding and route provenance helpers.

New code only for §5.14.  Does not modify default entry points, checkpoints,
light/material parameters, or the §5.13 sealed guard.  Import this module
before importing torch/mitsuba in each fresh per-arm process.
"""
from __future__ import annotations
import hashlib, json, os, sys, time
from pathlib import Path

ROOT = Path("D:/projPaperNew")
REPO = ROOT / "third_party" / "nerf-emitter-main"
RESULTS = ROOT / "results" / "head_generalization_514"
OUT_ROOT = REPO / "outputs" / "synthetic" / "head_paired_513"
REF = ROOT / "Head_5_14" / "reference513.json"
GUIDE = ROOT / "Head_5_14" / "RUN_5_14.md"
A_SHA = "83de9c91d70ed1a4590ae1653ea216425f1b790ce7e10b8c7c7cc1b42d2c9163"
J_KEY = "6b498afb5eaae0c8411f0a3b12bc5bad2449e9863ea86480a16dc44b82bc7887"
TEST = ["0009","0019","0029","0039","0049","0059","0069","0079","0089","0099",
        "0109","0119","0129","0139","0149","0159","0169","0179","0189","0198"]
GROUPS = {f: 90 * (i // 5) for i, f in enumerate(TEST)}
REL = [f"{i:04d}" for i in range(20)]
ENVS = ["lythwood", "ballroom", "cathedral_prerotate"]
ARMS = ["Nold", "N", "A", "J", "SF", "SU"]
NEURAL = {"Nold", "N"}
SEEDS = [0, 1000]
SPP = 256
SPP_BATCH = 64
REL_BASE_SPP = 128
REL_PRIMAL_SPP_MULT = 4
REL_EFFECTIVE_SPP = 512
DATA_ROOT = REPO / "data" / "instant-ngp" / "head_in_staircase_v2_rotated"
REL_ROOT = REPO / "data" / "instant-ngp" / "relight_evaluate"
XML_ROOT = REPO / "scenes" / "emitters"
TRAIN513_LOGS = ROOT / "results" / "head_paired_513" / "logs"
T_MODULE = time.time()


def _setup_env():
    os.chdir(str(REPO))
    sys.path[:] = [q for q in sys.path
                   if "Mitsuba3" not in q and not q.lower().startswith("f:\\mitsuba")
                   and "Falcor" not in q]
    for p in [str(ROOT), str(REPO),
              str(REPO / "differentiable-sdf-rendering/python"),
              str(ROOT / "tools"), str(ROOT / "experiments"),
              str(ROOT / "Head_5_9/Head_5_9"), str(ROOT / "Head_5_10"),
              str(ROOT / "Head_5_11"), str(ROOT / "Head_5_12"),
              str(ROOT / "Head_5_13"), str(ROOT / "Head_5_14")]:
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        import head_train513 as HT  # noqa: F401
        HT.scrub_env()
    except Exception:
        pass
    os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    for k, v in {
        "GS_FAST_QUERY": "1", "GS_FAST_MODE": "cuda_shell",
        "GS_FAST_BACKWARD": "cuda", "GS_MAX_DEPTH": "2",
        "GS_CANDIDATE_K": "64", "GS_QUERY_CHUNK": "8192",
        "GS_OP_FORWARD_CHUNK": "65536", "GS_OP_BACKWARD_CHUNK": "32768",
        "GS_DIR_VJP_CHUNK": "65536",
    }.items():
        os.environ[k] = v
    os.environ.pop("GS_ENV_CHECKPOINT", None)


_setup_env()

import numpy as np  # noqa: E402
import torch  # noqa: E402
import mitsuba as mi  # noqa: E402
mi.set_variant("cuda_ad_rgb")
import drjit as dr  # noqa: E402
import yaml  # noqa: E402
import head_train513 as HT  # noqa: E402
from head_train513 import sha256_file, write_json_atomic, peak_rss_mib  # noqa: E402


def jsonify(o):
    if isinstance(o, dict):
        return {str(k): jsonify(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonify(v) for v in o]
    if isinstance(o, (np.floating, float)):
        try:
            return float(o) if np.isfinite(float(o)) else None
        except Exception:
            return None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return jsonify(o.tolist())
    if isinstance(o, Path):
        return str(o)
    return o


def dump(obj, path):
    write_json_atomic(jsonify(obj), Path(path))


def load_reference():
    return json.loads(REF.read_text(encoding="utf-8"))


def lock_for(arm):
    return load_reference()["locks"][arm]


def arm_paths(arm):
    if arm == "Nold":
        base = REPO / "outputs" / "synthetic" / "head_staircase_v2" / "sdf-nerfacto" / "v3"
    else:
        base = OUT_ROOT / arm / "sdf-nerfacto" / "v1"
    return {"base": base, "config": base / "config.yml",
            "checkpoint": base / "nerfstudio_models" / "step-000002319.ckpt"}


def arm_paths_nold():
    base = REPO / "outputs" / "synthetic" / "head_staircase_v2" / "sdf-nerfacto" / "v3"
    return {"base": base, "config": base / "eval_config.yml",
            "checkpoint": base / "nerfstudio_models" / "step-000002319.ckpt"}


def load_arm_config(arm, mode, env=None):
    """Load the source config read-only and apply only §5.14 eval overrides."""
    if arm not in ARMS:
        raise ValueError(arm)
    if mode not in ("novel", "relight"):
        raise ValueError(mode)
    ap = arm_paths_nold() if arm == "Nold" else arm_paths(arm)
    src_path = ap["config"]
    exp_ckpt = ap["checkpoint"].resolve()
    if not src_path.exists() or not exp_ckpt.exists():
        raise RuntimeError(("missing source asset", arm, src_path, exp_ckpt))
    src_sha = sha256_file(src_path)
    ck_sha = sha256_file(exp_ckpt)
    lk = lock_for(arm)
    if src_sha != lk["config"]:
        raise RuntimeError((arm, "source config sha mismatch", src_sha, lk["config"]))
    if ck_sha != lk["checkpoint"]:
        raise RuntimeError((arm, "checkpoint sha mismatch", ck_sha, lk["checkpoint"]))
    cfg = yaml.load(src_path.read_text(encoding="utf8"), Loader=yaml.Loader)
    overrides = {}
    cfg.vis = "none"
    cfg.load_dir = src_path.parent / "nerfstudio_models"
    cfg.load_step = 2319
    overrides.update({"vis": "none", "load_dir": str(cfg.load_dir),
                      "load_step": 2319})
    # common eval-side guard / provenance settings, never saved back
    cfg.pipeline.model.eval_use_mask = True
    cfg.pipeline.datamanager.dataparser.load_mask = True
    cfg.pipeline.datamanager.eval_num_images_to_sample_from = 0
    cfg.pipeline.datamanager.eval_num_times_to_repeat_images = 0
    # Never eagerly load the training/capture image cache in an evaluation
    # process; the §5.14 whitelist permits only held-out/relight reads.
    cfg.pipeline.datamanager.train_num_images_to_sample_from = 0
    cfg.pipeline.datamanager.train_num_times_to_repeat_images = 0
    cfg.pipeline.override_eval_images_metrics = False
    cfg.pipeline.use_nerf_render = False
    cfg.pipeline.datamanager.use_test_rotations = False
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
    })
    if mode == "novel":
        cfg.pipeline.datamanager.dataparser.test_data = None
        cfg.pipeline.datamanager.dataparser.eval_mode = "fraction"
        cfg.pipeline.datamanager.mock_zero_rotation = False
        cfg.pipeline.datamanager.pre_mult_mask = False
        overrides.update({
            "pipeline.datamanager.dataparser.test_data": None,
            "pipeline.datamanager.dataparser.eval_mode": "fraction",
            "pipeline.datamanager.mock_zero_rotation": False,
            "pipeline.datamanager.pre_mult_mask": False,
        })
    else:
        if env not in ENVS:
            raise ValueError(env)
        test_root = REL_ROOT / f"head_in_{env}"
        xml_path = (XML_ROOT / env / "scene.xml").resolve()
        cfg.pipeline.datamanager.dataparser.test_data = test_root
        cfg.pipeline.datamanager.dataparser.eval_mode = "all"
        cfg.pipeline.datamanager.dataparser.load_mask = True
        cfg.pipeline.model.eval_use_mask = True
        cfg.pipeline.datamanager.mock_zero_rotation = True
        cfg.pipeline.datamanager.pre_mult_mask = False
        cfg.pipeline.emitter_xml_path = xml_path
        cfg.pipeline.env_map_path = None
        cfg.pipeline.gs_env_checkpoint = None   # explicit eval override: no GS capture light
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
            "pipeline.datamanager.dataparser.test_data": str(test_root),
            "pipeline.datamanager.dataparser.eval_mode": "all",
            "pipeline.datamanager.dataparser.load_mask": True,
            "pipeline.model.eval_use_mask": True,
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
            "pipeline.override_eval_images_metrics": False,
            "pipeline.use_nerf_render": False,
        })
    return {"cfg": cfg, "source_config_path": src_path,
            "source_config_sha256": src_sha,
            "expected_checkpoint_path": exp_ckpt,
            "checkpoint_sha256": ck_sha,
            "overrides": overrides, "mode": mode, "env": env}


NERF_COUNTER = {"calls": 0, "rays": 0}


def install_nerf_counter():
    from emitters.nerf import NeRFEmitter
    if getattr(NeRFEmitter.eval, "_head514_counted", False):
        return
    orig = NeRFEmitter.eval

    def counted(self, si, active=True):
        NERF_COUNTER["calls"] += 1
        try:
            NERF_COUNTER["rays"] += int(dr.width(si.p))
        except Exception:
            pass
        return orig(self, si, active)

    counted._head514_counted = True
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


def dir_stats(qc):
    if qc is None:
        return {"dir_calls": 0, "has_dir": False, "dir_key": None}
    return {"dir_calls": int(getattr(qc, "dir_calls", 0)),
            "has_dir": getattr(qc, "_dir", None) is not None,
            "dir_key": getattr(qc, "dir_key", None)}


def load_logs513(arm):
    start = json.loads((TRAIN513_LOGS / f"train_{arm}_start.json").read_text(encoding="utf8"))
    ckpts = json.loads((TRAIN513_LOGS / f"train_{arm}_checkpoints.json").read_text(encoding="utf8"))
    steps_path = TRAIN513_LOGS / f"train_{arm}_steps.jsonl"
    rows = []
    with open(steps_path, encoding="utf8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    mi_rows = [r for r in rows if 2000 <= int(r["step"]) <= 2319]
    if sorted(int(r["step"]) for r in mi_rows) != list(range(2000, 2320)):
        raise RuntimeError(f"unexpected MI update log for {arm}: {len(mi_rows)}")
    return start, ckpts, mi_rows


def object_summary(pipeline, ckpt_path):
    st = torch.load(str(ckpt_path), map_location="cpu")
    sp = st["pipeline"]
    out = {}
    for k in ("SamplingIntegrator.sdf.data",
              "diffuse-bsdf.reflectance.volume.data"):
        if k in sp:
            cp_arr = sp[k].detach().cpu().numpy()
            rec = {"checkpoint_shape": list(cp_arr.shape),
                   "checkpoint_sha256": hashlib.sha256(
                       np.ascontiguousarray(cp_arr).tobytes()).hexdigest()}
            loaded_arr = None
            try:
                params = pipeline.params if hasattr(pipeline, "params") else None
                if params is not None and k in params:
                    loaded_arr = np.array(params[k])
            except Exception:
                loaded_arr = None
            if loaded_arr is None:
                try:
                    loaded_arr = np.array(pipeline.opt[k])
                except Exception:
                    loaded_arr = None
            if loaded_arr is not None:
                rec["loaded_shape"] = list(loaded_arr.shape)
                rec["loaded_sha256"] = hashlib.sha256(
                    np.ascontiguousarray(loaded_arr).tobytes()).hexdigest()
                rec["max_abs_diff"] = float(np.max(np.abs(
                    loaded_arr.astype(np.float64) - cp_arr.astype(np.float64))))
                if not np.allclose(loaded_arr, cp_arr, atol=1e-6, rtol=1e-5):
                    raise RuntimeError(f"loaded object {k} differs from checkpoint")
            out[k] = rec
    del st
    return out


def param_digest(pipeline):
    """Compact digest of loaded model parameters (actual bound parameters)."""
    try:
        sd = pipeline.model.state_dict()
    except Exception:
        try:
            sd = pipeline.params
        except Exception:
            return {"available": False}
    h = hashlib.sha256()
    n = 0
    n_keys = 0
    for k in sorted(list(sd.keys())):
        try:
            v = sd[k]
            a = np.asarray(v.detach().cpu().numpy() if hasattr(v, "detach") else v)
        except Exception:
            continue
        if a.dtype == object:
            continue
        h.update(k.encode())
        h.update(str(a.shape).encode())
        h.update(str(a.dtype).encode())
        h.update(np.ascontiguousarray(a).tobytes())
        n += int(a.size)
        n_keys += 1
    return {"available": True, "n_keys": n_keys, "numel": n,
            "sha256": h.hexdigest()}


def verify_eval_dataset(pipeline, mode, env=None):
    dm = pipeline.datamanager
    ed = dm.eval_dataset
    edp = ed._dataparser_outputs
    files = [os.path.basename(str(x)) for x in edp.image_filenames]
    masks = ([os.path.basename(str(x)) for x in edp.mask_filenames]
             if edp.mask_filenames is not None else [])
    if mode == "novel":
        want_files = [f"{s}.exr" for s in TEST]
        want_masks = [f"{s}.png" for s in TEST]
        data_root = DATA_ROOT
        meta_path = DATA_ROOT / "transforms.json"
    else:
        want_files = [f"{s}.exr" for s in REL]
        want_masks = [f"{s}.png" for s in REL]
        data_root = REL_ROOT / f"head_in_{env}"
        meta_path = data_root / "transforms.json"
    if files != want_files:
        raise RuntimeError((mode, env, "eval image filenames", files, want_files))
    if masks != want_masks:
        raise RuntimeError((mode, env, "eval mask filenames", masks, want_masks))
    if len(ed.cameras) != len(want_files):
        raise RuntimeError("eval camera count mismatch")
    meta = json.loads(meta_path.read_text(encoding="utf8"))
    frames = meta["frames"]
    if len(frames) < len(want_files):
        raise RuntimeError("transforms frame count smaller than eval split")
    by_name = {os.path.basename(f["file_path"]): f for f in frames}
    for fn in want_files:
        if fn not in by_name:
            raise RuntimeError(("transforms missing eval file", fn))
    scale = float(dm.train_dataparser_outputs.dataparser_scale)
    w, h = int(ed.cameras.width[0]), int(ed.cameras.height[0])
    if (w, h) != (512, 512):
        raise RuntimeError(("eval resolution", w, h))
    cam = ed.cameras
    fx = float(cam.fx[0]); fy = float(cam.fy[0])
    cx = float(cam.cx[0]); cy = float(cam.cy[0])
    xfov = float(meta.get("x_fov", 0.0))
    exp_fx = 0.5 * w / np.tan(np.deg2rad(0.5 * xfov)) if xfov > 0 else None
    cams = cam.camera_to_worlds.detach().cpu().numpy()
    checks = []
    for i, (fn, mf) in enumerate(zip(files, masks)):
        fr = by_name[fn]
        tm = np.asarray(fr["transform_matrix"], dtype=np.float64)
        exp = tm[:3, :].copy()
        exp[:, 3] *= scale
        got = np.asarray(cams[i], dtype=np.float64)
        if got.shape == (4, 4):
            got = got[:3, :]
        maxdiff = float(np.max(np.abs(exp - got)))
        if maxdiff > 1e-5:
            raise RuntimeError(("camera pose mismatch", mode, env, fn, maxdiff))
        checks.append({"frame": os.path.splitext(fn)[0],
                       "image": str((data_root / "images" / fn).resolve()),
                       "mask": str((data_root / "masks" / mf).resolve()),
                       "pose_max_abs_diff": maxdiff,
                       "meta_rotation": fr.get("rotation")})
    if exp_fx is not None:
        if abs(fx - exp_fx) > 1e-4 or abs(fy - exp_fx) > 1e-4:
            raise RuntimeError(("camera focal mismatch", mode, env, fx, fy, exp_fx))
    rec = {
        "mode": mode, "env": env, "data_root": str(data_root),
        "transforms_path": str(meta_path),
        "transforms_sha256": sha256_file(meta_path),
        "image_filenames": files, "mask_filenames": masks,
        "width": w, "height": h, "fx": fx, "fy": fy, "cx": cx, "cy": cy,
        "x_fov_meta": xfov, "expected_fx_from_meta": exp_fx,
        "dataset_scale": scale, "camera_pose_checks": checks,
        "metadata_keys": sorted(list(edp.metadata.keys())),
    }
    if mode == "novel":
        rots = edp.metadata.get("rotations")
        if rots is None or len(rots) != 20:
            raise RuntimeError("missing eval rotations metadata")
        rot_recs = []
        for i, st in enumerate(TEST):
            want = GROUPS[st]
            got_rot = float(rots[i])
            meta_rot = float(by_name[st + ".exr"].get("rotation", float("nan")))
            if abs(got_rot - want) > 1e-6 or abs(meta_rot - want) > 1e-6:
                raise RuntimeError(("rotation group metadata mismatch", st, got_rot, meta_rot, want))
            rot_recs.append({"frame": st, "group": got_rot,
                             "transforms_rotation": meta_rot})
        rec["rotation_groups_verified"] = rot_recs
    else:
        if not bool(dm.config.mock_zero_rotation):
            raise RuntimeError("relight mock_zero_rotation not active")
        if sorted(list(edp.metadata.keys())):
            rec["unexpected_metadata_keys"] = sorted(list(edp.metadata.keys()))
    rec["cached_train_len"] = len(getattr(dm, "cached_train", []))
    if rec["cached_train_len"] != 0:
        raise RuntimeError("train image cache was not disabled")
    rec["eval_cache_all"] = bool(getattr(getattr(dm, "eval_image_dataloader", None),
                                        "cache_all_images", False))
    rec["eval_cache_batched"] = getattr(getattr(dm, "eval_image_dataloader", None),
                                        "cached_collated_batch", None) is not None
    if rec["eval_cache_all"] or rec["eval_cache_batched"]:
        raise RuntimeError("eval CacheDataloader cached data unexpectedly")
    return rec


def rotation_record_novel(pipeline, i, stem):
    """Resolve and verify the actual rotation lookup for eval local index i."""
    dm = pipeline.datamanager
    rot = pipeline.rotater
    ed = dm.eval_dataset
    rots = ed._dataparser_outputs.metadata["rotations"]
    val = float(rots[i])
    want = float(GROUPS[stem])
    if abs(val - want) > 1e-6:
        raise RuntimeError(("rotation value mismatch", stem, val, want))
    rid = int(rot.id_mapping[val])
    same = rot.same_rotations[rid].cpu().tolist()
    if not same:
        raise RuntimeError(("no train index for rotation", val))
    mapped = int(same[0])
    if int(rot.map_rotation_ids(mapped)) != rid:
        raise RuntimeError(("mapped train index has wrong rotation id", stem, mapped, rid))
    if abs(float(rot.unique_rotations[rid]) - val) > 1e-6:
        raise RuntimeError(("unique rotation value mismatch", val))
    code_mapped = int(pipeline._rot_index(ed.cameras, i)) if hasattr(pipeline, "_rot_index") else mapped
    if code_mapped != mapped:
        raise RuntimeError(("_rot_index disagrees", stem, code_mapped, mapped))
    transform = rot.get_mi_transform(rid)
    mat = np.asarray(transform.matrix, dtype=np.float64)
    return {
        "sensor_index": int(i), "frame": stem, "group": val,
        "rotation_value": val, "rotation_id": rid,
        "mapped_train_index": mapped,
        "train_same_rotation_count": len(same),
        "mapped_rotation_id": int(rot.map_rotation_ids(mapped)),
        "mapped_train_rotation_id": int(rot.rotation_ids[mapped]),
        "_rotation_matrix": mat,
    }


def expected_raw_sensor_matrix(eval_cameras, i, scene_scale, camera_optimizer):
    """Compute the pre-rotation Mitsuba sensor to_world via cached generator."""
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator
    gen = MitsubaSensorGenerator(eval_cameras.to("cuda"), scene_scale,
                                 camera_optimizer, filter_type="box")
    s = gen(int(i))
    p = mi.traverse(s)
    return np.asarray(p["to_world"].matrix, dtype=np.float64)


def sensor_to_world(sensor):
    p = mi.traverse(sensor)
    return np.asarray(p["to_world"].matrix, dtype=np.float64)


def env_to_world(pipeline):
    try:
        p = mi.traverse(pipeline.sdf_scene.environment())
        return np.asarray(p["to_world"].matrix, dtype=np.float64)
    except Exception:
        return None


def freeze_eval_state(pipeline):
    """Disable training-side gradients, optimizer steps and parameter writes.

    Evaluation only: model/pipeline set to eval, all torch parameters frozen
    (requires_grad=False), global autograd disabled, and any optimizer state
    detached from this process so no step/writeback can occur.  The loaded
    parameter values are never modified (checked by param_digest afterwards).
    """
    pipeline.eval()
    pipeline.model.eval()
    n_params = 0
    n_requiring_before = 0
    for p in pipeline.parameters():
        n_params += 1
        if p.requires_grad:
            n_requiring_before += 1
        p.requires_grad_(False)
    torch.set_grad_enabled(False)
    opt_attrs = {}
    for owner_name, owner in (("pipeline", pipeline), ("model", pipeline.model),
                              ("datamanager", getattr(pipeline, "datamanager", None))):
        if owner is None:
            continue
        for name in ("optimizers", "optimizer", "_optimizers"):
            if hasattr(owner, name):
                opt_attrs[f"{owner_name}.{name}"] = repr(type(getattr(owner, name)).__name__)
                try:
                    setattr(owner, name, None)
                except Exception:
                    pass
    dm = getattr(pipeline, "datamanager", None)
    cam_mode = None
    if dm is not None:
        try:
            cam_mode = str(dm.config.camera_optimizer.mode)
        except Exception:
            try:
                cam_mode = str(dm.config.pipeline.datamanager.camera_optimizer.mode)
            except Exception:
                cam_mode = None
    return {
        "torch_grad_enabled": bool(torch.is_grad_enabled()),
        "pipeline_training": bool(pipeline.training),
        "model_training": bool(pipeline.model.training),
        "n_parameters": int(n_params),
        "n_requiring_grad_before": int(n_requiring_before),
        "n_requiring_grad_after": int(sum(bool(p.requires_grad)
                                          for p in pipeline.parameters())),
        "camera_optimizer_mode": cam_mode,
        "optimizer_attrs_present": opt_attrs,
        "optimizers_detached": True,
    }


def torch_param_digest(pipeline):
    """Digest of actual torch parameters only (excludes buffers/optimizer state)."""
    h = hashlib.sha256(); n = 0; nk = 0
    for name, p in pipeline.named_parameters():
        a = np.asarray(p.detach().cpu().numpy())
        h.update(name.encode()); h.update(str(a.shape).encode())
        h.update(str(a.dtype).encode()); h.update(np.ascontiguousarray(a).tobytes())
        n += int(a.size); nk += 1
    return {"sha256": h.hexdigest(), "numel": n, "params": nk}


def load_arm(arm, mode, env=None, witness_dir=None, require_guard=True):
    """Fresh reload of one frozen arm with whitelist and actual binding checks."""
    import head_guard514 as G
    if require_guard:
        G.install(mode, env if mode == "relight" else None)
    if witness_dir is None:
        witness_dir = RESULTS / ("novel" if mode == "novel" else "relight") / "credentials"
    witness_dir = Path(witness_dir)
    witness_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    info = load_arm_config(arm, mode, env=env)
    cfg = info["cfg"]
    if mode == "novel":
        HT.register_boundary()
    install_nerf_counter()
    from nerfstudio.utils.eval_utils import eval_setup
    config, pipeline, ckpt_path, step = eval_setup(None, _config=cfg, test_mode="test")
    load_s = time.time() - t0
    ckpt_resolved = Path(ckpt_path).resolve()
    if int(step) != 2319:
        raise RuntimeError(("loaded step", step))
    if ckpt_resolved != info["expected_checkpoint_path"]:
        raise RuntimeError(("loaded checkpoint path mismatch", ckpt_resolved,
                            info["expected_checkpoint_path"]))
    ck_sha = sha256_file(ckpt_resolved)
    if ck_sha != info["checkpoint_sha256"]:
        raise RuntimeError(("loaded checkpoint sha mismatch", ck_sha))
    if sha256_file(info["source_config_path"]) != info["source_config_sha256"]:
        raise RuntimeError("source config changed during load")
    env_obj = pipeline.sdf_scene.environment()
    cred = {
        "arm": arm, "mode": mode, "env": env,
        "pid": os.getpid(), "python": sys.version.split()[0],
        "torch": torch.__version__, "mitsuba": mi.__version__,
        "drjit": dr.__version__, "cwd": os.getcwd(),
        "source_config_path": str(info["source_config_path"]),
        "source_config_sha256": info["source_config_sha256"],
        "checkpoint_path": str(ckpt_resolved),
        "checkpoint_sha256": ck_sha, "step": int(step),
        "load_s": float(load_s), "eval_overrides": info["overrides"],
        "config_load_dir_after": str(Path(config.load_dir).resolve()),
        "config_model_target": str(getattr(config.pipeline.model._target, "__name__",
                                           config.pipeline.model._target)),
        "model_class": pipeline.model.__class__.__name__,
        "env_class": type(env_obj).__name__,
        "guiding_class": pipeline.path_guiding.__class__.__name__,
        "guiding_type": str(config.pipeline.guiding_type),
        "emitter_xml_path": (None if config.pipeline.emitter_xml_path is None
                             else str(Path(config.pipeline.emitter_xml_path).resolve())),
        "gs_env_checkpoint_cfg": (None if config.pipeline.gs_env_checkpoint is None
                                  else str(config.pipeline.gs_env_checkpoint)),
        "override_eval_images_metrics": bool(config.pipeline.override_eval_images_metrics),
        "use_nerf_render": bool(config.pipeline.use_nerf_render),
        "param_digest": param_digest(pipeline),
    }
    qc = None
    if mode == "novel":
        witness_path = witness_dir / f"witness_{arm}.json"
        if arm == "Nold":
            if getattr(env_obj, "gs_env", None) is not None:
                raise RuntimeError("Nold unexpectedly has gs_env")
            op = getattr(env_obj, "nerf_emitter_op", None)
            if op is None or getattr(op, "keywords", {}).get("pipeline") is not pipeline:
                raise RuntimeError("Nold emitter op not bound to loaded v3 pipeline")
            cred["light_witness"] = {
                "arm": "Nold", "host": "native_nerf_emitter_old_v3",
                "gs_env": None, "light_sha256": None, "direction": None,
                "old_eval_config_note": "historical v3 eval_config used; original training config/log absent",
            }
            cred["query_path"] = {"kind": "native_nerf_emitter_old_v3",
                                  "emitter_op_bound_to_loaded_pipeline": True}
            cred["direction_model"] = None
            write_json_atomic(jsonify(cred["light_witness"]), witness_path)
        elif arm == "N":
            lrec, qc0 = HT.install_and_check_light(pipeline, "N", witness_path)
            if getattr(env_obj, "gs_env", None) is not None:
                raise RuntimeError("N must not attach a GS environment")
            op = getattr(env_obj, "nerf_emitter_op", None)
            if op is None or getattr(op, "keywords", {}).get("pipeline") is not pipeline:
                raise RuntimeError("N emitter op not bound to loaded N pipeline")
            cred["light_witness"] = lrec
            cred["query_path"] = {"kind": "native_nerf_emitter_new_N",
                                  "gs_env": None,
                                  "emitter_op_bound_to_loaded_pipeline": True}
            cred["direction_model"] = None
        else:
            lrec, qc = HT.install_and_check_light(pipeline, arm, witness_path)
            if getattr(env_obj, "gs_env", None) is None:
                raise RuntimeError(f"{arm} GS env not loaded")
            if qc is not None:
                gids = {}
                try:
                    gids["shell_global_count"] = int(len(qc.shell_global))
                    gids["shell_global_first_last"] = [int(qc.shell_global[0]),
                                                       int(qc.shell_global[-1])]
                    gids["near_global_ids"] = [int(x) for x in qc.near_global.cpu().tolist()]
                    gids["gmap_shape"] = list(qc.gmap.shape)
                    gids["gmap_sha256"] = hashlib.sha256(
                        np.ascontiguousarray(qc.gmap.cpu().numpy()).tobytes()).hexdigest()
                    if qc._dir is not None:
                        C = np.asarray(qc._dir["coef"].detach().cpu(), np.float64)
                        gids["direction_coef_shape"] = list(C.shape)
                        gids["direction_coef_sha256"] = hashlib.sha256(
                            np.ascontiguousarray(C).tobytes()).hexdigest()
                except Exception as exc:
                    gids["error"] = repr(exc)
                lrec["shell_global_ids"] = gids
                write_json_atomic(jsonify(lrec), witness_path)
            cred["light_witness"] = lrec
            cred["light_sha256"] = lrec.get("light_sha256")
            cred["direction_model"] = lrec.get("direction") if arm in ("J", "SF", "SU") else None
            qc_has_dir = bool(qc is not None and qc._dir is not None)
            cred["query_path"] = {
                "kind": "gs_env_cuda_shell" if arm == "A" else "gs_env_cuda_shell_direction",
                "gs_env_present": True, "has_dir": qc_has_dir,
                "dir_key": (qc.dir_key if qc is not None else None),
                "shell_cuda": getattr(getattr(env_obj, "gs_env", None), "_shell_cuda", None) is not None,
            }
            if arm in ("J", "SF", "SU") and (not qc_has_dir or qc.dir_key != J_KEY):
                raise RuntimeError(f"{arm} direction not correctly installed")
            if arm == "A" and qc_has_dir:
                raise RuntimeError("A must have no direction table")
        lrec = cred["light_witness"]
        lk = lock_for(arm)
        if lk["light"] is not None:
            if cred.get("light_sha256") != lk["light"] and lrec.get("light_sha256") != lk["light"]:
                raise RuntimeError(("light lock mismatch", arm, cred.get("light_sha256"),
                                    lrec.get("light_sha256"), lk["light"]))
        if lk["direction"] is not None:
            if cred.get("query_path", {}).get("dir_key") != lk["direction"]:
                raise RuntimeError(("direction lock mismatch", arm))
        if arm != "Nold":
            start, ckpts, mi_rows = load_logs513(arm)
            if start.get("config_sha256") != info["source_config_sha256"]:
                raise RuntimeError(f"{arm}: training start config hash != source config")
            ep = ckpts.get("2319")
            if ep is None or ep.get("checkpoint_sha256") != ck_sha:
                raise RuntimeError(f"{arm}: endpoint checkpoint hash != training log")
            u0 = Path(ckpt_resolved).parent / "step-000001999.ckpt"
            if u0.exists():
                u0_sha = sha256_file(u0)
                if start.get("u0_checkpoint_sha256") and u0_sha != start["u0_checkpoint_sha256"]:
                    raise RuntimeError(f"{arm}: u0 copy hash mismatch")
                cred["u0_sha256"] = u0_sha
            cred["train_513_provenance"] = {
                "start_config_sha256": start.get("config_sha256"),
                "endpoint_checkpoint_sha256": ep.get("checkpoint_sha256"),
                "n_mi_updates": len(mi_rows),
                "log_sha256": {
                    "start": sha256_file(TRAIN513_LOGS / f"train_{arm}_start.json"),
                    "checkpoints": sha256_file(TRAIN513_LOGS / f"train_{arm}_checkpoints.json"),
                    "steps": sha256_file(TRAIN513_LOGS / f"train_{arm}_steps.jsonl"),
                },
            }
    else:
        if getattr(env_obj, "gs_env", None) is not None:
            raise RuntimeError("relight loaded a GS capture light")
        if getattr(env_obj, "nerf_emitter_op", None) is not None:
            raise RuntimeError("relight loaded a NeRF capture light")
        if config.pipeline.gs_env_checkpoint is not None:
            raise RuntimeError("relight gs_env_checkpoint not cleared")
        xml = (XML_ROOT / env / "scene.xml").resolve()
        if str(Path(config.pipeline.emitter_xml_path).resolve()) != str(xml):
            raise RuntimeError("relight XML path override mismatch")
        if type(env_obj).__name__ in ("VonMisesFisherEmitter", "NeRFEmitter"):
            raise RuntimeError(("relight still has neural/vMF environment", type(env_obj).__name__))
        tex = {"lythwood": XML_ROOT / "lythwood/textures/lythwood.exr",
               "ballroom": XML_ROOT / "ballroom/textures/ballroom.hdr",
               "cathedral_prerotate": XML_ROOT / "cathedral_prerotate/textures/env.exr"}[env]
        cred["relight_env"] = {
            "env_class": type(env_obj).__name__,
            "xml_path": str(xml), "xml_sha256": sha256_file(xml),
            "texture_path": str(tex.resolve()), "texture_sha256": sha256_file(tex),
            "config_guiding_type": str(config.pipeline.guiding_type),
            "config_emitter_xml_path": str(config.pipeline.emitter_xml_path),
            "path_guiding_class": pipeline.path_guiding.__class__.__name__,
        }
        cred["light_witness"] = None
        cred["light_sha256"] = None
        cred["direction_model"] = None
        cred["query_path"] = {"kind": "official_xml_environment",
                              "env_class": type(env_obj).__name__,
                              "capture_light_gs_env": None,
                              "capture_light_nerf_op": None}
        if arm != "Nold":
            start, ckpts, mi_rows = load_logs513(arm)
            ep = ckpts.get("2319")
            if ep is None or ep.get("checkpoint_sha256") != ck_sha:
                raise RuntimeError(f"{arm}: relight endpoint checkpoint log mismatch")
            cred["train_513_provenance"] = {
                "endpoint_checkpoint_sha256": ep.get("checkpoint_sha256"),
                "n_mi_updates": len(mi_rows),
            }
    cred["object_summary"] = object_summary(pipeline, ckpt_resolved)
    before_digest = param_digest(pipeline)
    cred["freeze_state"] = freeze_eval_state(pipeline)
    cred["param_digest_before_eval"] = before_digest
    cred["torch_param_digest_before_eval"] = torch_param_digest(pipeline)
    try:
        pipeline.params.update()
    except Exception:
        pass
    cred["eval_dataset"] = verify_eval_dataset(pipeline, mode, env=env)
    cred["setup_total_s"] = float(time.time() - t0)
    cred["guard"] = G.summary()
    return {"arm": arm, "mode": mode, "env": env, "cfg": config, "source": info,
            "pipeline": pipeline, "dm": pipeline.datamanager,
            "scene": pipeline.sdf_scene, "env_obj": env_obj, "qc": qc,
            "rot": pipeline.rotater, "cred": cred,
            "checkpoint": ckpt_resolved, "checkpoint_sha": ck_sha,
            "step": int(step), "load_s": load_s}


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def clone_batch(batch):
    return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}


def fg_metrics(pred_rgb, obs_rgb, mask_bool):
    """§5.13 same-caliber foreground sRGB metrics on linear RGB arrays."""
    dd = srgb(np.asarray(pred_rgb, np.float32))[mask_bool] - srgb(np.asarray(obs_rgb, np.float32))[mask_bool]
    mse = float(np.mean(dd.astype(np.float64) ** 2))
    return {
        "fg_srgb_mae": float(np.mean(np.abs(dd))),
        "fg_srgb_psnr": float(10.0 * np.log10(1.0 / max(mse, 1e-12))),
    }
