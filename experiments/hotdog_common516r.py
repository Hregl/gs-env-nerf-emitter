"""§5.16R shared Hotdog adapters: paths, frozen plan, GS shell-mask/hit binding,
dataset verification and small provenance helpers.  New code only; old files
and Hotdog_5_16/* remain unchanged.
"""
from __future__ import annotations
import hashlib, json, os, sys, time
from pathlib import Path

ROOT = Path("D:/projPaperNew")
REPO = ROOT / "third_party" / "nerf-emitter-main"
VENDOR = REPO
DATA = REPO / "data" / "instant-ngp" / "hotdog-diffuse_in_bedroom_v2_rotated"
REL_ROOT = REPO / "data" / "instant-ngp" / "relight_evaluate"
XML_ROOT = REPO / "scenes" / "emitters"
R = ROOT / "results" / "hotdog_transfer_516r"
WORK = Path("E:/projPaperNew_516r_work")
GEOM_DIR = R / "geometry"
LIGHT_DIR = R / "lights"
TRAIN_ROOT = VENDOR / "outputs" / "synthetic" / "hotdog_transfer_516r"
CALIB_ROOT = TRAIN_ROOT / "calib"
GS_ROOT = TRAIN_ROOT / "gs"
HR_DIR = VENDOR / "outputs" / "synthetic" / "hotdog_transfer_516r" / "HR" / "hotdog-diffuse_bedroom_v2" / "sdf-nerfacto" / "v1"
C0 = 0.28209479177387814
WIDTH = 0.15
TEST = ["%04d" % v for v in range(9, 190, 10)] + ["0198"]
TRAIN = sorted(set("%04d" % i for i in range(200)) - set(TEST))
CALIB = "0002 0008 0014 0021 0027 0034 0040 0046 0052 0058 0064 0071 0077 0084 0090 0096 0102 0108 0114 0121 0127 0134 0140 0146 0152 0158 0164 0171 0177 0184 0190 0196".split()
ENVS = ["lythwood", "ballroom", "cathedral_prerotate"]
SEEDS = (123, 2027, 3407)
FIT_SEED = 42
GROUPS = {f: 90 * (i // 5) for i, f in enumerate(TEST)}
REL = [f"{i:04d}" for i in range(20)]
SPP = 256
SPP_BATCH = 64
REL_BASE_SPP = 128
REL_PRIMAL_SPP_MULT = 4
REL_EFFECTIVE_SPP = 512
A0_SHA = None  # filled after build; lock files carry actual hashes
J_SHA = None

_HERE = Path(__file__).resolve().parent
for _p in [str(ROOT), str(REPO),
           str(REPO / "differentiable-sdf-rendering/python"),
           str(ROOT / "tools"), str(ROOT / "experiments"),
           str(ROOT / "Head_5_9/Head_5_9"), str(ROOT / "Head_5_10"),
           str(ROOT / "Head_5_11"), str(ROOT / "Head_5_12"),
           str(ROOT / "Head_5_13"), str(ROOT / "Head_5_14"),
           str(ROOT / "Head_5_15"), str(ROOT / "Hotdog_5_16"),
           str(ROOT / "Hotdog_5_16R")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)


def need(ok, why):
    if not ok:
        raise ValueError(str(why))


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_arr(a):
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def dump(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf8", newline="\n") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    os.replace(tmp, str(path))


def read(p):
    with open(p, encoding="utf-8-sig") as f:
        return json.load(f)


def jsonify(o):
    import numpy as np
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
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return jsonify(o.tolist())
    if isinstance(o, Path):
        return str(o)
    return o


def now_utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def plan_and_sha():
    import revision516 as rv
    plan, ph = rv.verified(ROOT)
    return plan, ph


def scrub_env():
    """Same clean environment as Head §5.13 for GS training/eval."""
    for k in list(os.environ):
        if any(k.startswith(p) for p in ("GS_", "PAIR_", "SDF_", "ALB_", "MI_",
                                         "CALIB_", "LIGHT_", "SHELL_")):
            os.environ.pop(k, None)
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ.update({
        "GS_FAST_QUERY": "1", "GS_FAST_MODE": "cuda_shell",
        "GS_FAST_BACKWARD": "cuda", "GS_MAX_DEPTH": "2",
        "GS_CANDIDATE_K": "64", "GS_QUERY_CHUNK": "8192",
        "GS_OP_FORWARD_CHUNK": "65536", "GS_OP_BACKWARD_CHUNK": "32768",
        "GS_DIR_VJP_CHUNK": "65536",
    })


def setup_runtime(chdir=True):
    """Import-time environment for GS adapters (does not set cuda variant)."""
    if chdir:
        os.chdir(str(REPO))
    scrub_env()
    return None


def boundary_hotdog():
    """No-ellipse, keep-all boundary for the multi-lamp Hotdog geometry.

    The 14-double kernel boundary is supplied a 1e30 ellipse (keep always
    true for all scene coordinates); ShellCuda/FastEnv also carry an explicit
    keep_all flag for fallback code.  The shell exit index uses radius 1.5 and
    origin bound 0.6 with the explicit shell_mask given by geometry.
    """
    return {
        "cen": [0.0, 0.0, 0.0], "u": [0.0, 0.0, 1.0],
        "f1": [1.0, 0.0, 0.0], "f2": [0.0, 1.0, 0.0],
        "a": 1.0e30, "b": 1.0e30,
        "radius": 1.5, "origin_bound": 0.6, "keep_all": True,
    }


def register_hotdog_boundary():
    from gs_env import fast_query as fq
    B = boundary_hotdog()
    fq.set_boundary(B)
    return B


def load_geometry_meta():
    """Return the frozen geometry dictionary (numpy/torch-free metadata)."""
    import torch
    g = torch.load(str(GEOM_DIR / "geometry.pt"), map_location="cpu", weights_only=False)
    m = read(GEOM_DIR / "geometry_meta.json")
    return g, m


def geometry_hashes(geom_t, meta):
    """Canonical hashes for lights516.json (full 64-hex SHA256)."""
    import numpy as np
    def arr_a(x):
        return np.ascontiguousarray(np.asarray(x))
    h = hashlib.sha256()
    for k in ("centers", "scales", "quats", "opacities"):
        a = arr_a(geom_t[k].detach().cpu().numpy() if hasattr(geom_t[k], "detach")
                  else geom_t[k])
        h.update(k.encode()); h.update(str(a.shape).encode()); h.update(str(a.dtype).encode())
        h.update(a.tobytes())
    for k in ("global_to_grid", "grid_to_global"):
        a = arr_a(geom_t[k].detach().cpu().numpy() if hasattr(geom_t[k], "detach")
                  else geom_t[k]).astype(np.int64)
        h.update(k.encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    h.update(("axes" + str(arr_a(geom_t["axes"]).shape)).encode())
    h.update(np.ascontiguousarray(arr_a(geom_t["axes"]), dtype=np.float64).tobytes())
    h.update(str(float(meta["n_shell"])).encode()); h.update(str(float(meta["n_local"])).encode())
    h.update(str(float(meta["width"])).encode())
    geom_hash = h.hexdigest()
    # near_tensor: canonical near-row geometry + A0 near DC emission
    sh = np.asarray(geom_t.get("_a0_sh_near"), dtype=np.float64) if "_a0_sh_near" in geom_t else None
    return geom_hash


def near_tensor_hash(geom_t, light_ck):
    """Canonical hash of the near-row tensor set (geometry + near DC emission)."""
    import numpy as np
    import torch
    ns = int(geom_t["n_shell"])
    h = hashlib.sha256()
    cen = np.asarray(geom_t["centers"].detach().cpu().numpy() if torch.is_tensor(geom_t["centers"]) else geom_t["centers"])
    sca = np.asarray(geom_t["scales"].detach().cpu().numpy() if torch.is_tensor(geom_t["scales"]) else geom_t["scales"])
    opa = np.asarray(geom_t["opacities"].detach().cpu().numpy() if torch.is_tensor(geom_t["opacities"]) else geom_t["opacities"])
    for name, a in (("centers", cen[ns:]), ("scales", sca[ns:]), ("opacities", opa[ns:])):
        a = np.ascontiguousarray(a)
        h.update(name.encode()); h.update(str(a.shape).encode()); h.update(a.dtype.str.encode()); h.update(a.tobytes())
    sh = light_ck["sh"].detach().cpu().numpy() if torch.is_tensor(light_ck["sh"]) else np.asarray(light_ck["sh"])
    shn = np.ascontiguousarray(sh[ns:])
    h.update(b"sh_near"); h.update(str(shn.shape).encode()); h.update(shn.dtype.str.encode()); h.update(shn.tobytes())
    e = np.maximum(0.5 + C0 * sh[ns:, 0, :].astype(np.float64), 0.0)
    e = np.ascontiguousarray(e)
    h.update(b"e_near"); h.update(str(e.shape).encode()); h.update(e.tobytes())
    return h.hexdigest()


def geom_mask_tensor(geom_t, device):
    import torch
    ns = int(geom_t["n_shell"])
    N = int(geom_t["centers"].shape[0])
    m = torch.zeros(N, dtype=torch.bool)
    m[:ns] = True
    return m.to(device)


def install_gs_binding(pipeline, light_path, direction_path=None, expected_light_sha=None,
                       expected_dir_key=None, geom_t=None, strict=True):
    """Bind frozen light + optional direction to a freshly loaded pipeline.

    Verifies loaded tensors, explicit shell mask layout, keep-all boundary,
    e_s/e_n/bf.e witnesses, direction key/coefficients.  Returns qc and a record.
    """
    import numpy as np
    import torch
    from gs_env import fast_query as fq
    from gs_env.shell_cuda import get_shell
    if "GS_ENV_CHECKPOINT" in os.environ:
        raise RuntimeError("GS_ENV_CHECKPOINT must remain unset")
    light_path = Path(light_path)
    sha = sha256_file(light_path)
    if expected_light_sha is not None and sha != expected_light_sha:
        raise RuntimeError(("light sha mismatch", sha, expected_light_sha))
    if geom_t is None:
        geom_t, meta = load_geometry_meta()
    else:
        meta = geom_t.get("_meta", {}) if isinstance(geom_t, dict) else {}
    env_obj = pipeline.sdf_scene.environment()
    gs = getattr(env_obj, "gs_env", None)
    if gs is None:
        raise RuntimeError("pipeline does not have a GS environment")
    cfg_ck = getattr(pipeline.config.pipeline, "gs_env_checkpoint", None) if hasattr(pipeline.config, "pipeline") else getattr(pipeline.config, "gs_env_checkpoint", None)
    if cfg_ck is None:
        # some configs expose pipeline config directly
        try:
            cfg_ck = pipeline.config.gs_env_checkpoint
        except Exception:
            cfg_ck = None
    if strict and cfg_ck is not None:
        if Path(str(cfg_ck)).resolve() != light_path.resolve():
            raise RuntimeError(("pipeline gs_env_checkpoint mismatch", str(cfg_ck), str(light_path)))
    ck = torch.load(str(light_path), map_location="cpu", weights_only=False)
    need(all(k in ck for k in ("centers", "scales", "quats", "opacities", "sh")), "light keys")
    ns = int(geom_t["n_shell"]) if "n_shell" in geom_t else int(meta["n_shell"])
    N = int(ck["sh"].shape[0])
    need(ns > 0 and ns < N and N == 4608, ("geometry split", ns, N))
    sm = geom_mask_tensor(geom_t, gs.centers.device)
    gs._shell_mask = sm
    B = register_hotdog_boundary()
    qc = get_shell(gs, B, radius=1.5, origin_bound=0.6, shell_mask=sm)
    if qc.ix.shell_global.numel() != ns or qc.cen_n.shape[0] != N - ns:
        raise RuntimeError(("shell index split", qc.ix.shell_global.numel(), qc.cen_n.shape[0]))
    if not torch.equal(qc.ix.shell_global.long(), torch.arange(ns, device=gs.centers.device)):
        raise RuntimeError("shell_global order mismatch")
    if not torch.equal(qc.near_global.long(), torch.arange(ns, N, device=gs.centers.device)):
        raise RuntimeError("near_global order mismatch")
    if int(qc.near_min) != ns or int(qc.n_s) != ns:
        raise RuntimeError(("near_min/n_s", int(qc.near_min), int(qc.n_s), ns))
    # tensor identity against checkpoint / loaded GaussianEnv
    for k in ("centers", "scales", "quats", "opacities", "sh"):
        a = gs.__getattribute__(k).detach().cpu().numpy()
        b = ck[k].cpu().numpy()
        if a.shape != b.shape or not np.array_equal(a, b):
            raise RuntimeError(("loaded env tensor differs from light", k))
    sh = ck["sh"].detach().cpu().numpy() if torch.is_tensor(ck["sh"]) else np.asarray(ck["sh"])
    e_all = np.maximum(0.5 + C0 * sh[:, 0, :].astype(np.float64), 0.0)
    e_s = qc.e_s.detach().cpu().numpy().astype(np.float64)
    e_n = qc.e_n.detach().cpu().numpy().astype(np.float64)
    bfe = qc.bf.e.detach().cpu().numpy().astype(np.float64)
    exp_s = e_all[:ns]; exp_n = e_all[ns:]
    max_e_s = float(np.abs(e_s - exp_s).max()) if e_s.size else 0.0
    max_e_n = float(np.abs(e_n - exp_n).max()) if e_n.size else 0.0
    max_bfe = float(np.abs(bfe - e_all).max())
    if max_e_s > 1e-12 or max_e_n > 1e-12 or max_bfe > 1e-12:
        raise RuntimeError(("shell e witness mismatch", max_e_s, max_e_n, max_bfe))
    rec = {
        "light_path": str(light_path), "light_sha256": sha,
        "n_gaussians": int(N), "n_shell": int(ns), "n_local": int(N - ns),
        "boundary": B,
        "shell_global_identity": True, "near_global_identity": True,
        "near_min": int(qc.near_min), "n_s": int(qc.n_s),
        "e_s_maxabs": max_e_s, "e_n_maxabs": max_e_n, "bf_e_maxabs": max_bfe,
        "shell_tensor_sha256": _tensor_shell_witness(qc),
    }
    if direction_path is not None:
        info = install_direction(qc, direction_path, ns, expected_key=expected_dir_key)
        rec["direction"] = info
        rec["direction_key"] = info["key"]
    else:
        qc.clear_direction()
        rec["direction"] = None
        rec["direction_key"] = None
    rec["dir_token"] = str(qc.dir_token())
    return qc, rec


def _tensor_shell_witness(qc):
    import numpy as np
    import torch
    h = hashlib.sha256()
    for t in (qc.cen_s, qc.sig2_s, qc.opac_s, qc.e_s,
              qc.cen_n, qc.sig2_n, qc.opac_n, qc.e_n, qc.lists, qc.counts, qc.bnd):
        if torch.is_tensor(t):
            a = t.detach().cpu().numpy()
        else:
            a = np.asarray(t)
        h.update(np.ascontiguousarray(a.astype(np.float64)).tobytes())
    return h.hexdigest()


def direction_key(C, f1, f2, width):
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(np.asarray(C, np.float64)).tobytes() +
                          np.ascontiguousarray(np.asarray(f1, np.float64)).tobytes() +
                          np.ascontiguousarray(np.asarray(f2, np.float64)).tobytes() +
                          str(float(width)).encode()).hexdigest()


def install_direction(qc, direction_path, n_shell=None, expected_key=None):
    import numpy as np
    z = np.load(str(direction_path), allow_pickle=False)
    C = np.asarray(z["C"], np.float64)
    f1 = np.asarray(z["f1"], np.float64).reshape(3)
    f2 = np.asarray(z["f2"], np.float64).reshape(3)
    width = float(z["width"])
    if n_shell is None:
        n_shell = int(qc.n_s)
    n_local = int(qc.cen_n.shape[0])
    need(C.shape == (n_local, 4, 3) and np.isfinite(C).all() and np.min(C) >= 0,
         ("direction C shape/values", C.shape, n_local))
    need(int(qc.n_s) == int(n_shell), ("direction split", qc.n_s, n_shell))
    key = direction_key(C, f1, f2, width)
    if expected_key is not None and key != expected_key:
        raise RuntimeError(("direction key mismatch", key, expected_key))
    qc.set_direction(C, f1, f2, width, key=key)
    if qc.dir_key != key or qc._dir is None or qc._dir["key"] != key:
        raise RuntimeError("direction key not installed")
    if not np.array_equal(qc._dir["coef"].detach().cpu().numpy().astype(np.float64), C):
        raise RuntimeError("installed direction coefficient mismatch")
    axes = qc._dir["axes"].detach().cpu().numpy().astype(np.float64)
    if not np.array_equal(axes, np.concatenate([f1, f2])):
        raise RuntimeError("installed direction axes mismatch")
    if float(qc._dir["width"]) != width:
        raise RuntimeError("installed direction width mismatch")
    return {"path": str(direction_path), "sha256": sha256_file(direction_path),
            "key": key, "kind": str(z["kind"].item()) if np.ndim(z["kind"]) == 0 else str(z["kind"]),
            "width": width, "axes": np.concatenate([f1, f2]).tolist(),
            "coef_shape": list(C.shape), "n_shell": int(n_shell),
            "near_first": int(z["near_first"]) if "near_first" in z else None,
            "near_n": int(z["near_n"]) if "near_n" in z else None}


def load_train_pipeline(light_path, cfg_path, step=2319, direction_path=None,
                        expected_light_sha=None, expected_dir_key=None,
                        expected_cfg_sha=None, mode="novel", env=None,
                        witness_dir=None, guard=True):
    """Fresh Hotdog pipeline load used by evaluation (novel/relight).

    For GS arms light_path is the bound light; for HR/XML pass light_path=None
    and cfg/pipeline must have no GS environment.
    """
    import torch
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    setup_runtime()
    from nerfstudio.scripts import train as _train  # noqa: F401
    if mode in ("novel", "relight"):
        if guard:
            import hotdog_guard516r as G
            G.install(mode, env if mode == "relight" else None)
    register_hotdog_boundary()
    cfg_path = Path(cfg_path)
    if expected_cfg_sha is not None and sha256_file(cfg_path) != expected_cfg_sha:
        raise RuntimeError(("source config sha mismatch", sha256_file(cfg_path), expected_cfg_sha))
    import yaml
    cfg = yaml.load(cfg_path.read_text(encoding="utf8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = cfg_path.parent / "nerfstudio_models"
    cfg.load_step = int(step)
    cfg.pipeline.model.eval_use_mask = True
    cfg.pipeline.datamanager.dataparser.load_mask = True
    cfg.pipeline.datamanager.eval_num_images_to_sample_from = 0
    cfg.pipeline.datamanager.eval_num_times_to_repeat_images = 0
    cfg.pipeline.datamanager.train_num_images_to_sample_from = 0
    cfg.pipeline.datamanager.train_num_times_to_repeat_images = 0
    cfg.pipeline.override_eval_images_metrics = False
    cfg.pipeline.use_nerf_render = False
    cfg.pipeline.datamanager.use_test_rotations = False
    if mode == "relight":
        if env not in ENVS:
            raise ValueError(("env", env))
        test_root = REL_ROOT / f"hotdog-diffuse_in_{env}"
        xml_path = (XML_ROOT / env / "scene.xml").resolve()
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
    else:
        cfg.pipeline.datamanager.dataparser.test_data = None
        cfg.pipeline.datamanager.dataparser.eval_mode = "fraction"
        cfg.pipeline.datamanager.mock_zero_rotation = False
        cfg.pipeline.datamanager.pre_mult_mask = False
    from nerfstudio.utils.eval_utils import eval_setup
    config, pipeline, ckpt_path, step_loaded = eval_setup(None, _config=cfg, test_mode="test")
    if int(step_loaded) != int(step):
        raise RuntimeError(("loaded step", step_loaded, step))
    ckpt_path = Path(ckpt_path).resolve()
    expected_ckpt = cfg_path.parent / "nerfstudio_models" / f"step-{int(step):09d}.ckpt"
    if ckpt_path != expected_ckpt.resolve():
        raise RuntimeError(("checkpoint path mismatch", ckpt_path, expected_ckpt))
    cred = {
        "mode": mode, "env": env, "pid": os.getpid(),
        "python": sys.version.split()[0], "torch": torch.__version__,
        "cwd": os.getcwd(),
        "source_config_path": str(cfg_path),
        "source_config_sha256": sha256_file(cfg_path),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": sha256_file(ckpt_path), "step": int(step_loaded),
    }
    env_obj = pipeline.sdf_scene.environment()
    qc = None; lrec = None
    if light_path is not None:
        qc, lrec = install_gs_binding(pipeline, light_path, direction_path=direction_path,
                                      expected_light_sha=expected_light_sha,
                                      expected_dir_key=expected_dir_key)
    else:
        if getattr(env_obj, "gs_env", None) is not None:
            raise RuntimeError("no-GS load unexpectedly has gs_env")
        if mode == "relight" and getattr(env_obj, "nerf_emitter_op", None) is not None:
            raise RuntimeError("relight loaded a neural capture emitter")
    cred["light_witness"] = lrec
    cred["light_sha256"] = None if lrec is None else lrec["light_sha256"]
    cred["direction_model"] = None if lrec is None else lrec.get("direction")
    cred["query_path"] = {
        "has_gs_env": getattr(env_obj, "gs_env", None) is not None,
        "has_dir": bool(qc is not None and qc._dir is not None),
        "dir_key": None if qc is None else qc.dir_key,
    }
    return {"cfg": config, "pipeline": pipeline, "scene": pipeline.sdf_scene,
            "dm": pipeline.datamanager, "env_obj": env_obj, "qc": qc,
            "ckpt_path": ckpt_path, "step": int(step_loaded), "cred": cred}


def verify_eval_dataset(pipeline, mode, env=None):
    """Verify the actual Hotdog eval dataset (files, cameras, rotations, cache)."""
    import numpy as np
    dm = pipeline.datamanager
    ed = dm.eval_dataset
    edp = ed._dataparser_outputs
    files = [os.path.basename(str(x)) for x in edp.image_filenames]
    masks = ([os.path.basename(str(x)) for x in edp.mask_filenames]
             if edp.mask_filenames is not None else [])
    if mode == "novel":
        want_files = [f"{s}.exr" for s in TEST]
        want_masks = [f"{s}.png" for s in TEST]
        data_root = DATA
        meta_path = DATA / "transforms.json"
    else:
        want_files = [f"{s}.exr" for s in REL]
        want_masks = [f"{s}.png" for s in REL]
        data_root = REL_ROOT / f"hotdog-diffuse_in_{env}"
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
    import numpy as np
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


def torch_param_digest(pipeline):
    import numpy as np
    h = hashlib.sha256(); n = 0; nk = 0
    for name, p in pipeline.named_parameters():
        a = np.asarray(p.detach().cpu().numpy())
        h.update(name.encode()); h.update(str(a.shape).encode())
        h.update(str(a.dtype).encode()); h.update(np.ascontiguousarray(a).tobytes())
        n += int(a.size); nk += 1
    return {"sha256": h.hexdigest(), "numel": n, "params": nk}


def param_digest(pipeline):
    import numpy as np
    try:
        sd = pipeline.model.state_dict()
    except Exception:
        try:
            sd = pipeline.params
        except Exception:
            return {"available": False}
    h = hashlib.sha256(); n = 0; nk = 0
    for k in sorted(list(sd.keys())):
        try:
            v = sd[k]
            a = np.asarray(v.detach().cpu().numpy() if hasattr(v, "detach") else v)
        except Exception:
            continue
        if a.dtype == object:
            continue
        h.update(k.encode()); h.update(str(a.shape).encode()); h.update(str(a.dtype).encode())
        h.update(np.ascontiguousarray(a).tobytes())
        n += int(a.size); nk += 1
    return {"available": True, "n_keys": nk, "numel": n, "sha256": h.hexdigest()}


def freeze_eval_state(pipeline):
    import torch
    pipeline.eval(); pipeline.model.eval()
    n_params = 0; n_requiring_before = 0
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
        "n_requiring_grad_after": int(sum(bool(p.requires_grad) for p in pipeline.parameters())),
        "camera_optimizer_mode": cam_mode,
        "optimizer_attrs_present": opt_attrs,
        "optimizers_detached": True,
    }


def srgb(x):
    import numpy as np
    x = np.clip(x, 0, 1)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def clone_batch(batch):
    import torch
    return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}


def fg_metrics(pred_rgb, obs_rgb, mask_bool):
    import numpy as np
    dd = srgb(np.asarray(pred_rgb, np.float32))[mask_bool] - srgb(np.asarray(obs_rgb, np.float32))[mask_bool]
    mse = float(np.mean(dd.astype(np.float64) ** 2))
    return {
        "fg_srgb_mae": float(np.mean(np.abs(dd))),
        "fg_srgb_psnr": float(10.0 * np.log10(1.0 / max(mse, 1e-12))),
    }


def peak_rss_mib():
    import ctypes
    if os.name != "nt":
        return None
    try:
        class PMC(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = PMC(); pmc.cb = ctypes.sizeof(PMC)
        ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        h = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(h), ctypes.byref(pmc), ctypes.c_ulong(pmc.cb))
        return float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0)
    except Exception:
        return None


def write_json_atomic(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf8") as f:
        json.dump(jsonify(obj), f, indent=1, ensure_ascii=False, default=lambda o: str(o))
    os.replace(tmp, str(path))


def tensor_shell_witness(qc):
    return _tensor_shell_witness(qc)


def frame_index_map(dm):
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    return {f[:-4]: j for j, f in enumerate(files)}, files


def safe_hash_file(path):
    return sha256_file(path)
