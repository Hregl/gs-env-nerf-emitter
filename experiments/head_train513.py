"""§5.13 resumable single-GPU trainer wrapper for u0 pretrain and five arms.

Loads the vendored sdf-nerfacto protocol without touching historical outputs.
Records per-update camera/sensor/seed/LR, proposal builds, direction backend
counters, checkpoints, sidecars (Mitsuba Adam moments/EMA/RNG) and progress.
Official runs must use the default output root; copies may use --output-root.
"""
from __future__ import annotations

import argparse
import copy
import ctypes
import hashlib
import json
import os
import random
import shutil
import sys
import threading
import time
from pathlib import Path

ROOT = Path("D:/projPaperNew")
REPO = ROOT / "third_party" / "nerf-emitter-main"
OUT_ROOT = REPO / "outputs" / "synthetic" / "head_paired_513"
RESULTS = ROOT / "results" / "head_paired_513"
LOGS = RESULTS / "logs"
DATA = REPO / "data" / "instant-ngp" / "head_in_staircase_v2_rotated"

LIGHTS = {
    "A": ROOT / "results/head_capacity_55/lights/A.pt",
    "J": ROOT / "results/head_capacity_55/lights/A.pt",
    "SF": ROOT / "results/head_shared_512/lights/SF.pt",
    "SU": ROOT / "results/head_shared_512/lights/SU.pt",
}
LIGHT_SHA = {
    "A": "83de9c91d70ed1a4590ae1653ea216425f1b790ce7e10b8c7c7cc1b42d2c9163",
    "J": "83de9c91d70ed1a4590ae1653ea216425f1b790ce7e10b8c7c7cc1b42d2c9163",
    "SF": "51d35717bc905384d9e661c48c8cc97dd4c3709092a38a9737b1d60a15995199",
    "SU": "00423c3bb94296c191f088631cdd475549d7433b3a293b1ff67fc9596121360a",
}
J_NPZ = ROOT / "results/head_direction_59/lights/J.npz"
J_NPZ_SHA = "19ffadb6e0f650a074ca302b7349b99b26d60d5e7935dd9ebf27767040ab9ae7"
J_KEY = "6b498afb5eaae0c8411f0a3b12bc5bad2449e9863ea86480a16dc44b82bc7887"
ARMS = ["N", "SF", "SU", "J", "A"]
MILESTONE_U = {80: 2079, 160: 2159, 240: 2239, 320: 2319}
SEALED_STEMS = frozenset(["0009", "0019", "0029", "0039", "0049", "0059", "0069",
                          "0079", "0089", "0099", "0109", "0119", "0129", "0139",
                          "0149", "0159", "0169", "0179", "0189", "0198"])


def install_sealed_guard():
    """Raise if any dataset access resolves to a sealed view image/mask.

    The dataparser may build camera metadata for the 20 evaluation views;
    RGB/mask pixels are never allowed to be read in this round.  The training
    and evaluation launchers also set eval_num_images_to_sample_from=0 so the
    eval CacheDataloader never eagerly caches those images.
    """
    from pathlib import Path as _Path
    from nerfstudio.data.datasets.base_dataset import InputDataset
    if getattr(InputDataset, "_sealed_guard_513", False):
        return
    _stem = lambda f: _Path(str(f)).stem
    orig_get_data = InputDataset.get_data
    orig_get_numpy = InputDataset.get_numpy_image

    def guarded_get_data(self, image_idx):
        try:
            fn = self._dataparser_outputs.image_filenames[int(image_idx)]
            if _stem(fn) in SEALED_STEMS:
                raise RuntimeError(f"sealed view image access blocked: {fn}")
            mf = self._dataparser_outputs.mask_filenames
            if mf is not None and _stem(mf[int(image_idx)]) in SEALED_STEMS:
                raise RuntimeError(f"sealed view mask access blocked: {mf[int(image_idx)]}")
        except IndexError:
            pass
        return orig_get_data(self, image_idx)

    def guarded_get_numpy(self, image_idx):
        try:
            fn = self._dataparser_outputs.image_filenames[int(image_idx)]
            if _stem(fn) in SEALED_STEMS:
                raise RuntimeError(f"sealed view image access blocked: {fn}")
        except IndexError:
            pass
        return orig_get_numpy(self, image_idx)

    InputDataset.get_data = guarded_get_data
    InputDataset.get_numpy_image = guarded_get_numpy
    InputDataset._sealed_guard_513 = True


PREFIXES = ("GS_", "PAIR_", "SDF_", "ALB_", "MI_", "CALIB_", "LIGHT_", "SHELL_")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def peak_rss_mib():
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
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        h = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(h), ctypes.byref(pmc), ctypes.c_ulong(pmc.cb))
        return float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0)
    except Exception:
        return None


class PeakMeter(threading.Thread):
    def __init__(self, period=0.5):
        super().__init__(daemon=True)
        self.period = period
        self.peak = 0
        self._stop_evt = threading.Event()

    def run(self):
        while not self._stop_evt.is_set():
            try:
                out = os.popen("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits").read()
                v = int(out.strip().splitlines()[0])
                self.peak = max(self.peak, v)
            except Exception:
                pass
            self._stop_evt.wait(self.period)

    def stop(self):
        self._stop_evt.set()
        self.join(timeout=3)


def scrub_env():
    for k in list(os.environ):
        if any(k.startswith(p) for p in PREFIXES):
            os.environ.pop(k, None)
    os.environ["PYTHONUTF8"] = "1"
    os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["GS_FAST_QUERY"] = "1"
    os.environ["GS_FAST_MODE"] = "cuda_shell"
    os.environ["GS_FAST_BACKWARD"] = "cuda"
    os.environ["GS_MAX_DEPTH"] = "2"
    os.environ["GS_CANDIDATE_K"] = "64"
    os.environ["GS_QUERY_CHUNK"] = "8192"
    os.environ["GS_OP_FORWARD_CHUNK"] = "65536"
    os.environ["GS_OP_BACKWARD_CHUNK"] = "32768"
    os.environ["GS_DIR_VJP_CHUNK"] = "65536"


def install_numpy_direction_backend(qc):
    """Validation-only independent NumPy VJP backend on the actual ShellCuda.

    Mirrors ShellCuda.direction_vjp's cache/key/token/cfg validation, then calls
    direction513.reference per chunk on CPU without PyTorch autograd.
    """
    import importlib
    import numpy as np
    import torch
    direction513 = importlib.import_module("direction513")
    qc.direction_vjp_backend = "numpy_ref"

    def numpy_direction_vjp(o, d, grad_out, aux, cfg, expected_token=None):
        if qc._dir is None or qc.dir_key != qc._dir["key"]:
            raise RuntimeError("direction backwards called without a consistent direction table")
        need = ("ids", "valid", "keep")
        if not isinstance(aux, dict) or any(k not in aux for k in need):
            raise RuntimeError("direction backward requires decoded ids/valid/keep")
        n = int(o.shape[0])
        ids = aux["ids"]
        valid = aux["valid"]
        keep = aux["keep"]
        if ids.shape != (n, 2) or valid.shape != (n, 2) or keep.shape != (n,):
            raise ValueError(("direction aux shape", tuple(ids.shape),
                              tuple(valid.shape), tuple(keep.shape), n))
        if not torch.is_tensor(ids) or not torch.is_tensor(valid) or not torch.is_tensor(keep):
            raise TypeError("direction aux must be tensors")
        token = qc.dir_token()
        expected = expected_token if expected_token is not None else qc._last_dir_token
        if expected is None or token != expected:
            raise RuntimeError("direction/shell identity changed between forward and backward")
        cur_cfg = (float(cfg.alpha_clamp), float(cfg.transmittance_cutoff))
        if qc._last_dir_cfg != cur_cfg:
            raise RuntimeError(("direction cfg changed between forward and backward",
                                qc._last_dir_cfg, cur_cfg))
        chunk = int(os.environ.get("GS_DIR_VJP_CHUNK", "65536"))
        qc.dir_bwd_grad_abs += float(grad_out.abs().sum())
        qc.dir_bwd_grad_sq += float((grad_out * grad_out).sum())
        qc.dir_bwd_grad_n += int(grad_out.numel())
        C = qc._dir["coef"]
        axes = qc._dir["axes"].reshape(2, 3)
        ids_l = ids.long()
        valid_b = valid.bool()
        keep_b = keep.bool()
        # Host gathers once; indices are small relative to rays and chunk CPU reference.
        ids_cpu = ids_l.detach().cpu().numpy()
        valid_cpu = valid_b.detach().cpu().numpy()
        keep_cpu = keep_b.detach().cpu().numpy()
        near_cpu = ids_cpu >= qc.near_min
        C_cpu = C.detach().cpu().numpy().astype(np.float64)
        axes_cpu = axes.detach().cpu().numpy().astype(np.float64)
        E_cpu = qc.bf.e.detach().cpu().numpy().astype(np.float64)
        cen_cpu = qc.bf.centers.detach().cpu().numpy().astype(np.float64)
        sig_cpu = qc.bf.sigma2.detach().cpu().numpy().astype(np.float64)
        op_cpu = qc.bf.opac.detach().cpu().numpy().astype(np.float64)
        loc_cpu = np.clip(ids_cpu - int(qc.near_min), 0, C_cpu.shape[0] - 1)
        coeff_all = C_cpu[loc_cpu]
        dc_all = E_cpu[ids_cpu]
        cen_all = cen_cpu[ids_cpu]
        sig_all = sig_cpu[ids_cpu]
        op_all = op_cpu[ids_cpu]
        o_cpu = o.detach().cpu().numpy().astype(np.float64)
        d_cpu = d.detach().cpu().numpy().astype(np.float64)
        g_cpu = grad_out.detach().cpu().numpy().astype(np.float64)
        go = np.empty_like(o_cpu)
        gd = np.empty_like(d_cpu)
        width = float(qc._dir["width"])
        clamp = float(cfg.alpha_clamp)
        cut = float(cfg.transmittance_cutoff)
        for st in range(0, n, chunk):
            en = min(st + chunk, n)
            _, og_, dg_ = direction513.reference(
                o_cpu[st:en], d_cpu[st:en], g_cpu[st:en],
                cen_all[st:en], sig_all[st:en], op_all[st:en], dc_all[st:en],
                coeff_all[st:en], axes_cpu, width, valid_cpu[st:en],
                near_cpu[st:en], keep_cpu[st:en], clamp, cut)
            go[st:en] = og_
            gd[st:en] = dg_
        qc.dir_backward_calls += 1
        qc.dir_backward_rays += n
        return (torch.from_numpy(go).to(device=o.device, dtype=torch.float64),
                torch.from_numpy(gd).to(device=d.device, dtype=torch.float64))

    qc.direction_vjp = numpy_direction_vjp
    return qc


def write_json_atomic(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=lambda o: str(o))
    os.replace(tmp, path)


def schedule513():
    """Same deterministic 320x6 image-index schedule as plan513.json."""
    rng = random.Random(42)
    pool = list(range(180))
    out = []
    for _ in range(320):
        row = []
        for _i in range(6):
            if not pool:
                pool = list(range(180))
            row.append(pool.pop(rng.randrange(len(pool))))
        out.append(row)
    return out


def make_config(mode, arm, out_root):
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.configs.method_configs import method_configs
    from nerfstudio.data.dataparsers.instant_ngp_dataparser import InstantNGPDataParserConfig
    cfg = copy.deepcopy(method_configs["sdf-nerfacto"])
    name = "u0" if mode == "pretrain" else arm
    cfg.experiment_name = name
    cfg.output_dir = Path(out_root)
    cfg.timestamp = "v1"
    cfg.vis = "none"
    cfg.machine.num_devices = 1
    cfg.machine.num_machines = 1
    cfg.machine.machine_rank = 0
    cfg.machine.seed = 42
    cfg.machine.device_type = "cuda"
    cfg.max_num_iterations = 2320
    cfg.save_only_latest_checkpoint = False
    cfg.steps_per_save = 200
    cfg.steps_per_eval_batch = 100000
    cfg.steps_per_eval_image = 100000
    cfg.steps_per_eval_all_images = 100000
    cfg.pipeline.mi_opt_config_name = "diffuse-12-relativemaxl1-hqq"
    cfg.pipeline.takeover_step = 2000
    cfg.pipeline.load_mean_step = 2319
    cfg.pipeline.override_trainer_config = True
    cfg.pipeline.datamanager.dataparser = InstantNGPDataParserConfig(
        data=DATA, load_mask=True)
    # Sealed 20 frames stay closed: never eagerly cache the eval dataset.
    cfg.pipeline.datamanager.eval_num_images_to_sample_from = 0
    cfg.pipeline.datamanager.eval_num_times_to_repeat_images = 0
    cfg.pipeline.spp = None
    cfg.pipeline.spp_per_batch = 256
    cfg.pipeline.primal_spp_mult = None
    cfg.pipeline.no_update_nerf = False
    cfg.pipeline.gs_env_checkpoint = None
    if mode == "arm" and arm in LIGHTS:
        cfg.pipeline.no_update_nerf = True
        cfg.pipeline.gs_env_checkpoint = LIGHTS[arm]
    return cfg


def capture_sidecar(trainer, step, path, extra=None):
    import numpy as np
    import torch
    import drjit as dr
    import mitsuba as mi
    p = trainer.pipeline
    opt = p.opt
    opt_state = {}
    for k, pair in opt.state.items():
        m, v = pair
        opt_state[k] = (np.array(m), np.array(v))
    var_meta = {}
    for va in p.opt_config.variables:
        mean = None
        if getattr(va, "mean", None) is not None:
            mean = np.array(va.mean)
        var_meta[va.k] = {
            "mean": mean,
            "shape": [int(x) for x in np.array(va.shape).ravel()] if getattr(va, "shape", None) is not None else None,
            "regularizer_weight": float(getattr(va, "regularizer_weight", 0.0)),
            "initial_lr": float(getattr(va, "initial_lr", 0.0)),
        }
    gens = []
    try:
        gens = [g.get_state().detach().cpu().clone() for g in p.model.get_generators()]
    except Exception:
        gens = []
    payload = {
        "step": int(step),
        "py_random": random.getstate(),
        "np_random": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "opt_t": {k: int(v) for k, v in dict(opt.t).items()},
        "opt_lr": {k: float(v) for k, v in dict(opt.lr).items()},
        "opt_state": opt_state,
        "vars": var_meta,
        "gen_states": gens,
        "pipeline_seed": int(np.array(p.seed)),
        "extra": extra or {},
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return {"path": str(path), "bytes": os.path.getsize(path),
            "opt_state_keys": sorted(opt_state.keys()),
            "opt_lr": payload["opt_lr"], "opt_t": payload["opt_t"],
            "means": {k: (None if v["mean"] is None else list(v["mean"].shape))
                      for k, v in var_meta.items()},
            "gen_states": len(gens)}


def restore_sidecar(trainer, path):
    import numpy as np
    import torch
    import drjit as dr
    import mitsuba as mi
    payload = torch.load(str(path), map_location="cpu", weights_only=False)
    p = trainer.pipeline
    opt = p.opt
    opt.state.clear()
    for k, (m, v) in payload["opt_state"].items():
        opt.state[k] = (mi.TensorXf(m), mi.TensorXf(v))
    opt.t.clear()
    for k, v in payload["opt_t"].items():
        opt.t[k] = int(v)
    if payload.get("opt_lr"):
        opt.set_learning_rate({k: float(v) for k, v in payload["opt_lr"].items()})
    for va in p.opt_config.variables:
        rec = payload["vars"].get(va.k)
        if rec is None:
            continue
        if rec.get("mean") is not None:
            va.mean = dr.detach(mi.TensorXf(rec["mean"]), True)
        if rec.get("shape") is not None:
            va.shape = np.array(rec["shape"], dtype=np.int64)
        if "regularizer_weight" in rec:
            va.regularizer_weight = float(rec["regularizer_weight"])
        if "initial_lr" in rec:
            va.initial_lr = float(rec["initial_lr"])
    if payload.get("gen_states"):
        try:
            p.model.generator_states = [x.detach().cpu() for x in payload["gen_states"]]
        except Exception:
            pass
    if "pipeline_seed" in payload:
        try:
            p.seed = int(payload["pipeline_seed"])
        except Exception:
            pass
    random.setstate(payload["py_random"])
    np.random.set_state(payload["np_random"])
    torch.set_rng_state(payload["torch_cpu"])
    if payload.get("torch_cuda"):
        torch.cuda.set_rng_state_all(payload["torch_cuda"])
    return payload


def tensor_shell_witness(env, qc):
    import numpy as np
    import torch
    h = hashlib.sha256()
    for t in (qc.cen_s, qc.sig2_s, qc.opac_s, qc.e_s,
              qc.cen_n, qc.sig2_n, qc.opac_n, qc.e_n, qc.lists, qc.counts, qc.bnd):
        if torch.is_tensor(t):
            a = t.detach().cpu().numpy()
        elif isinstance(t, dict):
            vals = []
            for k in sorted(t):
                v = t[k]
                if torch.is_tensor(v):
                    v = v.detach().cpu().numpy()
                vals.append(np.asarray(v, dtype=np.float64))
            a = np.concatenate([np.ascontiguousarray(v).ravel() for v in vals])
        else:
            a = np.asarray(t)
        h.update(np.ascontiguousarray(a.astype(np.float64)).tobytes())
    return h.hexdigest()



def register_boundary():
    """Register the locked A/table57 ellipse boundary before any ShellCuda call."""
    import numpy as np
    import torch
    import head_dir59 as D59
    from gs_env import fast_query as fq
    el = D59.ellipse_from_A(str(LIGHTS["A"]))
    B = {"cen": torch.tensor(el["cen"], dtype=torch.float64),
         "u": torch.tensor(el["u"], dtype=torch.float64),
         "f1": torch.tensor(el["f1"], dtype=torch.float64),
         "f2": torch.tensor(el["f2"], dtype=torch.float64),
         "a": torch.tensor(float(el["a"]), dtype=torch.float64),
         "b": torch.tensor(float(el["b"]), dtype=torch.float64),
         "radius": 1.5, "origin_bound": 0.6}
    fq.set_boundary(B)
    return {"cen": el["cen"].tolist(), "u": el["u"].tolist(),
            "f1": el["f1"].tolist(), "f2": el["f2"].tolist(),
            "a": float(el["a"]), "b": float(el["b"])}

def install_and_check_light(pipeline, arm, witness_path):
    import numpy as np
    import torch
    import head_light59 as HL
    import head_dir59 as D59
    from gs_env.shell_cuda import get_shell
    from gs_env import fast_query as fq
    if "GS_ENV_CHECKPOINT" in os.environ:
        raise RuntimeError("GS_ENV_CHECKPOINT must be unset")
    rec = {"arm": arm, "env_gs_env_checkpoint": os.environ.get("GS_ENV_CHECKPOINT"),
           "config_gs_env_checkpoint": str(pipeline.config.gs_env_checkpoint),
           "boundary_source": "head_dir59.ellipse_from_A(A.pt)"}
    if arm == "N":
        if pipeline.config.gs_env_checkpoint is not None:
            raise RuntimeError("N must not load a GS checkpoint")
        rec["host"] = "native_nerf_emitter"
        write_json_atomic(rec, witness_path)
        return rec, None
    light = LIGHTS[arm]
    exp_sha = LIGHT_SHA[arm]
    actual_sha = sha256_file(light)
    if actual_sha != exp_sha:
        raise RuntimeError(f"{arm} light sha {actual_sha} != {exp_sha}")
    if os.path.abspath(str(pipeline.config.gs_env_checkpoint)) != os.path.abspath(str(light)):
        raise RuntimeError("pipeline gs_env_checkpoint mismatch")
    env = pipeline.sdf_scene.environment()
    gs = env.gs_env
    if gs is None:
        raise RuntimeError("GS checkpoint requested but env.gs_env is None")
    e0, ck = HL.light_e0(light)
    got_sh = np.array(gs.sh.detach().cpu(), dtype=np.float64)
    ck_sh = np.asarray(ck["sh"], dtype=np.float64)
    if got_sh.shape != ck_sh.shape or not np.array_equal(got_sh, ck_sh):
        raise RuntimeError("loaded GaussianEnv sh differs from light file")
    rec.update({"light_path": str(light), "light_sha256": actual_sha,
                "n_gaussians": int(len(gs)), "sh_shape": list(got_sh.shape)})
    qc = get_shell(gs, fq.BOUNDARY)
    rec["query_state_before"] = {"dir": None if qc._dir is None else qc.dir_key,
                                 "near_min": int(qc.near_min), "n_s": int(qc.n_s),
                                 "n_near": int(qc.cen_n.shape[0])}
    if arm in ("J", "SF", "SU"):
        if sha256_file(J_NPZ) != J_NPZ_SHA:
            raise RuntimeError("J.npz hash mismatch")
        info = D59.install_dir(env, J_NPZ)
        if info["kind"] != "J" or info["key"] != J_KEY:
            raise RuntimeError(("direction install", info))
        if qc.dir_key != J_KEY or qc._dir is None or qc._dir["key"] != J_KEY:
            raise RuntimeError("direction key not installed on ShellCuda")
        z = np.load(J_NPZ, allow_pickle=False)
        C = np.asarray(z["C"], dtype=np.float64)
        if not np.array_equal(np.array(qc._dir["coef"].detach().cpu()), C):
            raise RuntimeError("installed coefficient tensor mismatch")
        axes = np.asarray(qc._dir["axes"].detach().cpu(), dtype=np.float64)
        exp_axes = np.concatenate([np.asarray(z["f1"], np.float64),
                                   np.asarray(z["f2"], np.float64)])
        if not np.array_equal(axes, exp_axes):
            raise RuntimeError("installed axes mismatch")
        if abs(float(qc._dir["width"]) - float(z["width"])) > 0:
            raise RuntimeError("installed width mismatch")
        rec["direction"] = {"path": str(J_NPZ), "sha256": J_NPZ_SHA,
                            "key": J_KEY, "kind": info["kind"],
                            "width": float(qc._dir["width"]),
                            "axes": axes.tolist(),
                            "coef_shape": list(C.shape)}
    else:
        qc.clear_direction()
        rec["direction"] = None
    e_expected = np.clip(0.5 + HL.C0 * ck_sh[:, 0, :], 0.0, None)
    checks = {
        "e_s": bool(np.array_equal(np.array(qc.e_s.detach().cpu(), np.float64),
                                   e_expected[qc.shell_global.detach().cpu().numpy()])),
        "e_n": bool(np.array_equal(np.array(qc.e_n.detach().cpu(), np.float64),
                                   e_expected[qc.near_global.detach().cpu().numpy()])),
        "bf_e": bool(np.array_equal(np.array(qc.bf.e.detach().cpu(), np.float64), e_expected)),
        "near_global": [int(qc.near_min), int(qc.near_global[0]), int(qc.near_global[-1]),
                        int(len(qc.near_global))],
    }
    if not (checks["e_s"] and checks["e_n"] and checks["bf_e"]):
        raise RuntimeError(("shell e witness mismatch", checks))
    rec["shell_checks"] = checks
    rec["shell_tensor_sha256"] = tensor_shell_witness(env, qc)
    rec["dir_token_after"] = str(qc.dir_token())
    write_json_atomic(rec, witness_path)
    return rec, qc


def find_latest_ckpt(ckpt_dir):
    ck = sorted(Path(ckpt_dir).glob("step-*.ckpt"))
    if not ck:
        return None
    best = None
    for p in ck:
        try:
            st = int(p.stem.split("-")[-1])
        except Exception:
            continue
        if best is None or st > best[0]:
            best = (st, p)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pretrain", "arm"], required=True)
    ap.add_argument("--arm", choices=ARMS, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--output-root", default=str(OUT_ROOT))
    ap.add_argument("--results-root", default=str(RESULTS))
    ap.add_argument("--limit-updates", type=int, default=0,
                    help="smoke/copy only: stop and save after this many MI updates")
    ap.add_argument("--from-u0-step", type=int, default=1999)
    ap.add_argument("--dir-backend", choices=["deployed", "numpy_ref"], default="deployed",
                    help="validation copy only: use independent NumPy direction VJP backend")
    ap.add_argument("--detail-first-step", action="store_true",
                    help="validation copy only: capture first MI update loss/grad/params/stats")
    ap.add_argument("--detail-out", default=None)
    ap.add_argument("--detail-arrays-dir", default=None)
    ap.add_argument("--u0-source-dir", default=None,
                    help="validation copies only: read-only dir holding u0 ckpt+sidecar")
    args = ap.parse_args()
    if args.mode == "arm" and args.arm is None:
        raise SystemExit("--arm required for mode arm")
    if args.mode == "pretrain" and args.arm is not None:
        raise SystemExit("arm must be omitted in pretrain mode")

    os.chdir(str(REPO))
    scrub_env()
    for p in [str(REPO), str(REPO / "differentiable-sdf-rendering/python"),
              str(ROOT), str(ROOT / "tools"), str(ROOT / "experiments"),
              str(ROOT / "Head_5_9/Head_5_9"), str(ROOT / "Head_5_10"),
              str(ROOT / "Head_5_11"), str(ROOT / "Head_5_12"),
              str(ROOT / "Head_5_13")]:
        if p not in sys.path:
            sys.path.insert(0, p)

    import torch
    import numpy as np
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    torch.backends.cudnn.benchmark = True
    install_sealed_guard()

    out_root = Path(args.output_root)
    results_root = Path(args.results_root)
    logs_dir = results_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    name = "u0" if args.mode == "pretrain" else args.arm
    cfg = make_config(args.mode, args.arm, out_root)
    run_dir = cfg.get_base_dir()
    ckpt_dir = cfg.get_checkpoint_dir()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_config()

    # ---- checkpoint source / isolated u0 copy ----
    u0_ckpt_dir = (Path(args.u0_source_dir) if args.u0_source_dir
                   else out_root / "u0" / "sdf-nerfacto" / "v1" / "nerfstudio_models")
    load_dir = None
    load_step = None
    if args.mode == "pretrain":
        if args.resume:
            latest = find_latest_ckpt(ckpt_dir)
            if latest is not None:
                load_step, _ = latest
                load_dir = ckpt_dir
        if load_dir is None and args.from_u0_step != 1999:
            raise SystemExit("starting pretrain with explicit from step unsupported")
    else:
        if args.resume:
            latest = find_latest_ckpt(ckpt_dir)
            if latest is None:
                raise SystemExit("resume requested but no checkpoint")
            load_step, _ = latest
            load_dir = ckpt_dir
        else:
            # isolated per-arm copy of the shared read-only u0 checkpoint + sidecar
            src_ck = u0_ckpt_dir / f"step-{args.from_u0_step:09d}.ckpt"
            src_sc = u0_ckpt_dir / f"sidecar-{args.from_u0_step:09d}.pt"
            if not src_ck.exists() or not src_sc.exists():
                raise SystemExit(f"missing shared u0 checkpoint/sidecar: {src_ck} {src_sc}")
            dst_ck = ckpt_dir / src_ck.name
            dst_sc = ckpt_dir / src_sc.name
            if not dst_ck.exists():
                shutil.copy2(src_ck, dst_ck)
            if not dst_sc.exists():
                shutil.copy2(src_sc, dst_sc)
            if sha256_file(dst_ck) != sha256_file(src_ck):
                raise SystemExit("u0 copy checksum mismatch")
            load_dir = ckpt_dir
            load_step = int(args.from_u0_step)
    cfg.load_dir = Path(load_dir) if load_dir is not None else None
    cfg.load_step = load_step

    # ---- trainer setup (same entry as train.py train_loop) ----
    boundary_meta = register_boundary()
    random.seed(cfg.machine.seed)
    np.random.seed(cfg.machine.seed)
    torch.manual_seed(cfg.machine.seed)
    t_proc0 = time.time()
    peak = PeakMeter()
    peak.start()
    trainer = cfg.setup(local_rank=0, world_size=1)
    trainer.setup()
    loaded_step = int(trainer._start_step) - 1
    if load_step is not None and loaded_step != int(load_step):
        raise RuntimeError(("loaded step mismatch", loaded_step, load_step))

    # restore sidecar AFTER pipeline/optimizer load, before any training step
    if load_dir is not None:
        sc_path = ckpt_dir / f"sidecar-{loaded_step:09d}.pt"
        if not sc_path.exists():
            raise RuntimeError(f"missing sidecar {sc_path}")
        sc = restore_sidecar(trainer, sc_path)
    else:
        sc = None

    # verify deterministic schedule dataset length / data whitelist
    dm = trainer.pipeline.datamanager
    _eval_loader = getattr(dm, "eval_image_dataloader", None)
    if _eval_loader is not None:
        if (bool(getattr(_eval_loader, "cache_all_images", False))
                or int(getattr(_eval_loader, "num_images_to_sample_from", -1)) != 0
                or getattr(_eval_loader, "cached_collated_batch", None) is not None):
            raise RuntimeError("sealed-view guard failed: eval CacheDataloader cached data")
    n_train = len(dm.mi_train_dataset)
    if n_train != 180:
        raise RuntimeError(f"train whitelist size {n_train} != 180")
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    stems = [f[:-4] for f in files]
    sealed = ["0009", "0019", "0029", "0039", "0049", "0059", "0069", "0079", "0089",
              "0099", "0109", "0119", "0129", "0139", "0149", "0159", "0169", "0179",
              "0189", "0198"]
    if any(s in sealed for s in stems):
        raise RuntimeError("sealed frame present in training list")
    if len(set(stems)) != 180:
        raise RuntimeError("duplicate train stems")
    schedule = schedule513()

    # install/verify frozen light + direction BEFORE any GS query
    witness_path = logs_dir / f"train_{name}_config_witness.json"
    light_witness, qc = install_and_check_light(trainer.pipeline, name if args.mode == "arm" else "N",
                                                witness_path) if args.mode == "arm" else (
        {"host": "pretrain", "light": None}, None)
    # restore sidecar again? light install doesn't affect opt/RNG; keep loaded state.
    # For pretrain no sidecar has been restored yet when loaded_step=1999? it was; fine.

    # check direction/backend state for GS arms
    if args.mode == "arm" and args.arm in ("J", "SF", "SU"):
        if qc is None or qc._dir is None or qc.dir_key != J_KEY:
            raise RuntimeError("direction state not active for direction arm")
    if args.dir_backend == "numpy_ref":
        if qc is None or qc._dir is None:
            raise RuntimeError("numpy_ref backend requested for non-direction arm")
        install_numpy_direction_backend(qc)

    # common-start witness per arm (hash initial trainable object before any update)
    try:
        _opt = trainer.pipeline.opt
        _obj_start = {}
        for _k in ("SamplingIntegrator.sdf.data",
                   "diffuse-bsdf.reflectance.volume.data"):
            _a = np.array(_opt[_k])
            _obj_start[_k] = {
                "shape": list(_a.shape), "dtype": str(_a.dtype),
                "sha256": hashlib.sha256(np.ascontiguousarray(_a).tobytes()).hexdigest(),
                "mean": float(np.mean(_a)), "min": float(np.min(_a)),
                "max": float(np.max(_a)),
            }
        _start_rec = {
            "name": name, "mode": args.mode, "arm": args.arm,
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "loaded_step": loaded_step, "mi_step_1999": int(trainer.pipeline.mi_step(1999)),
            "lr": {k: float(v) for k, v in dict(_opt.lr).items()},
            "t": {str(k): int(v) for k, v in dict(getattr(_opt, "t", {})).items()},
            "params_sha256_start": _obj_start,
            "u0_checkpoint": str(u0_ckpt_dir / f"step-{args.from_u0_step:09d}.ckpt"),
            "u0_checkpoint_sha256": (None if args.mode == "pretrain"
                else sha256_file(ckpt_dir / f"step-{args.from_u0_step:09d}.ckpt")),
            "config_path": str(run_dir / "config.yml"),
            "config_sha256": sha256_file(run_dir / "config.yml"),
            "light_witness": light_witness,
            "dir_backend": args.dir_backend,
            "schedule_sha256": hashlib.sha256(
                json.dumps(schedule, separators=(",", ":")).encode()).hexdigest(),
            "sealed_guard": {
                "eval_num_images_to_sample_from": int(getattr(
                    trainer.pipeline.config.datamanager,
                    "eval_num_images_to_sample_from", -1)),
                "eval_dataloader_cached_batch": bool(
                    getattr(getattr(dm, "eval_image_dataloader", None),
                            "cached_collated_batch", None) is not None),
                "sealed_stems_count": len(SEALED_STEMS),
            },
            "schedule_first": schedule[0], "schedule_last": schedule[-1],
            "train_files": files,
        }
        if args.mode == "pretrain":
            # u0 starts from default sphere + reflectance; no sidecar exists
            _start_rec["lr"] = {k: float(v) for k, v in dict(_opt.lr).items()}
        write_json_atomic(_start_rec, logs_dir / f"train_{name}_start.json")
    except Exception as _exc:
        print(f"[{name}] start witness warning: {_exc!r}", flush=True)

    # ---- runtime hooks: schedule, proposal timing, progress, save policy ----
    sched_state = {"slot": 0, "meta": [], "step": 0}
    orig_next = dm.next_train_mitsuba

    def next_train_mitsuba(step, pose_optimizer=None):
        slot = int(sched_state["slot"])
        if slot >= 6:
            raise RuntimeError("more than 6 train_mitsuba calls in one step")
        if step < 2000 or step > 2319:
            raise RuntimeError(("scheduled MI call outside 2000..2319", step))
        idx = int(schedule[step - 2000][slot])
        sched_state["slot"] = slot + 1
        batch = dm.cached_train[idx]
        sensor = dm.mi_train_sensor_generator(idx)
        try:
            film_sz = [int(x) for x in sensor.film().size()]
        except Exception:
            film_sz = None
        try:
            crop_sz = [int(x) for x in sensor.film().crop_size()]
        except Exception:
            crop_sz = None
        try:
            seed_before = int(np.array(trainer.pipeline.seed))
        except Exception:
            seed_before = None
        p4 = int(trainer.pipeline.mi_config.primal_spp_mult)
        sched_state["meta"].append({
            "slot": slot, "image_idx": idx, "file": files[idx],
            "stem": stems[idx], "sensor_film_size": film_sz, "sensor_crop_size": crop_sz,
            "pipeline_seed_before": seed_before,
            "render_seed_base": None if seed_before is None else seed_before + idx * p4,
            "primal_spp_mult": p4,
            "spp": int(trainer.pipeline.mi_config.spp * p4),
            "spp_per_batch": int(trainer.pipeline.mi_config.spp),
        })
        return sensor, batch

    dm.next_train_mitsuba = next_train_mitsuba

    prop = {"count": 0, "seconds": 0.0, "by_step": []}
    if hasattr(trainer.pipeline, "build_emitter_proposal"):
        orig_build = trainer.pipeline.build_emitter_proposal

        def build_wrap(*a, **kw):
            t0 = time.time()
            out = orig_build(*a, **kw)
            dt = time.time() - t0
            prop["count"] += 1
            prop["seconds"] += dt
            prop["by_step"].append({"count": prop["count"], "step": int(sched_state.get("step", -1)),
                                    "seconds": float(dt)})
            return out
        trainer.pipeline.build_emitter_proposal = build_wrap

    # counters
    from emitters import gs_env_op as gsop_mod
    try:
        from gs_env.shell_cuda import get_shell
        from gs_env import fast_query as fq
    except Exception:
        pass

    def snap_gs_state():
        out = {"dir_stats": dict(gsop_mod.GS_DIR_STATS),
               "gs_shell_stats": dict(gsop_mod._GSHELL_STATS)}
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
                        "has_dir": se._dir is not None,
                        "dir_key": se.dir_key,
                    }
        except Exception as exc:
            out["snap_error"] = repr(exc)[:200]
        return out

    # save policy
    saved_steps = set()
    rolling_step = {"value": None}
    sidecar_records = {}
    t_first_mi = {"value": None}
    t_pretrain_start = time.time()
    t_arm_state = {"start": time.time()}
    step_times = {}

    orig_save = trainer.save_checkpoint

    def save_wrapper(step):
        step = int(step)
        if args.mode == "pretrain":
            if step != 1999:
                return
            if step in saved_steps:
                return
            orig_save(step)
            saved_steps.add(step)
            sc_info = capture_sidecar(trainer, step, ckpt_dir / f"sidecar-{step:09d}.pt",
                                      extra={"phase": "pretrain_u0"})
            sidecar_records[step] = sc_info
            ck = ckpt_dir / f"step-{step:09d}.ckpt"
            u0_meta = {
                "step": step, "checkpoint": str(ck), "checkpoint_sha256": sha256_file(ck),
                "checkpoint_bytes": ck.stat().st_size,
                "sidecar": sc_info,
                "pretrain_wall_s": time.time() - t_pretrain_start,
                "gpu_peak_mib": int(peak.peak),
                "host_peak_rss_mib": peak_rss_mib(),
                "witness": light_witness,
                "config_path": str(run_dir / "config.yml"),
                "config_sha256": sha256_file(run_dir / "config.yml"),
            }
            write_json_atomic(u0_meta, results_root / "u0_witness.json")
            print(f"[pretrain] saved u0 step {step} sha {u0_meta['checkpoint_sha256']} "
                  f"wall {u0_meta['pretrain_wall_s']:.1f}s", flush=True)
            raise StopTrain("pretrain_done")
        # arm save policy
        if step < 2000:
            return
        u = step - 2000 + 1
        if u % 40 != 0:
            return
        if step in saved_steps:
            return
        orig_save(step)
        saved_steps.add(step)
        sc_info = None
        if u < 320:
            sc_info = capture_sidecar(trainer, step, ckpt_dir / f"sidecar-{step:09d}.pt",
                                      extra={"phase": "arm", "arm": args.arm,
                                             "u": u, "mi_step": step - 2000})
            sidecar_records[step] = sc_info
        ck = ckpt_dir / f"step-{step:09d}.ckpt"
        rec = {"step": step, "u": u, "mi_step": step - 2000,
               "checkpoint": str(ck), "checkpoint_sha256": sha256_file(ck),
               "sidecar": None if sc_info is None else sc_info["path"],
               "sidecar_bytes": None if sc_info is None else sc_info["bytes"],
               "wall_since_arm_start_s": time.time() - t_arm_state["start"],
               "gpu_peak_mib": int(peak.peak)}
        update_json = logs_dir / f"train_{args.arm}_checkpoints.json"
        existing = {}
        if update_json.exists():
            try:
                existing = json.load(open(update_json, encoding="utf8"))
            except Exception:
                existing = {}
        existing[str(step)] = rec
        write_json_atomic(existing, update_json)
        keep_steps = {MILESTONE_U[k] for k in MILESTONE_U}
        is_milestone = u in MILESTONE_U
        if not is_milestone:
            rolling_step["value"] = step
        else:
            rolling_step["value"] = None
        # only keep u0, the four milestones and the latest rolling checkpoint/sidecar
        keep_now = {1999} | keep_steps
        if rolling_step["value"] is not None:
            keep_now.add(rolling_step["value"])
        for p in list(ckpt_dir.glob("step-*.ckpt")) + list(ckpt_dir.glob("sidecar-*.pt")):
            try:
                st = int(p.stem.split("-")[-1])
            except Exception:
                continue
            if st in keep_now:
                continue
            try:
                p.unlink()
            except Exception:
                pass
            if p.suffix == ".ckpt":
                existing.pop(str(st), None)
        write_json_atomic(existing, update_json)
        print(f"[{args.arm}] saved step {step} u={u} sha {rec['checkpoint_sha256'][:12]} "
              f"wall_since_start {rec['wall_since_arm_start_s']:.1f}s", flush=True)

    trainer.save_checkpoint = save_wrapper

    # ---- validation-copy first-update capture (never changes math) ----
    detail = {"enabled": bool(args.mode == "arm" and args.detail_first_step),
              "step": 2000, "loss": None, "metrics": None, "record": None,
              "arrays_dir": Path(args.detail_arrays_dir) if args.detail_arrays_dir else None}
    if detail["enabled"] and detail["arrays_dir"] is not None:
        detail["arrays_dir"].mkdir(parents=True, exist_ok=True)
    orig_pgld = trainer.pipeline.get_train_loss_dict

    def pgld_wrap(step, model_output_dir=None):
        out = orig_pgld(step=step, model_output_dir=model_output_dir)
        if detail["enabled"] and int(step) == detail["step"]:
            try:
                ld = out[1]
                scal = {}
                for k, v in dict(ld).items():
                    try:
                        if torch.is_tensor(v):
                            scal[str(k)] = float(v.detach().double().cpu())
                        else:
                            scal[str(k)] = float(v)
                    except Exception:
                        scal[str(k)] = str(type(v))
                detail["loss"] = scal
                # Only lightweight scalar metrics (never retain tensors)
                md = {}
                try:
                    for k, v in dict(out[2]).items():
                        if torch.is_tensor(v):
                            md[str(k)] = float(v.detach().double().cpu())
                        elif isinstance(v, (int, float)):
                            md[str(k)] = float(v)
                except Exception:
                    pass
                detail["metrics"] = md
            except Exception as exc:
                detail["loss_error"] = repr(exc)
        return out

    trainer.pipeline.get_train_loss_dict = pgld_wrap

    orig_mi_opt = trainer.pipeline.mi_opt_step

    def _np_sha(a):
        return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

    def _arr_stats(a, ref=None):
        af = np.asarray(a, np.float64)
        out = {"shape": list(af.shape), "dtype": str(np.asarray(a).dtype),
               "finite": bool(np.isfinite(af).all()),
               "abs_sum": float(np.abs(af).sum()),
               "sum": float(af.sum()),
               "l2": float(np.sqrt(np.sum(af * af))),
               "max_abs": float(np.max(np.abs(af))) if af.size else 0.0,
               "mean": float(af.mean()) if af.size else 0.0,
               "nonzero_frac": float((af != 0).mean()) if af.size else 0.0}
        if ref is not None:
            r = np.asarray(ref, np.float64)
            d = af - r
            out.update({"delta_sha256": _np_sha(d),
                        "delta_abs_sum": float(np.abs(d).sum()),
                        "delta_l2": float(np.sqrt(np.sum(d * d))),
                        "delta_max_abs": float(np.max(np.abs(d))) if d.size else 0.0,
                        "delta_mean": float(d.mean()) if d.size else 0.0,
                        "delta_nonzero_frac": float((d != 0).mean()) if d.size else 0.0,
                        "delta_rel_l1": float(np.abs(d).sum() / max(np.abs(r).sum(), 1e-30)),
                        "delta_rel_l2": float(np.sqrt(np.sum(d * d)) /
                                              max(np.sqrt(np.sum(r * r)), 1e-30))})
        return out

    def mi_opt_wrap(step):
        cap = detail["enabled"] and int(step) == detail["step"]
        if not cap:
            return orig_mi_opt(step)
        import drjit as dr
        opt = trainer.pipeline.opt
        keys = ["SamplingIntegrator.sdf.data",
                "diffuse-bsdf.reflectance.volume.data"]
        t0 = time.time()
        lr_before = {k: float(v) for k, v in dict(opt.lr).items()}
        opt_t_before = {str(k): int(v) for k, v in dict(getattr(opt, "t", {})).items()}
        shell_before = snap_gs_state()
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
        before = {}
        grads_raw = {}
        grads_unclamped = {}
        for k in keys:
            if k in opt:
                before[k] = np.array(opt[k])
                try:
                    g = np.array(dr.grad(opt[k]))
                    grads_raw[k] = g
                except Exception as exc:
                    detail.setdefault("grad_errors", {})[k] = repr(exc)
        # verify diagnostic reads are non-mutating: before arrays still hash same
        before_after_read = {k: _np_sha(np.array(opt[k])) for k in keys if k in opt}
        res = orig_mi_opt(step)
        after = {k: np.array(opt[k]) for k in keys if k in opt}
        lr_after = {k: float(v) for k, v in dict(opt.lr).items()}
        opt_t_after = {str(k): int(v) for k, v in dict(getattr(opt, "t", {})).items()}
        shell_after = snap_gs_state()
        rec = {
            "step": int(step), "u": int(step) - 1999,
            "mi_step": int(trainer.pipeline.mi_step(step)),
            "mi_step_1999": int(trainer.pipeline.mi_step(1999)),
            "wall_s": float(time.time() - t0),
            "loss": detail["loss"], "metrics": detail["metrics"],
            "lr_before": lr_before, "lr_after": lr_after,
            "opt_t_before": opt_t_before, "opt_t_after": opt_t_after,
            "shell_before": shell_before, "shell_after": shell_after,
            "torch_peak_alloc_mib": float(torch.cuda.max_memory_allocated() / 1048576.0),
            "torch_current_alloc_mib": float(torch.cuda.memory_allocated() / 1048576.0),
            "process_peak_mib": int(peak.peak),
            "params": {},
            "arrays_saved": {},
        }
        if "grad_errors" in detail:
            rec["grad_errors"] = detail["grad_errors"]
        for k in keys:
            if k not in before:
                continue
            bsha = _np_sha(before[k])
            rec["params"][k] = {
                "before": _arr_stats(before[k]),
                "after": _arr_stats(after[k]),
                "delta": _arr_stats(after[k], before[k]),
                "before_sha256": bsha,
                "after_sha256": _np_sha(after[k]),
                "read_nomutate_sha_match": bsha == before_after_read[k],
            }
            if k in grads_raw:
                rec["params"][k]["raw_grad"] = _arr_stats(grads_raw[k])
                rec["params"][k]["raw_grad_sha256"] = _np_sha(grads_raw[k])
            if detail["arrays_dir"] is not None:
                tag = "sdf" if k.endswith("sdf.data") else "albedo"
                ad = detail["arrays_dir"]
                paths = {}
                for nm, arr in (("before", before[k]), ("after", after[k]),
                                ("delta", after[k] - before[k])):
                    pth = ad / f"{tag}_{nm}.npy"
                    np.save(str(pth), arr)
                    paths[nm] = {"path": str(pth), "bytes": int(pth.stat().st_size)}
                if k in grads_raw:
                    pth = ad / f"{tag}_raw_grad.npy"
                    np.save(str(pth), grads_raw[k])
                    paths["raw_grad"] = {"path": str(pth), "bytes": int(pth.stat().st_size)}
                rec["arrays_saved"][k] = paths
        detail["record"] = rec
        if args.detail_out:
            outp = Path(args.detail_out)
            write_json_atomic(rec, outp)
        return res

    trainer.pipeline.mi_opt_step = mi_opt_wrap

    progress_path = logs_dir / f"progress_{name}.json"
    stepjsonl = logs_dir / f"train_{name}_steps.jsonl"

    def write_progress(extra):
        rec = {"name": name, "mode": args.mode, "arm": args.arm,
               "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "elapsed_s": time.time() - t_proc0,
               "loaded_step": loaded_step, "saved_steps": sorted(saved_steps),
               "rolling_step": rolling_step["value"],
               "proposal": {"count": prop["count"], "seconds": prop["seconds"]},
               "gs": snap_gs_state(),
               "gpu_peak_mib": int(peak.peak),
               "host_peak_rss_mib": peak_rss_mib(),
               "run_dir": str(run_dir), "checkpoint_dir": str(ckpt_dir),
               "config_path": str(run_dir / "config.yml"),
               "light_witness": light_witness,
               **extra}
        write_json_atomic(rec, progress_path)

    orig_ti = trainer.train_iteration

    def ti_wrapper(step):
        sched_state["slot"] = 0
        sched_state["meta"] = []
        sched_state["step"] = int(step)
        t0 = time.time()
        pre = snap_gs_state()
        lr_before = {}
        try:
            lr_before = {k: float(v) for k, v in dict(trainer.pipeline.opt.lr).items()}
        except Exception:
            pass
        if args.mode == "arm" and step >= 2000:
            t_first_mi["value"] = t_first_mi["value"] or t0
            if step == 2000:
                t_arm_state["start"] = t0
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
               "wall_s": dt, "images": meta, "lr_before": lr_before, "lr_after": lr_after,
               "gs_dir_stats": post.get("dir_stats"), "gs_shell": post.get("shell"),
               "gs_diff": {"dir_backward_calls": int(post.get("shell", {}).get("dir_backward_calls", 0)) - int(pre.get("shell", {}).get("dir_backward_calls", 0)),
                           "dir_backward_rays": int(post.get("shell", {}).get("dir_backward_rays", 0)) - int(pre.get("shell", {}).get("dir_backward_rays", 0)),
                           "dir_forward_rays": int(post.get("shell", {}).get("dir_forward_rays", 0)) - int(pre.get("shell", {}).get("dir_forward_rays", 0)),
                           "fallback_rays": int(post.get("shell", {}).get("fallback_rays", 0)) - int(pre.get("shell", {}).get("fallback_rays", 0))},
               "proposal_count": prop["count"], "gpu_peak_mib": int(peak.peak)}
        step_times[step] = dt
        with open(stepjsonl, "a", encoding="utf8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False, default=lambda o: str(o)) + "\n")
        if args.mode == "arm":
            u = step - 1999
            if u % 20 == 0 or args.limit_updates and u >= args.limit_updates:
                write_progress({"last_step": int(step), "mi_step": int(step) - 2000, "u": int(u),
                                "last_step_wall_s": dt,
                                "mean_step_wall_s": float(np.mean([step_times[k] for k in step_times if k >= 2000])),
                                "phase": "mi"})
                print(f"[{args.arm}] progress step={step} u={u} wall={dt:.2f}s "
                      f"total={(time.time()-t_proc0)/60:.1f}m peak={int(peak.peak)}MiB "
                      f"prop={prop['count']} dirbwd={post.get('shell', {}).get('dir_backward_calls', 0)}", flush=True)
            if detail["enabled"] and int(step) == detail["step"] and detail.get("record") is not None:
                def _delta_num(a, b):
                    if isinstance(a, dict) and isinstance(b, dict):
                        return {k: _delta_num(a.get(k), b.get(k)) for k in sorted(set(a) | set(b))}
                    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                        return b - a
                    return {"pre": a, "post": b}

                def _sel(st):
                    sh = st.get("shell", {}) if isinstance(st, dict) else {}
                    return {
                        "dir_stats": dict(st.get("dir_stats", {})) if isinstance(st, dict) else {},
                        "gs_shell_stats": dict(st.get("gs_shell_stats", {})) if isinstance(st, dict) else {},
                        "shell": {k: sh.get(k) for k in (
                            "n_calls", "n_fallback_calls", "fallback_rays", "dir_calls",
                            "dir_forward_rays", "dir_fallback_rays", "dir_backward_calls",
                            "dir_backward_rays", "dir_bwd_grad_abs", "dir_bwd_grad_sq",
                            "dir_bwd_grad_n")},
                    }
                drec = detail["record"]
                drec["step_wall_s"] = float(dt)
                drec["step_start_state"] = _sel(pre)
                drec["step_end_state"] = _sel(post)
                drec["step_deltas"] = _delta_num(_sel(pre), _sel(post))
                drec["step_deltas"]["loss"] = detail.get("loss")
                drec["step_deltas"]["metrics"] = detail.get("metrics")
                if args.detail_out:
                    write_json_atomic(drec, Path(args.detail_out))
            if args.limit_updates and u >= args.limit_updates:
                # ensure save at limit (may not be multiple of 40) then stop
                if step not in saved_steps:
                    orig_save(step)
                    saved_steps.add(step)
                    capture_sidecar(trainer, step, ckpt_dir / f"sidecar-{step:09d}.pt",
                                    extra={"phase": "limit", "arm": args.arm, "u": u})
                raise StopTrain(f"limit_updates_{args.limit_updates}")
        else:
            # pretrain progress every 20 steps
            if step % 20 == 0:
                write_progress({"last_step": int(step), "phase": "pretrain",
                                "last_step_wall_s": dt,
                                "mean_step_wall_s": float(np.mean([step_times[k] for k in step_times if k < 2000]))})
                if step % 100 == 0 or step == 0:
                    print(f"[pretrain] step={step} wall={dt:.2f}s total={(time.time()-t_proc0)/60:.1f}m "
                          f"peak={int(peak.peak)}MiB", flush=True)
        if detail["enabled"] and int(step) == detail["step"] and detail.get("record") is not None:
            def _delta_num(a, b):
                if isinstance(a, dict) and isinstance(b, dict):
                    return {k: _delta_num(a.get(k), b.get(k)) for k in sorted(set(a) | set(b))}
                if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                    return b - a
                return {"pre": a, "post": b}

            def _sel(st):
                sh = st.get("shell", {}) if isinstance(st, dict) else {}
                return {
                    "dir_stats": dict(st.get("dir_stats", {})) if isinstance(st, dict) else {},
                    "gs_shell_stats": dict(st.get("gs_shell_stats", {})) if isinstance(st, dict) else {},
                    "shell": {k: sh.get(k) for k in (
                        "n_calls", "n_fallback_calls", "fallback_rays", "dir_calls",
                        "dir_forward_rays", "dir_fallback_rays", "dir_backward_calls",
                        "dir_backward_rays", "dir_bwd_grad_abs", "dir_bwd_grad_sq",
                        "dir_bwd_grad_n")},
                }
            drec = detail["record"]
            drec["step_wall_s"] = float(dt)
            drec["step_start_state"] = _sel(pre)
            drec["step_end_state"] = _sel(post)
            drec["step_deltas"] = _delta_num(_sel(pre), _sel(post))
            drec["step_deltas"]["loss"] = detail.get("loss")
            drec["step_deltas"]["metrics"] = detail.get("metrics")
            if args.detail_out:
                write_json_atomic(drec, Path(args.detail_out))
        return res

    trainer.train_iteration = ti_wrapper

    # EXTRA_SAVE_STEPS so milestones/rolling are actually invoked despite step_check alignment
    extras = {1999} if args.mode == "pretrain" else set()
    if args.mode == "arm":
        extras |= {1999 + u for u in range(40, 321, 40)}
        if args.limit_updates:
            extras.add(1999 + int(args.limit_updates))
    os.environ["EXTRA_SAVE_STEPS"] = ",".join(str(x) for x in sorted(extras))

    exit_code = 0
    stop_reason = None
    try:
        trainer.train()
        stop_reason = "completed"
    except StopTrain as exc:
        stop_reason = str(exc)
        if args.mode == "pretrain" and str(exc) == "pretrain_done":
            exit_code = 0
        elif args.limit_updates:
            exit_code = 0
        else:
            exit_code = 0
    except BaseException as exc:
        exit_code = 2
        stop_reason = f"ERROR {type(exc).__name__}: {exc}"
        import traceback
        traceback.print_exc()
    finally:
        peak.stop()
        try:
            if args.mode == "pretrain":
                write_progress({"last_step": max(step_times) if step_times else None,
                                "phase": "pretrain", "stop_reason": stop_reason})
            else:
                write_progress({"last_step": max(step_times) if step_times else None,
                                "phase": "arm", "stop_reason": stop_reason})
        except Exception:
            pass
    print(f"[{name}] exit stop_reason={stop_reason} elapsed={(time.time()-t_proc0)/60:.2f}m "
          f"peak={peak.peak}MiB", flush=True)
    if exit_code != 0:
        raise SystemExit(exit_code)


class StopTrain(Exception):
    pass


if __name__ == "__main__":
    main()
