"""§5.8 isolated renderer: sampling ladder on a fixed frozen object.

Six modes, no search branches:
  A256   plain GS light, 256 spp
  O256   ellipse-interior object-hit queries -> NeRF, rest GS, 256 spp
  A1024  plain GS light, 1024 spp
  O1024  same O, 1024 spp
  A4096  plain GS light, 4096 spp
  N256   full NeRF emitter for every native environment query, 256 spp

Formal protocol: 512^2, box filter, spp_per_batch 64, power_of_two False,
primal_spp_mult 1, one plain OptiX denoise (no G-buffer), eval_use_mask,
cloned batch, official get_image_metrics_and_images.  Seeds 1 and 1001 use
disjoint 64-spp batch sequences.

The §5.3 shell backend (GS_FAST_QUERY/GS_FAST_MODE/GS_FAST_BACKWARD) is the
process default; `--spp` is accepted only for smoke diagnostics outside the
formal eval directory.
"""
import argparse
import functools
import hashlib
import json
import os
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
import torch
import yaml
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = {"gs": REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml",
       "nerf": REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml"}
OUT = r"D:/projPaperNew/results/head_sampling_58/eval"
TABLE = r"D:/projPaperNew/results/head_cross_57/table57.npz"
GAINS = r"D:/projPaperNew/results/head_cross_57/gains57.npz"
MODES = {"A256": 256, "O256": 256, "A1024": 1024, "O1024": 1024,
         "A4096": 4096, "N256": 256}
LIGHTS = {"A256": "gs", "O256": "mix57", "A1024": "gs", "O1024": "mix57",
          "A4096": "gs", "N256": "full"}
SPP_BATCH = 64
POSITIONS = [4, 15, 26, 37]

# authorised formal input (§5.7 actual A.pt)
A_SHA = "83de9c91d70ed1a4590ae1653ea216425f1b790ce7e10b8c7c7cc1b42d2c9163"


def cfg_for(host):
    p = CFG[host]
    c = yaml.load(open(p, encoding="utf-8"), Loader=yaml.Loader)
    c.vis = "none"
    c.load_dir = Path(p).parent / "nerfstudio_models"
    c.pipeline.model.eval_use_mask = True
    c.pipeline.datamanager.dataparser.load_mask = True
    return c


class PeakMeter(threading.Thread):
    """Sample total GPU memory used (MiB) while a render is in flight."""

    def __init__(self, period=0.25):
        super().__init__(daemon=True)
        self.period = period
        self.peak = 0
        self._stop_evt = threading.Event()

    def run(self):
        while not self._stop_evt.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used",
                     "--format=csv,noheader,nounits"],
                    stderr=subprocess.DEVNULL, timeout=5)
                self.peak = max(self.peak, int(out.split()[0]))
            except Exception:
                pass
            self._stop_evt.wait(self.period)

    def stop(self):
        self._stop_evt.set()
        self.join(timeout=3)


def attach_nerf(env):
    from nerfstudio.data.datasets.base_dataset import InputDataset
    InputDataset.exclude_batch_keys_from_device = ["image", "mask"]
    from nerfstudio.utils.eval_utils import eval_setup
    _, nerf_pipe, _, nstep = eval_setup(None, _config=cfg_for("nerf"), test_mode="test")
    from emitters.nerf_emitter_op import nerf_emitter_op
    env.set_op(functools.partial(
        nerf_emitter_op, pipeline=nerf_pipe,
        torch_mi2gl_left=nerf_pipe.torch_mi2gl_left,
        scene_scale=nerf_pipe.scene_scale,
        path_guiding=nerf_pipe.path_guiding, rotater=nerf_pipe.rotater))
    return nerf_pipe, nstep


def install_full():
    """Every native environment query -> NeRFEmitter.eval (no classification)."""
    from emitters.vMF import VonMisesFisherEmitter
    from emitters.nerf import NeRFEmitter
    orig = VonMisesFisherEmitter.eval

    def eval_full(self, si, active=True):
        return NeRFEmitter.eval(self, si, active)

    VonMisesFisherEmitter.eval = eval_full
    return orig, eval_full


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def protocol_sha(rep):
    key = {k: rep[k] for k in ("host", "light", "mix", "mode", "spp",
                               "spp_per_batch", "seeds", "seed_sequences",
                               "filter", "primal_spp_mult",
                               "power_of_two", "denoise", "eval_use_mask")}
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True, choices=["gs", "nerf"])
    ap.add_argument("--tag", required=True, choices=list(MODES))
    ap.add_argument("--lightpath", required=True)
    ap.add_argument("--mode", default="eval", choices=["eval", "raw"])
    ap.add_argument("--seeds", default="1,1001")
    ap.add_argument("--frames", default="")
    ap.add_argument("--outdir", default=OUT)
    ap.add_argument("--spp", type=int, default=0,
                    help="smoke only: override tag spp (must stay outside formal eval)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--redo", default="",
                    help="comma list of stems to re-render despite --resume")
    ap.add_argument("--order", default="auto", choices=["auto", "fixed", "reverse"])
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--check-binding", action="store_true")
    ap.add_argument("--fingerprint", default="",
                    help="record path fingerprints of the warmup render")
    args = ap.parse_args()

    spp = args.spp or MODES[args.tag]
    if args.spp and os.path.abspath(args.outdir) == os.path.abspath(OUT):
        raise SystemExit("--spp override refused inside the formal eval directory")
    seeds = [int(s) for s in args.seeds.split(",")]
    d = args.outdir if args.mode == "eval" else os.path.join(
        os.path.dirname(args.outdir), "raw58")
    os.makedirs(d, exist_ok=True)

    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import drjit as dr
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    sys.path.insert(0, r"D:/projPaperNew/tools")
    sys.path.insert(0, r"D:/projPaperNew/experiments")
    import head_gs_bounded_shell_eval  # noqa: F401  (§5.3 shell backend)
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator

    a_sha = sha256_file(args.lightpath)
    if a_sha != A_SHA:
        print(f"[{args.tag}] WARNING light SHA {a_sha} != authorised {A_SHA}",
              flush=True)

    c = cfg_for(args.host)
    c.pipeline.gs_env_checkpoint = Path(args.lightpath)
    _, pipeline, _, step = eval_setup(None, _config=c, test_mode="test")
    scene = pipeline.sdf_scene
    dm = pipeline.datamanager
    rot = pipeline.rotater
    env = scene.environment()
    light = LIGHTS[args.tag]
    nerf_ref = None
    if light in ("mix57", "full") and args.host == "gs":
        nerf_ref = attach_nerf(env)
        print(f"[{args.tag}] NeRF light from a separate pipeline "
              f"(step {nerf_ref[1]})", flush=True)
    if light == "mix57":
        import head_mixed_light_57 as m57
        m57.install(TABLE, GAINS, args.host)
        m57.MIX["mode"] = "O"
        print(f"[{args.tag}] mix57 O installed (host {args.host})", flush=True)
    elif light == "full":
        orig_gs, eval_full = install_full()
        print(f"[{args.tag}] full NeRF emitter installed (host {args.host})",
              flush=True)
    install_fingerprint_hook()
    backend = {k: os.environ.get(k) for k in
               ("GS_FAST_QUERY", "GS_FAST_MODE", "GS_FAST_BACKWARD",
                "GS_MAX_DEPTH", "GS_CANDIDATE_K", "GS_QUERY_CHUNK")}
    print(f"[{args.tag}] host {args.host} step {step} scene_scale {pipeline.scene_scale} "
          f"light {light} backend {backend}", flush=True)

    box_gen = MitsubaSensorGenerator(dm.mi_train_dataset.cameras.to(pipeline.device),
                                     dm.train_dataparser_outputs.dataparser_scale,
                                     dm.train_camera_optimizer, filter_type="box")
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))]) for j in range(len(files))]
    stem2j = {f[:-4]: j for j, f in enumerate(files)}
    frames = []
    for g in sorted(set(rots)):
        js = [j for j in range(len(files)) if rots[j] == g]
        js.sort(key=lambda j: files[j])
        frames += [(g, js[p]) for p in POSITIONS]
    want = [files[j][:-4] for _, j in frames]
    if args.frames:
        keep = {x.strip() for x in args.frames.split(",")}
        want = [s for s in want if s in keep]

    if args.check_binding:
        return check_binding(env, pipeline, args, want, box_gen, rot, scene,
                             dm, nerf_ref)

    if args.check_binding and light != "full":
        raise SystemExit("--check-binding is only defined for N256")

    rep = {"host": args.host, "light": args.tag, "mix": light, "mode": args.mode,
           "spp": spp, "spp_per_batch": SPP_BATCH, "seeds": seeds,
           "seed_sequences": {str(s): [s + i for i in range(spp // SPP_BATCH)]
                              for s in seeds},
           "frames": want, "filter": "box", "primal_spp_mult": 1,
           "power_of_two": False, "denoise": "optix_plain_no_gbuffer",
           "eval_use_mask": True, "light_sha256": a_sha,
           "backend": backend, "device": torch.cuda.get_device_name(0),
           "torch": torch.__version__, "mitsuba": mi.__version__,
           "drjit": dr.__version__, "argv": sys.argv, "cwd": os.getcwd()}
    rep["protocol_sha16"] = protocol_sha(rep)

    json_path0 = os.path.join(d, f"{args.host}_{args.tag}.json")
    prev = None
    if args.resume and os.path.exists(json_path0):
        try:
            old = json.load(open(json_path0))
            if (old.get("host") == rep["host"] and old.get("light") == rep["light"]
                    and old.get("mode") == rep["mode"] and old.get("spp") == rep["spp"]
                    and old.get("spp_per_batch") == rep["spp_per_batch"]
                    and old.get("seeds") == rep["seeds"]):
                prev = old
            else:
                print(f"[{args.tag}] resume: protocol mismatch", flush=True)
        except Exception as exc:
            print(f"[{args.tag}] resume: {exc!r}", flush=True)
    done = prev["frames"] if prev is not None else {}
    rep["frames"] = dict(done)

    store = {}

    def render_one(j, seed, collect=None):
        """One formal render. Returns (raw, den, timing)."""
        sensor_t0 = time.perf_counter()
        sensor = box_gen(j)
        idx = int(dm.cached_train[j].get("image_idx", j))
        rot.apply_sdf_scene(scene, idx)
        rot.apply_mi_sensor(sensor, idx)
        t0 = time.perf_counter()
        pm = PeakMeter()
        pm.start()
        if collect is not None:
            reset_calls()
            CALLS["on"] = True
        if light == "mix57":
            import head_mixed_light_57 as m57
            m57.MIX["stats"] = {}
            m57.MIX["call_stats"] = {}
        try:
            raw = render_aggregate(scene, sensor=sensor, spp=spp,
                                   spp_per_batch=SPP_BATCH, power_of_two=False,
                                   seed=seed, denoise_no_gbuffer=False,
                                   params=pipeline.params)
            torch.cuda.synchronize()
        finally:
            CALLS["on"] = False
            pm.stop()
        stats = None
        if light == "mix57":
            import head_mixed_light_57 as m57
            stats = dict(m57.MIX.get("stats", {}))
            n = max(int(stats.get("calls", 0)), 1)
            stats["call_frac"] = {k: v / n for k, v in
                                  m57.MIX.get("call_stats", {}).items()}
            stats["mode"] = "O"
        render_s = time.perf_counter() - t0
        prgb = np.asarray(raw, dtype=np.float32)[..., :3]
        image_ready = time.perf_counter()
        den = mi.OptixDenoiser(input_size=(raw.shape[1], raw.shape[0]))
        img = den(raw)
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        pd = np.asarray(img, dtype=np.float32)[..., :3]
        if collect is not None:
            collect["fingerprint"] = fingerprint_calls()
        return prgb, pd, {"wall_s": wall, "render_s": render_s,
                          "denoise_s": wall - render_s,
                          "sensor_s": t0 - sensor_t0,
                          "image_ready_s": image_ready - t0,
                          "peak_mib": int(pm.peak), "stats": stats}

    # ---------------- warmup ----------------
    if want:
        j0 = stem2j[want[0]]
        fp = {}
        collect = fp if args.fingerprint else None
        if collect is not None:
            reset_calls()
        _wraw, _wden, wt = render_one(j0, seeds[0], collect=collect)
        print(f"[{args.tag}] warmup {want[0]} seed {seeds[0]} wall {wt['wall_s']:.2f}s "
              f"peak {wt['peak_mib']} MiB", flush=True)
        if args.fingerprint:
            json.dump(fp.get("fingerprint", {}),
                      open(args.fingerprint, "w"), indent=1)
            print(f"[{args.tag}] fingerprint saved {args.fingerprint}", flush=True)

    redo = {x.strip() for x in args.redo.split(",") if x.strip()}
    for si, seed in enumerate(seeds):
        order = list(want)
        if args.order == "auto" and si % 2 == 1:
            order.reverse()
        elif args.order == "reverse":
            order.reverse()
        for stem in order:
            if (stem not in redo and stem in done
                    and all(str(s) in done[stem].get("seeds", {}) for s in seeds)):
                print(f"[{args.tag}] resume skip {stem}", flush=True)
                continue
            j = stem2j[stem]
            batch = dm.cached_train[j]
            obs = batch["image"].float().numpy()
            H, W = obs.shape[:2]
            pth = Path(str(dm.mi_train_dataparser_outputs.image_filenames[j]))
            m = cv2.imread(str(pth.parent.parent / "masks" / (pth.stem + ".png")),
                           cv2.IMREAD_GRAYSCALE)
            if m.shape[:2] != (H, W):
                m = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA)
            mask = m > 127
            if "mask" not in batch:
                batch["mask"] = torch.as_tensor(mask[..., None].astype(np.float32),
                                                device=pipeline.device)
            rec = done.get(stem) or {"group": float(rots[j]), "file": stem, "seeds": {}}
            rec["sensor_s"] = rec.get("sensor_s", 0.0)
            t_render = time.perf_counter()
            prgb, pd, tm = render_one(j, seed)
            if prgb.shape[:2] != (H, W):
                prgb = cv2.resize(prgb, (W, H), interpolation=cv2.INTER_AREA)
                pd = cv2.resize(pd, (W, H), interpolation=cv2.INTER_AREA)
            rec["sensor_s"] = tm["sensor_s"]
            t_score = time.perf_counter()
            out = {"rgb": torch.as_tensor(pd, dtype=torch.float32,
                                          device=pipeline.device)}
            met = {}
            try:
                b2 = {k: (v.clone() if torch.is_tensor(v) else v)
                      for k, v in batch.items()}
                metrics, _ = pipeline.model.get_image_metrics_and_images(out, b2)
                met = {k: float(v) for k, v in metrics.items()}
            except Exception as e:
                met = {"error": repr(e)[:200]}

            def srgb(x):
                x = np.clip(x, 0, 1)
                return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                                        1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)
            dd = srgb(pd)[mask] - srgb(obs[..., :3])[mask]
            met["fg_srgb_psnr"] = float(10 * np.log10(
                1 / max(float(np.mean(dd * dd)), 1e-12)))
            met["fg_srgb_mae"] = float(np.abs(dd).mean())
            ddr = srgb(prgb)[mask] - srgb(obs[..., :3])[mask]
            met["fg_srgb_psnr_raw"] = float(10 * np.log10(
                1 / max(float(np.mean(ddr * ddr)), 1e-12)))
            met.update(tm)
            met["score_s"] = time.perf_counter() - t_score
            met["wall_total_s"] = time.perf_counter() - t_render
            rec["seeds"][str(seed)] = met
            rec["group"] = float(rots[j])
            rec["file"] = stem
            done[stem] = rec
            store[f"{stem}_{seed}_raw"] = prgb.astype(np.float32)
            store[f"{stem}_{seed}_den"] = pd.astype(np.float32)
            print(f"[eval {args.host} {args.tag}] {stem} {seed} "
                  f"psnr={met.get('psnr', float('nan')):.4f} "
                  f"wall={tm['wall_s']:.2f}s render={tm['render_s']:.2f}s "
                  f"peak={tm['peak_mib']}MiB", flush=True)
            rep["frames"] = dict(done)
            _atomic_json(rep, json_path0)

    npz_path = os.path.join(d, f"{args.host}_{args.tag}_lin.npz")
    if store and os.path.exists(npz_path):
        old = dict(np.load(npz_path))
        old.update(store)
        store = old
    np.savez_compressed(npz_path, **store)
    rep["frames"] = dict(done)
    rep["mean"] = {}
    for s in seeds:
        vals = [r["seeds"][str(s)]["psnr"] for r in rep["frames"].values()
                if str(s) in r.get("seeds", {})]
        rep["mean"][str(s)] = {"psnr": float(np.mean(vals)) if vals else None,
                               "n_frames": len(vals)}
    _atomic_json(rep, json_path0)
    print(json.dumps(rep.get("mean", {}), indent=1))
    print(f"[{args.tag}] DONE", flush=True)


def _atomic_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(tmp, path)


# ---- call fingerprinting (diagnostic, warmup only) -------------------------
CALLS = {"hashes": [], "on": False, "stop": 4, "n": 0}


def reset_calls():
    CALLS["hashes"] = []
    CALLS["n"] = 0


def fingerprint_calls():
    return {"hashes": list(CALLS["hashes"])}


def install_fingerprint_hook():
    """Outermost evaluate_light wrapper: per-call path fingerprints."""
    import drjit as dr
    import mitsuba as mi
    from integrators.reparam_split_light import ReparamSplitLightIntegrator
    inner = ReparamSplitLightIntegrator.evaluate_light

    def eval_light_fp(self, scene, var_dict):
        if CALLS["on"] and CALLS["n"] < CALLS["stop"]:
            try:
                act = dr.compress(var_dict["active_s"])
                p = dr.gather(mi.Point3f, var_dict["p"], act)
                wi = dr.gather(mi.Vector3f, var_dict["wi"], act)
                T = dr.gather(mi.Color3f, var_dict["rgb"], act)
                gw = dr.gather(mi.Float, var_dict["guiding_weight"], act)
                va = dr.gather(mi.Float, mi.Float(var_dict["valid_ray"]), act)
                ph = np.asarray(dr.migrate(dr.detach(p), dr.AllocType.Host), np.float32)
                wh = np.asarray(dr.migrate(dr.detach(wi), dr.AllocType.Host), np.float32)
                th = np.asarray(dr.migrate(dr.detach(T), dr.AllocType.Host), np.float32)
                gh = np.asarray(dr.migrate(dr.detach(gw), dr.AllocType.Host), np.float32)
                vh = np.asarray(dr.migrate(dr.detach(va), dr.AllocType.Host), np.float32)
                CALLS["hashes"].append({
                    "call": CALLS["n"], "n": int(len(ph)),
                    "p_sha16": hashlib.sha256(ph.tobytes()).hexdigest()[:16],
                    "wi_sha16": hashlib.sha256(wh.tobytes()).hexdigest()[:16],
                    "T_sha16": hashlib.sha256(th.tobytes()).hexdigest()[:16],
                    "gw_sum": float(gh.sum()), "gw_n": int(len(gh)),
                    "valid_pos_frac": float((vh > 0.5).mean())})
                CALLS["n"] += 1
            except Exception as exc:
                CALLS["hashes"].append({"error": repr(exc)[:160]})
                CALLS["n"] += 1
        return inner(self, scene, var_dict)

    ReparamSplitLightIntegrator.evaluate_light = eval_light_fp


def check_binding(env, pipeline, args, want, box_gen, rot, scene, dm, nerf_ref):
    import drjit as dr
    import mitsuba as mi
    from emitters.nerf import NeRFEmitter
    j0 = [j for j in range(len(dm.mi_train_dataparser_outputs.image_filenames))
          if os.path.basename(str(
              dm.mi_train_dataparser_outputs.image_filenames[j]))[:-4] == want[0]][0]
    sensor = box_gen(j0)
    idx = int(dm.cached_train[j0].get("image_idx", j0))
    rot.apply_sdf_scene(scene, idx)
    rot.apply_mi_sensor(sensor, idx)
    n = 4096
    rng = np.random.default_rng(58)
    P = rng.uniform(0.5, 1.7, (n, 3))
    D = rng.normal(size=(n, 3))
    D /= np.linalg.norm(D, axis=1)[:, None]
    si = mi.SurfaceInteraction3f()
    si.p = mi.Point3f(P[:, 0].astype(np.float32), P[:, 1].astype(np.float32),
                      P[:, 2].astype(np.float32))
    si.wi = mi.Vector3f((-D[:, 0]).astype(np.float32), (-D[:, 1]).astype(np.float32),
                        (-D[:, 2]).astype(np.float32))
    if hasattr(env, "set_guiding_weight"):
        env.set_guiding_weight(mi.Float(np.ones(n, np.float32)))
    direct = np.asarray(NeRFEmitter.eval(env, si, True), np.float64).reshape(n, 3)
    via_env = np.asarray(env.eval(si, True), np.float64).reshape(n, 3)
    sub = np.arange(0, n, 64)
    si2 = mi.SurfaceInteraction3f()
    si2.p = dr.gather(mi.Point3f, si.p, dr.arange(mi.UInt32, len(sub)) * 64)
    si2.wi = dr.gather(mi.Vector3f, si.wi, dr.arange(mi.UInt32, len(sub)) * 64)
    part = np.asarray(NeRFEmitter.eval(env, si2, True), np.float64).reshape(-1, 3)
    op = getattr(env, "nerf_emitter_op", None)
    kw = getattr(op, "keywords", {}) if op is not None else {}
    info = {"host": args.host, "tag": args.tag,
            "class": type(env).__name__,
            "mro": [c.__name__ for c in type(env).__mro__],
            "camera_idx": int(getattr(env, "camera_idx", -1)),
            "m_scale": float(getattr(env, "m_scale", 1.0)),
            "skip_distance": float(getattr(env, "skip_distance", 0.0)),
            "outside_only": bool(getattr(env, "outside_only", False)),
            "op_pipeline_is_host": (kw.get("pipeline") is pipeline) if kw else None,
            "op_pipeline_step": (int(getattr(kw.get("pipeline"), "_step", -1))
                                 if kw else None),
            "nerf_ref_step": (nerf_ref[1] if nerf_ref else None),
            "env_eq_direct_maxabs": float(np.abs(via_env - direct).max()),
            "subset_maxabs": float(np.abs(part - direct[sub]).max()),
            "direct_mean": float(direct.mean()),
            "direct_nonzero_frac": float((direct != 0).any(1).mean())}
    print(json.dumps(info, indent=1), flush=True)
    return info


if __name__ == "__main__":
    main()
