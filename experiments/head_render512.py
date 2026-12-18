"""§5.12 formal/native renderer for frozen step-2319 gs/nerf hosts.

New formal tags: JB256 JR256 JBC256 JRC256 (256 images) and pure GS JClear256
(64 images).  Old verified tags A256 S256 N256 J256 JE256 JC256 JEC256 can be
replayed / verified with the same legal protocol into separate directories;
formal evaluation reuses only byte-verified old records (head_reuse511.py).

Protocol (§5.11): 512^2, box, 64 spp/batch x 4 = 256 spp, power_of_two=False,
primal_spp_mult=1, seeds 1/1001 with batch sequences seed..seed+3, one plain
OptiX denoise (no G-buffer), eval_use_mask=True, official
get_image_metrics_and_images on cloned batch.  JClear runs in an isolated
process inside clear511.jclear with the J forward entry/settings; any error is
raised and never silently falls back to A.
"""
import argparse
import ctypes
import hashlib
import json
import os
import subprocess
import sys
import threading
import time

T_MODULE = time.time()
import av  # noqa: F401,E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from pathlib import Path  # noqa: E402

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
ROOT = r"D:/projPaperNew"
REPO = ROOT + "/third_party/nerf-emitter-main"
OUT = ROOT + "/results/head_shared_512/eval"
MASKS = ROOT + "/results/head_shared_512/masks"
LOGS = ROOT + "/results/head_shared_512/logs"
TABLE = ROOT + "/results/head_cross_57/table57.npz"
LIGHTDIR59 = ROOT + "/results/head_direction_59/lights"
LIGHTDIR510 = ROOT + "/results/head_coverage_510/lights"
LIGHTDIR511 = ROOT + "/results/head_partition_511/lights"
LIGHTDIR512 = ROOT + "/results/head_shared_512/lights"
LOCK512 = ROOT + "/results/head_shared_512/lights512.lock.json"
A_SHA = "83de9c91d70ed1a4590ae1653ea216425f1b790ce7e10b8c7c7cc1b42d2c9163"
J_LOCK = ROOT + "/results/head_direction_59/lights.lock.json"

TAG_BASE = {
    "A256": "A", "S256": "S", "N256": "N", "J256": "J", "JC256": "JC",
    "SL256": "SL", "SB256": "SB", "SF256": "SF", "SU256": "SU",
    "CT256": "CT", "CZ256": "CZ", "UC256": "UC", "UO256": "UO",
}
MIX_BASES = {"JC", "CT", "CZ", "UC", "UO"}
MASK_BASES = {"CT", "CZ", "UC", "UO"}
NEW_BASES = {"SL", "SB", "SF", "SU", "CT", "CZ", "UC", "UO"}
N_USING = {"N", "JC", "CT", "CZ"}
PURE_GS = {"A", "S", "J", "SL", "SB", "SF", "SU", "UC", "UO"}
ALL_MIX_BASES = {"A", "S", "J", "N", "JC", "CT", "CZ", "UC", "UO"}
MIXED_TAGS = {"JC", "CT", "CZ", "UC", "UO"}
SPP_BATCH = 64
POSITIONS = [4, 15, 26, 37]
FP_DEFAULT = "0004,0078,0116,0128"
NERF = {"calls": 0, "rays": 0}
J_EXPECTED_KEY = "6b498afb5eaae0c8411f0a3b12bc5bad2449e9863ea86480a16dc44b82bc7887"


class PeakMeter(threading.Thread):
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


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def dr_width(x):
    import drjit as dr
    return dr.width(x)


def install_nerf_counter():
    from emitters.nerf import NeRFEmitter
    orig = NeRFEmitter.eval

    def counted(self, si, active=True):
        NERF["calls"] += 1
        try:
            NERF["rays"] += int(dr_width(si.p))
        except Exception:
            pass
        return orig(self, si, active)

    NeRFEmitter.eval = counted
    return orig


def protocol_sha(rep):
    key = {k: rep[k] for k in ("host", "light", "mix", "mode", "spp",
                               "spp_per_batch", "seeds", "seed_sequences",
                               "filter", "primal_spp_mult",
                               "power_of_two", "denoise", "eval_use_mask")}
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]


def _atomic_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(tmp, path)


def append_log(rec, logdir):
    os.makedirs(logdir, exist_ok=True)
    with open(os.path.join(logdir, "timing511.jsonl"), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")


def jsonify(o):
    if isinstance(o, dict):
        return {str(k): jsonify(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonify(v) for v in o]
    if isinstance(o, (np.floating,)):
        v = float(o)
        return v if np.isfinite(v) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return jsonify(o.tolist())
    if isinstance(o, float):
        return o if np.isfinite(o) else None
    return o


def pathstats_for(base, override):
    if override is not None:
        return [x.strip() for x in override.split(",") if x.strip()]
    return {"JC": ["C"], "CT": ["B", "R", "C"], "CZ": ["B", "R", "C"],
            "UC": ["B", "R", "C"], "UO": ["B", "R", "C"]}.get(base, ())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True, choices=["gs", "nerf"])
    ap.add_argument("--tags", required=True)
    ap.add_argument("--frames", default="")
    ap.add_argument("--seeds", default="1,1001")
    ap.add_argument("--mode", default="eval", choices=["eval", "raw"])
    ap.add_argument("--lightpath", default=ROOT + "/results/head_capacity_55/lights/A.pt")
    ap.add_argument("--lightdir59", default=LIGHTDIR59)
    ap.add_argument("--lightdir511", default=LIGHTDIR511)
    ap.add_argument("--lightdir512", default=LIGHTDIR512)
    ap.add_argument("--outdir", default=OUT)
    ap.add_argument("--masks-dir", default=MASKS)
    ap.add_argument("--logdir", default=LOGS)
    ap.add_argument("--spp", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--redo", default="")
    ap.add_argument("--nocache", action="store_true")
    ap.add_argument("--clean", action="store_true",
                    help="clean timing: no cache/extras/mask/pathstats")
    ap.add_argument("--order", default="auto", choices=["auto", "fixed", "reverse"])
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--skip-npz", action="store_true")
    ap.add_argument("--no-fp", action="store_true")
    ap.add_argument("--pathstats", default=None,
                    help="optional comma override B,R,C for mixed routing diagnostics")
    ap.add_argument("--force-mix", action="store_true")
    ap.add_argument("--diag-pathstats", action="store_true",
                    help="expensive per-row path statistics; validation only")
    ap.add_argument("--no-fast-formal", action="store_true",
                    help="disable fast formal route for diagnostics (debug only)")
    args = ap.parse_args()
    tags = [t.strip() for t in args.tags.split(",") if t.strip()]
    for t in tags:
        if t not in TAG_BASE:
            raise SystemExit("unknown tag " + t)
    if args.spp and os.path.abspath(args.outdir) == os.path.abspath(OUT):
        raise SystemExit("--spp override refused inside formal eval directory")
    spp_map = {t: (args.spp or 256) for t in tags}
    if args.spp and args.spp != 256 and not args.clean and os.path.abspath(args.outdir) == os.path.abspath(OUT):
        raise SystemExit("refuse non-256 in formal eval")
    bases = [TAG_BASE[t] for t in tags]
    pure_arms = [b for b in bases if b in ("SL", "SB", "SF", "SU")]
    if pure_arms and (len(tags) != 1 or len(set(bases)) != 1):
        raise SystemExit("pure arm tag must run alone in its isolated process")
    use_mix = args.force_mix or any(b in ("N", "JC", "CT", "CZ", "UC", "UO") for b in bases)
    if any(b in ("SL", "SB", "SF", "SU") for b in bases):
        use_mix = False
    seeds = [int(s) for s in args.seeds.split(",")]
    os.makedirs(args.outdir, exist_ok=True)
    if not args.clean:
        os.makedirs(args.masks_dir, exist_ok=True)
    os.makedirs(args.logdir, exist_ok=True)
    pm_proc = PeakMeter()
    pm_proc.start()
    t_proc = time.time()

    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import drjit as dr
    for p in (ROOT + "/tools", ROOT + "/experiments",
              ROOT + "/Head_5_9/Head_5_9", ROOT + "/Head_5_10",
              ROOT + "/Head_5_11", ROOT + "/Head_5_12", ROOT):
        if p not in sys.path:
            sys.path.insert(0, p)
    import head_gs_bounded_shell_eval  # noqa: F401
    import head_light59 as HL
    import head_dir59 as D59
    import head_mix512 as MIX
    from gs_env.shell_cuda import get_shell
    from gs_env import fast_query as fq
    from nerfstudio.utils.mi_util import render_aggregate
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator

    a_sha = sha256_file(args.lightpath)
    lock512 = json.load(open(LOCK512)) if os.path.exists(LOCK512) else None
    if pure_arms:
        if lock512 is None:
            raise SystemExit("pure arm render requires lights512.lock.json")
        arm = pure_arms[0]
        exp_sha = lock512["lights"][arm]["sha256"]
        exp_path = os.path.abspath(lock512["lights"][arm]["path"])
        if a_sha != exp_sha or os.path.abspath(args.lightpath) != exp_path:
            raise SystemExit(f"arm {arm} checkpoint refuses unauthorised light {args.lightpath} {a_sha}")
    else:
        if a_sha != A_SHA:
            raise SystemExit(f"non-arm render refuses light SHA {a_sha} != {A_SHA}")
    need_nerf_attach = (args.host == "gs" and
                        any(TAG_BASE[t] in N_USING for t in tags))
    t_load = time.time()
    d = HL.setup_host(args.host, args.lightpath, attach_nerf=need_nerf_attach)
    pipeline, scene, dm, rot, env = (d["pipeline"], d["scene"], d["dm"],
                                     d["rot"], d["env"])
    step = int(d["step"])
    if step != 2319:
        raise SystemExit(f"host step {step} != 2319")
    if need_nerf_attach and d.get("nerf_step") != 2319:
        raise SystemExit(f"attached nerf step {d.get('nerf_step')} != 2319")
    install_nerf_counter()
    if use_mix:
        MIX.install(env, TABLE)
        if any(TAG_BASE[t] in ("UC", "UO") for t in tags):
            arm_lock = lock512 if lock512 is not None else json.load(open(LOCK512))
            e_su = np.load(arm_lock["lights"]["SU"]["e_path"], allow_pickle=False)
            e_j = np.load(arm_lock["lights"]["J"]["e_path"], allow_pickle=False)
            MIX.set_su_delta(e_su - e_j)
    load_s = time.time() - t_load
    # explicit index creation timing
    t_idx = time.perf_counter()
    qc = get_shell(env.gs_env, fq.BOUNDARY)
    index_build_s = time.perf_counter() - t_idx

    a_lock = None
    try:
        lock59 = json.load(open(J_LOCK))
        a_lock = lock59["lights"]["J"]["coeff_key"]
        if a_lock != J_EXPECTED_KEY:
            raise SystemExit("locked J key mismatch")
    except Exception as exc:
        print("[render511] lock check warning", repr(exc)[:200], flush=True)
    append_log({"kind": "process_load", "host": args.host, "tags": tags,
                "seconds": float(load_s), "index_build_s": float(index_build_s),
                "import_plus_load_s": float(time.time() - T_MODULE),
                "step": step, "nerf_step": d.get("nerf_step"),
                "need_nerf_attach": bool(need_nerf_attach),
                "light_sha256": a_sha, "table_sha256": sha256_file(TABLE),
                "use_mix": bool(use_mix), "clean": bool(args.clean),
                "cwd": os.getcwd()}, args.logdir)
    print(f"[render512] host {args.host} step {step} load {load_s:.1f}s "
          f"index {index_build_s:.1f}s tags {tags} nerf_attach {need_nerf_attach} "
          f"use_mix {use_mix} clean {args.clean}", flush=True)

    box_gen = MitsubaSensorGenerator(
        dm.mi_train_dataset.cameras.to(pipeline.device),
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
    if set(want) != set(HL.FRAMES):
        raise SystemExit(("frame order mismatch", want))
    if args.frames:
        keep = {x.strip() for x in args.frames.split(",") if x.strip()}
        want = [s for s in want if s in keep]
        for s in keep:
            if s not in stem2j:
                raise SystemExit("unknown frame " + s)

    def setup_direction(tag):
        base = TAG_BASE[tag]
        if base in ("A", "N"):
            qc.clear_direction()
            return None, None, None
        if base == "S":
            path = os.path.join(args.lightdir59, "S.npz")
            kind = "S"
        elif base in ("J", "JC", "CT", "CZ", "UC", "UO", "SL", "SB", "SF", "SU"):
            path = os.path.join(args.lightdir59, "J.npz")
            kind = "J"
        else:
            raise SystemExit("no direction path for " + base)
        if not os.path.exists(path):
            raise SystemExit("missing direction coeff " + path)
        info = D59.install_dir(env, path)
        if info["kind"] != kind:
            raise SystemExit(f"coeff kind {info['kind']} != {kind}")
        if kind == "J":
            if info["key"] != J_EXPECTED_KEY:
                raise SystemExit("J direction key differs from locked J key")
        return info["key"], kind, info
    reps = {}
    for tag in tags:
        base = TAG_BASE[tag]
        spp = spp_map[tag]
        rep = {"host": args.host, "light": tag, "mix": base, "mode": args.mode,
               "spp": spp, "spp_per_batch": SPP_BATCH, "seeds": seeds,
               "seed_sequences": {str(s): [s + i for i in range(spp // SPP_BATCH)]
                                  for s in seeds},
               "frames_list": want, "frames": {}, "filter": "box",
               "primal_spp_mult": 1, "power_of_two": False,
               "denoise": "optix_plain_no_gbuffer", "eval_use_mask": True,
               "light_sha256": a_sha, "table_sha256": sha256_file(TABLE),
               "baseline_commit": "d0b613b10cc915acc1083b746b9c93cb4ff49f4a",
               "backend": {k: os.environ.get(k) for k in
                           ("GS_FAST_QUERY", "GS_FAST_MODE", "GS_FAST_BACKWARD",
                            "GS_MAX_DEPTH", "GS_CANDIDATE_K", "GS_QUERY_CHUNK")},
               "device": torch.cuda.get_device_name(0),
               "torch": torch.__version__, "mitsuba": mi.__version__,
               "drjit": dr.__version__, "argv": sys.argv, "cwd": os.getcwd(),
               "direction_model": None, "pure_direct": (not use_mix),
               "row_cache_enabled": (not args.nocache) and (not args.clean) and
                                    any(TAG_BASE[t] in N_USING for t in tags),
               "row_cache_note": "in-process per-row NeRF cache keyed by host/frame/seed/batch "
                                 "and complete input/weight/path fingerprint; experimental "
                                 "throughput only, never deployment timing",
               "path_stats_paths": (pathstats_for(base, args.pathstats)
                                    if (base in MIXED_TAGS and args.diag_pathstats) else []),
               "diag_pathstats": bool(args.diag_pathstats),
               "clean_timing": bool(args.clean),
               "capture_fp_frames_seed1": [],
               "timing_caliber": {
                   "wall_s": "sensor already built; render+sync+one plain OptiX denoise+sync",
                   "hot_total_s": "sensor setup + rotation + render + sync + denoise + sync",
                   "sensor_s": "sensor creation + cached batch + rotation",
                   "render_s": "render_aggregate including sync",
                   "denoise_s": "plain OptiX denoise + sync",
                   "image_ready_s": "render phase end before denoise",
                   "host_peak_rss_mib": "Windows PeakWorkingSetSize at image end"},
               "peak_caliber": {
                   "peak_mib": "poller stopped right after render (before denoise)",
                   "peak_full_mib": "poller started at render start stopped after denoise sync"},
               "protocol_note": "formal §5.12; old A/S/N/J/JC records reused only after hash+replay verification"}
        rep["protocol_sha16"] = protocol_sha(rep)
        json_path = os.path.join(args.outdir, f"{args.host}_{tag}.json")
        if args.resume and os.path.exists(json_path):
            try:
                old = json.load(open(json_path, encoding="utf-8"))
                if (old.get("host") == rep["host"] and old.get("light") == rep["light"]
                        and old.get("mix") == rep["mix"] and old.get("mode") == rep["mode"]
                        and old.get("spp") == rep["spp"]
                        and old.get("spp_per_batch") == rep["spp_per_batch"]
                        and old.get("seeds") == rep["seeds"]):
                    rep["frames"] = old.get("frames", {})
                    if old.get("direction_model") and not rep.get("direction_model"):
                        rep["direction_model"] = old["direction_model"]
                    if old.get("pure_direct") is not None:
                        rep["pure_direct"] = old["pure_direct"]
            except Exception as exc:
                print(f"[{tag}] resume parse: {exc!r}", flush=True)
        reps[tag] = rep

    def save_rep(tag):
        _atomic_json(jsonify(reps[tag]),
                     os.path.join(args.outdir, f"{args.host}_{tag}.json"))

    def render_one(j, stem, seed, tag, base, key, kind, dir_info,
                   capture_fp_flag, capture_film_flag, cache):
        sensor_t0 = time.perf_counter()
        sensor = box_gen(j)
        idx = int(dm.cached_train[j].get("image_idx", j))
        rot.apply_sdf_scene(scene, idx)
        rot.apply_mi_sensor(sensor, idx)
        t0 = time.perf_counter()
        pm_pre = PeakMeter()
        pm_full = PeakMeter()
        pm_pre.start()
        pm_full.start()
        nerf_before = dict(NERF)
        ps = (() if (args.clean or not args.diag_pathstats)
              else pathstats_for(base, args.pathstats))
        if args.clean:
            cache = None
            capture_film_flag = False
        if use_mix:
            fast_flag = bool((base in ("CT", "CZ", "UC", "UO")) and
                             (not args.clean) and (not args.no_fast_formal) and
                             (not args.diag_pathstats))
            MIX.set_tag(base, expected_dir_key=key, dir_kind=kind,
                        capture_fp=False, capture_film=capture_film_flag,
                        ledger=False, nocache=(args.nocache or args.clean),
                        path_stats_paths=ps, fast_formal=fast_flag)
        jc_rec = None
        try:
            spp = spp_map[tag]
            raw = render_aggregate(scene, sensor=sensor, spp=spp,
                                   spp_per_batch=SPP_BATCH, power_of_two=False,
                                   seed=seed, denoise_no_gbuffer=False,
                                   params=pipeline.params)
            torch.cuda.synchronize()
        finally:
            pm_pre.stop()
        render_end = time.perf_counter()
        if use_mix:
            MIX.finalize_image()
            mix_stats = jsonify(dict(MIX.MIX.get("stats", {})))
            mask_out = MIX.take_render_outputs() if capture_film_flag else None
        else:
            mix_stats = {"pure_direct": True}
            mask_out = None
        render_s = render_end - t0
        prgb = np.asarray(raw, dtype=np.float32)[..., :3]
        image_ready = time.perf_counter()
        den = mi.OptixDenoiser(input_size=(raw.shape[1], raw.shape[0]))
        img = den(raw)
        torch.cuda.synchronize()
        pm_full.stop()
        wall = time.perf_counter() - t0
        hot_total = time.perf_counter() - sensor_t0
        pd = np.asarray(img, dtype=np.float32)[..., :3]
        tm = {"wall_s": wall, "render_s": render_s,
              "denoise_s": wall - render_s, "sensor_s": t0 - sensor_t0,
              "image_ready_s": image_ready - t0, "hot_total_s": hot_total,
              "peak_mib": int(pm_pre.peak), "peak_full_mib": int(pm_full.peak),
              "host_peak_rss_mib": peak_rss_mib(),
              "nerf_queries": int(NERF["calls"] - nerf_before["calls"]),
              "nerf_rays": int(NERF["rays"] - nerf_before["rays"]),
              "stats": mix_stats}
        if jc_rec is not None:
            tm["jclear"] = jc_rec
        if base in PURE_GS and tm["nerf_queries"] != 0:
            raise SystemExit(f"pure-GS mode {tag} issued NeRF queries {tm['nerf_queries']}")
        if use_mix and base in MIXED_TAGS:
            st = mix_stats
            if int(st.get("n_active", 0)) <= 0:
                raise SystemExit(f"mixed tag {tag} no active rows")
            if base in ("JC", "CT", "CZ"):
                if (int(st["source_rows"]["J"]) + int(st["source_rows"]["N"])
                        != int(st["n_active"])):
                    raise SystemExit(f"mixed tag {tag} source row sum mismatch")
                if int(st["source_rows"]["N"]) != int(st.get("selected_rows", -1)):
                    raise SystemExit(f"mixed tag {tag} selected row mismatch")
            if int(st["cache"].get("fingerprint_mismatch", 0)) != 0:
                raise SystemExit(f"mixed tag {tag} cache fingerprint mismatch")
            nb = (spp_map[tag] + SPP_BATCH - 1) // SPP_BATCH
            if len(st.get("fingerprints", [])) != nb:
                raise SystemExit(f"mixed tag {tag} fingerprint count {len(st.get('fingerprints', []))} != {nb}")
        if dir_info is not None:
            reps[tag]["direction_model"] = dir_info
        return prgb, pd, tm, mask_out

    # ---------------- warmup ----------------
    if args.warmup > 0 and want:
        stem = want[0]
        seed = seeds[0]
        tag = tags[0]
        base = TAG_BASE[tag]
        key, kind, dir_info = setup_direction(tag)
        t_w = time.perf_counter()
        cache_w = None
        if use_mix:
            MIX.begin_unit(args.host, stem, seed, cache=None)
        _wraw, _wden, wt, _ = render_one(stem2j[stem], stem, seed, tag, base,
                                         key, kind, dir_info, False, False, cache_w)
        append_log({"kind": "warmup", "host": args.host, "tag": tag, "frame": stem,
                    "seed": seed, "wall_s": wt["wall_s"], "hot_total_s": wt["hot_total_s"],
                    "wall_process_s": time.perf_counter() - t_w,
                    "nerf_queries": wt["nerf_queries"], "peak_mib": wt["peak_mib"],
                    "peak_full_mib": wt["peak_full_mib"]}, args.logdir)
        print(f"[warmup {args.host} {tag}] {stem} {seed} wall {wt['wall_s']:.2f}s "
              f"hot {wt['hot_total_s']:.2f}s nerfq {wt['nerf_queries']}", flush=True)

    redo = {x.strip() for x in args.redo.split(",") if x.strip()}
    for si, seed in enumerate(seeds):
        order = list(want)
        if args.order == "auto" and si % 2 == 1:
            order.reverse()
        elif args.order == "reverse":
            order.reverse()
        for stem in order:
            j = stem2j[stem]
            pending = []
            for tag in tags:
                done = reps[tag]["frames"]
                if stem in redo or stem not in done or any(
                        str(s) not in done[stem].get("seeds", {}) for s in seeds):
                    # pending at tag level needs only this seed missing
                    pass
                d0 = done.get(stem, {})
                if stem in redo or seed not in [int(x) for x in d0.get("seeds", {}).keys()]:
                    pending.append(tag)
            maskpath = os.path.join(args.masks_dir, f"{args.host}_{stem}_{seed}_masks.npz")
            if not pending:
                for tag in tags:
                    if TAG_BASE[tag] in PURE_GS:
                        t_ = reps[tag]["frames"].get(stem, {}).get("seeds", {}).get(str(seed))
                        if t_ and int(t_.get("nerf_queries", 0) or 0) != 0:
                            raise SystemExit("resumed pure-GS record has NeRF queries")
                continue
            batch = dm.cached_train[j]
            obs = batch["image"].float().numpy()
            Hh, Ww = obs.shape[:2]
            pth = Path(str(dm.mi_train_dataparser_outputs.image_filenames[j]))
            m = cv2.imread(str(pth.parent.parent / "masks" / (pth.stem + ".png")),
                           cv2.IMREAD_GRAYSCALE)
            if m.shape[:2] != (Hh, Ww):
                m = cv2.resize(m, (Ww, Hh), interpolation=cv2.INTER_AREA)
            mask = m > 127
            if "mask" not in batch:
                batch["mask"] = torch.as_tensor(mask[..., None].astype(np.float32),
                                                device=pipeline.device)
            need_mask = (not args.clean) and (not os.path.exists(maskpath))
            has_mixed = any(TAG_BASE[t] in N_USING for t in pending)
            cache = None
            if (not args.nocache) and (not args.clean) and has_mixed:
                cache = {"entries": {}}
            if use_mix:
                MIX.begin_unit(args.host, stem, seed, cache=cache)
            for tag in pending:
                base = TAG_BASE[tag]
                key, kind, dir_info = setup_direction(tag)
                capture_film_flag = (base in MASK_BASES) and need_mask and (not args.clean)
                rec = reps[tag]["frames"].get(stem) or {
                    "group": float(rots[j]), "file": stem, "seeds": {}}
                rec["sensor_s"] = rec.get("sensor_s", 0.0)
                t_render = time.perf_counter()
                prgb, pd, tm, mask_out = render_one(
                    j, stem, seed, tag, base, key, kind, dir_info,
                    False, capture_film_flag, cache)
                if prgb.shape[:2] != (Hh, Ww):
                    prgb = cv2.resize(prgb, (Ww, Hh), interpolation=cv2.INTER_AREA)
                    pd = cv2.resize(pd, (Ww, Hh), interpolation=cv2.INTER_AREA)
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
                met["image_mean_raw"] = float(prgb.mean())
                met["image_mean_den"] = float(pd.mean())
                met.update({k: v for k, v in tm.items() if k != "stats"})
                met["stats"] = tm["stats"]
                met["score_s"] = time.perf_counter() - t_score
                met["wall_total_s"] = time.perf_counter() - t_render
                rec["seeds"][str(seed)] = jsonify(met)
                rec["group"] = float(rots[j])
                rec["file"] = stem
                reps[tag]["frames"][stem] = rec
                if mask_out is not None and not args.clean:
                    save_mask(maskpath, mask_out, stem, seed)
                    need_mask = False
                    met["mixed_mask"] = {"mixed_mask_sha16": mask_out["mixed_mask_sha16"],
                                         "mixed_pixels": mask_out["mixed_pixels"],
                                         "pure_obj_pixels": mask_out["pure_obj_pixels"]}
                    rec["seeds"][str(seed)] = jsonify(met)
                    reps[tag]["frames"][stem] = rec
                print(f"[eval {args.host} {tag}] {stem} {seed} "
                      f"psnr={met.get('psnr', float('nan')):.4f} "
                      f"wall={tm['wall_s']:.2f}s hot={tm['hot_total_s']:.2f}s "
                      f"peak={tm['peak_mib']}/{tm['peak_full_mib']}MiB "
                      f"nerfq={tm['nerf_queries']} nerfr={tm['nerf_rays']} "
                      f"cache={tm['stats'].get('cache', {})}", flush=True)
                append_log({"kind": "image", "host": args.host, "tag": tag,
                            "frame": stem, "seed": seed, "wall_s": tm["wall_s"],
                            "hot_total_s": tm["hot_total_s"],
                            "render_s": tm["render_s"], "denoise_s": tm["denoise_s"],
                            "sensor_s": tm["sensor_s"], "peak_mib": tm["peak_mib"],
                            "peak_full_mib": tm["peak_full_mib"],
                            "host_peak_rss_mib": tm["host_peak_rss_mib"],
                            "nerf_queries": tm["nerf_queries"],
                            "nerf_rays": tm["nerf_rays"],
                            "cache": tm["stats"].get("cache", {}),
                            "source_rows": tm["stats"].get("source_rows", {}),
                            "regions": tm["stats"].get("regions", {}),
                            "outdir": os.path.abspath(args.outdir),
                            "clean": bool(args.clean)}, args.logdir)
                save_rep(tag)
                if not args.skip_npz:
                    save_npz(os.path.join(args.outdir, f"{args.host}_{tag}_lin.npz"),
                             stem, seed, prgb, pd)
                import gc
                gc.collect()
                torch.cuda.empty_cache()

    for tag in tags:
        rep = reps[tag]
        rep["frames"] = jsonify(rep["frames"])
        mean = {}
        for s in seeds:
            vals = [r["seeds"][str(s)]["psnr"] for r in rep["frames"].values()
                    if str(s) in r.get("seeds", {}) and "psnr" in r["seeds"][str(s)]]
            mean[str(s)] = {"psnr": float(np.mean(vals)) if vals else None,
                            "n_frames": len(vals)}
        rep["mean"] = mean
        rep["nerf_queries_total"] = int(sum(
            int(r["seeds"][str(s)].get("nerf_queries", 0))
            for r in rep["frames"].values() for s in seeds
            if str(s) in r.get("seeds", {})))
        rep["completed"] = all(
            all(str(s) in rep["frames"].get(f, {}).get("seeds", {}) for s in seeds)
            for f in want)
        rep["written_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        rep["host_peak_rss_mib"] = peak_rss_mib()
        save_rep(tag)
        print(f"[{tag}] DONE complete={rep['completed']} mean={mean}", flush=True)
    pm_proc.stop()
    append_log({"kind": "process_end", "host": args.host, "tags": tags,
                "seconds": time.time() - t_proc,
                "process_peak_gpu_mib": int(pm_proc.peak),
                "process_peak_rss_mib": peak_rss_mib(),
                "outdir": os.path.abspath(args.outdir)},
               args.logdir)


def save_mask(path, mask_out, stem, seed):
    if os.path.exists(path):
        z = np.load(path)
        if str(z["mixed_mask_sha16"].item()) != mask_out["mixed_mask_sha16"]:
            raise SystemExit(f"mixed mask sha mismatch on existing {path}")
        return
    meta = {k: mask_out[k] for k in mask_out if not isinstance(mask_out[k], np.ndarray)}
    store = {"mixed_mask": mask_out["mixed_mask"],
             "pure_obj_mask": mask_out["pure_obj_mask"],
             "mixed_mask_sha16": np.array(mask_out["mixed_mask_sha16"]),
             "stem": np.array(stem), "seed": np.array(int(seed)),
             "meta": json.dumps(jsonify(meta))}
    for k in ("cnt_obj", "cnt_cam", "cnt_all"):
        if k in mask_out:
            store[k] = mask_out[k]
    np.savez_compressed(path, **store)


def save_npz(path, stem, seed, prgb, pd):
    kraw = f"{stem}_{seed}_raw"
    kden = f"{stem}_{seed}_den"
    store = {kraw: prgb.astype(np.float32), kden: pd.astype(np.float32)}
    if os.path.exists(path):
        try:
            old = dict(np.load(path))
            old.update(store)
            store = old
        except Exception:
            pass
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **store)
    os.replace(tmp, path)


if __name__ == "__main__":
    main()
