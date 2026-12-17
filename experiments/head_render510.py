"""§5.10 formal renderer: frozen step-2319 gs/nerf hosts, official protocol.

New formal tags (448 images): M256 ME256 MC256 JE256 JC256 JEC256 Q256.
Old baseline tags (A/O/N/D/S/J) can also be reproduced/verified with the same
entry point into a separate output directory (never overwriting old evidence).
Pure GS tags A/D/S/J/Q issue zero in-process NeRF queries.

Protocol: 512^2, box, 64 spp/batch x 4 batches = 256 spp, power_of_two=False,
primal_spp_mult=1, one plain OptiX denoise (no G-buffer), eval_use_mask=True,
cloned batch, official get_image_metrics_and_images; seeds 1/1001 use batch
seed sequences seed..seed+3.

Mixed modes route active queries by four regions via head_mix510; an optional
in-process per-row NeRF cache (same host/frame/seed/batch and identical row
input fingerprint) is used for experimental throughput only and never reported
as deployment or N speedup.  Mixed masks and designated-frame path fingerprints
are stored with the records.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time

T_MODULE = time.time()
import av  # noqa: F401,E402  (load vendored DLLs before cv2/torch/mitsuba)
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from pathlib import Path  # noqa: E402

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
ROOT = r"D:/projPaperNew"
REPO = ROOT + "/third_party/nerf-emitter-main"
OUT = ROOT + "/results/head_coverage_510/eval"
MASKS = ROOT + "/results/head_coverage_510/masks"
LOGS = ROOT + "/results/head_coverage_510/logs"
TABLE = ROOT + "/results/head_cross_57/table57.npz"
LIGHTDIR59 = ROOT + "/results/head_direction_59/lights"
LIGHTDIR510 = ROOT + "/results/head_coverage_510/lights"
A_SHA = "83de9c91d70ed1a4590ae1653ea216425f1b790ce7e10b8c7c7cc1b42d2c9163"

TAG_BASE = {"A256": "A", "O256": "O", "N256": "N", "D256": "D", "S256": "S",
            "J256": "J", "M256": "M", "ME256": "ME", "MC256": "MC",
            "JE256": "JE", "JC256": "JC", "JEC256": "JEC", "Q256": "Q"}
MIX_BASES = {"O", "M", "ME", "MC", "JE", "JC", "JEC"}
J_SERIES = {"JE", "JC", "JEC"}
DIR_KIND = {"D256": "D", "S256": "S", "J256": "J", "JE256": "J", "JC256": "J",
            "JEC256": "J", "Q256": "Q"}
PURE_GS = {"A256", "D256", "S256", "J256", "Q256"}
NEW_TAGS = {"M256", "ME256", "MC256", "JE256", "JC256", "JEC256", "Q256"}
SPP_BATCH = 64
POSITIONS = [4, 15, 26, 37]
FP_DEFAULT = "0004,0104,0128,0166,0041,0054,0116,0078"
NERF = {"calls": 0, "rays": 0}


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
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(tmp, path)


def append_log(rec):
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "timing510.jsonl"), "a") as fh:
        fh.write(json.dumps(rec) + "\n")


def jsonify(o):
    if isinstance(o, dict):
        return {str(k): jsonify(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonify(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True, choices=["gs", "nerf"])
    ap.add_argument("--tags", default="M256,ME256,MC256,JE256,JC256,JEC256")
    ap.add_argument("--frames", default="")
    ap.add_argument("--seeds", default="1,1001")
    ap.add_argument("--mode", default="eval", choices=["eval", "raw"])
    ap.add_argument("--lightpath", default=r"D:/projPaperNew/results/head_capacity_55/lights/A.pt")
    ap.add_argument("--lightdir59", default=LIGHTDIR59)
    ap.add_argument("--lightdir510", default=LIGHTDIR510)
    ap.add_argument("--outdir", default=OUT)
    ap.add_argument("--masks-dir", default=MASKS)
    ap.add_argument("--spp", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--redo", default="")
    ap.add_argument("--nocache", action="store_true")
    ap.add_argument("--order", default="auto", choices=["auto", "fixed", "reverse"])
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--skip-npz", action="store_true")
    ap.add_argument("--fp-frames", default=FP_DEFAULT)
    ap.add_argument("--no-fp", action="store_true")
    args = ap.parse_args()
    tags = [t.strip() for t in args.tags.split(",") if t.strip()]
    for t in tags:
        if t not in TAG_BASE:
            raise SystemExit("unknown tag " + t)
    seed_spp = {t: 256 for t in tags}
    spp_map = {t: (args.spp or 256) for t in tags}
    if args.spp and os.path.abspath(args.outdir) == os.path.abspath(OUT):
        raise SystemExit("--spp override refused inside the formal eval directory")
    seeds = [int(s) for s in args.seeds.split(",")]
    fp_frames = set(x.strip() for x in args.fp_frames.split(",") if x.strip())
    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(args.masks_dir, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)

    t_main = time.time()
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import drjit as dr
    sys.path.insert(0, ROOT + "/tools")
    sys.path.insert(0, ROOT + "/experiments")
    sys.path.insert(0, ROOT + "/Head_5_9/Head_5_9")
    sys.path.insert(0, ROOT + "/Head_5_10")
    import head_gs_bounded_shell_eval  # noqa: F401
    import head_light59 as HL
    import head_dir59 as D59
    import head_mix510 as M510
    from nerfstudio.utils.mi_util import render_aggregate
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator

    a_sha = sha256_file(args.lightpath)
    if a_sha != A_SHA:
        print(f"[render510] WARNING light SHA {a_sha} != authorised {A_SHA}", flush=True)
    need_nerf_attach = (args.host == "gs" and
                        any(TAG_BASE[t] in MIX_BASES or TAG_BASE[t] == "N" for t in tags))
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
    M510.install(env, TABLE)
    load_s = time.time() - t_load
    append_log({"kind": "process_load", "host": args.host, "tags": tags,
                "seconds": float(load_s), "import_plus_load_s": float(time.time() - T_MODULE),
                "step": step, "nerf_step": d.get("nerf_step"),
                "need_nerf_attach": bool(need_nerf_attach),
                "cwd": os.getcwd()})
    print(f"[render510] host {args.host} step {step} load {load_s:.1f}s tags {tags} "
          f"nerf_attach {need_nerf_attach}", flush=True)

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
        keep = {x.strip() for x in args.frames.split(",")}
        want = [s for s in want if s in keep]
        for s in keep:
            if s not in stem2j:
                raise SystemExit("unknown frame " + s)

    def setup_direction(tag):
        base = TAG_BASE[tag]
        if base in ("D", "S", "J", "Q") or tag in ("JE256", "JC256", "JEC256"):
            kind = DIR_KIND[tag]
            path = (os.path.join(args.lightdir510, "Q.npz") if kind == "Q"
                    else os.path.join(args.lightdir59, kind + ".npz"))
            if not os.path.exists(path):
                raise SystemExit("missing direction coeff " + path)
            info = D59.install_dir(env, path)
            if info["kind"] != kind:
                raise SystemExit(f"coeff kind {info['kind']} != {kind}")
            return info["key"], kind, info
        qc = getattr(env.gs_env, "_shell_cuda", None)
        if qc is not None and qc.dir_key is not None:
            qc.clear_direction()
        return None, None, None

    reps = {}
    prev = {}
    for tag in tags:
        spp = spp_map[tag]
        base = TAG_BASE[tag]
        rep = {"host": args.host, "light": tag, "mix": base, "mode": args.mode,
               "spp": spp, "spp_per_batch": SPP_BATCH, "seeds": seeds,
               "seed_sequences": {str(s): [s + i for i in range(spp // SPP_BATCH)]
                                  for s in seeds},
               "frames_list": want, "frames": {}, "filter": "box", "primal_spp_mult": 1,
               "power_of_two": False, "denoise": "optix_plain_no_gbuffer",
               "eval_use_mask": True, "light_sha256": a_sha,
               "backend": {k: os.environ.get(k) for k in
                           ("GS_FAST_QUERY", "GS_FAST_MODE", "GS_FAST_BACKWARD",
                            "GS_MAX_DEPTH", "GS_CANDIDATE_K", "GS_QUERY_CHUNK")},
               "device": torch.cuda.get_device_name(0),
               "torch": torch.__version__, "mitsuba": mi.__version__,
               "drjit": dr.__version__, "argv": sys.argv, "cwd": os.getcwd(),
               "direction_model": None,
               "row_cache_enabled": (not args.nocache) and (base in MIX_BASES),
               "row_cache_note": "in-process per-row NeRF cache for identical host/frame/seed/batch/weights/"
                                 "row-input fingerprint; experimental throughput only",
               "capture_fp_frames_seed1": sorted(fp_frames) if not args.no_fp else [],
               "timing_caliber": {
                   "wall_s": "sensor already built; render+sync+one plain OptiX denoise+sync",
                   "hot_total_s": "sensor setup + rotation + render + sync + denoise + sync",
                   "sensor_s": "sensor creation + cached batch + rotation",
                   "render_s": "render_aggregate including sync",
                   "denoise_s": "plain OptiX denoise + sync",
                   "image_ready_s": "render phase end before denoise"},
               "peak_caliber": {
                   "peak_mib": "poller stopped right after render (before denoise); same as §5.8/§5.9",
                   "peak_full_mib": "poller started at render start stopped after denoise sync"},
               "protocol_note": "formal protocol §5.8/§5.9/§5.10; reused baselines verified separately"}
        rep["protocol_sha16"] = protocol_sha(rep)
        json_path = os.path.join(args.outdir, f"{args.host}_{tag}.json")
        if args.resume and os.path.exists(json_path):
            try:
                old = json.load(open(json_path))
                if (old.get("host") == rep["host"] and old.get("light") == rep["light"]
                        and old.get("mode") == rep["mode"] and old.get("spp") == rep["spp"]
                        and old.get("spp_per_batch") == rep["spp_per_batch"]
                        and old.get("seeds") == rep["seeds"]):
                    rep["frames"] = old.get("frames", {})
                    if old.get("direction_model") and not rep.get("direction_model"):
                        rep["direction_model"] = old["direction_model"]
            except Exception as exc:
                print(f"[{tag}] resume parse: {exc!r}", flush=True)
        prev[tag] = rep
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
        M510.set_tag(base, expected_dir_key=key, dir_kind=kind,
                     capture_fp=capture_fp_flag, capture_film=capture_film_flag,
                     ledger=False, nocache=args.nocache)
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
        mix_stats = jsonify(dict(M510.MIX.get("stats", {})))
        mask_out = M510.take_render_outputs() if capture_film_flag else None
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
              "nerf_queries": int(NERF["calls"] - nerf_before["calls"]),
              "nerf_rays": int(NERF["rays"] - nerf_before["rays"]),
              "stats": mix_stats}
        if tag in PURE_GS and tm["nerf_queries"] != 0:
            raise SystemExit(f"pure-GS mode {tag} issued NeRF queries {tm['nerf_queries']}")
        if dir_info is not None:
            reps[tag]["direction_model"] = dir_info
        return prgb, pd, tm, mask_out

    # ---------------- warmup ----------------
    if args.warmup > 0 and want:
        stem = want[0]
        seed = seeds[0]
        tag = tags[0]
        key, kind, dir_info = setup_direction(tag)
        t_w = time.perf_counter()
        M510.begin_unit(args.host, stem, seed, cache=None)
        _wraw, _wden, wt, _ = render_one(stem2j[stem], stem, seed, tag, TAG_BASE[tag],
                                         key, kind, dir_info, False, False, None)
        append_log({"kind": "warmup", "host": args.host, "tag": tag, "frame": stem,
                    "seed": seed, "wall_s": wt["wall_s"], "hot_total_s": wt["hot_total_s"],
                    "wall_process_s": time.perf_counter() - t_w,
                    "nerf_queries": wt["nerf_queries"], "peak_mib": wt["peak_mib"],
                    "peak_full_mib": wt["peak_full_mib"]})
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
                    pending.append(tag)
            maskpath = os.path.join(args.masks_dir, f"{args.host}_{stem}_{seed}_masks.npz")
            if not pending:
                # verify pure resumes
                for tag in tags:
                    if tag in PURE_GS:
                        for s in seeds:
                            t = reps[tag]["frames"].get(stem, {}).get("seeds", {}).get(str(s))
                            if t and int(t.get("nerf_queries", 0) or 0) != 0:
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
            has_mixed = any(TAG_BASE[t] in MIX_BASES for t in pending)
            cache = None
            if (not args.nocache) and has_mixed:
                cache = {"entries": {}}
            need_mask = (not os.path.exists(maskpath))
            M510.begin_unit(args.host, stem, seed, cache=cache)
            for tag in pending:
                base = TAG_BASE[tag]
                key, kind, dir_info = setup_direction(tag)
                capture_fp_flag = (not args.no_fp) and (seed == 1) and (stem in fp_frames) \
                    and (tag in NEW_TAGS)
                capture_film_flag = bool(capture_fp_flag) or (need_mask and base in MIX_BASES)
                rec = reps[tag]["frames"].get(stem) or {
                    "group": float(rots[j]), "file": stem, "seeds": {}}
                rec["sensor_s"] = rec.get("sensor_s", 0.0)
                t_render = time.perf_counter()
                prgb, pd, tm, mask_out = render_one(
                    j, stem, seed, tag, base, key, kind, dir_info,
                    capture_fp_flag, capture_film_flag, cache)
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
                met.update(tm)
                met["score_s"] = time.perf_counter() - t_score
                met["wall_total_s"] = time.perf_counter() - t_render
                rec["seeds"][str(seed)] = jsonify(met)
                rec["group"] = float(rots[j])
                rec["file"] = stem
                reps[tag]["frames"][stem] = rec
                if mask_out is not None:
                    save_mask(maskpath, mask_out, stem, seed)
                    need_mask = False
                    met_mask_info = {"mixed_mask_sha16": mask_out["mixed_mask_sha16"],
                                     "mixed_pixels": mask_out["mixed_pixels"],
                                     "pure_obj_pixels": mask_out["pure_obj_pixels"]}
                    rec["seeds"][str(seed)]["mixed_mask"] = met_mask_info
                    reps[tag]["frames"][stem] = rec
                if capture_fp_flag and met["stats"].get("fingerprints") is not None:
                    nfp = len(met["stats"]["fingerprints"])
                    if nfp != spp_map[tag] // SPP_BATCH:
                        raise SystemExit(f"fingerprint count {nfp} != batches for {tag}")
                print(f"[eval {args.host} {tag}] {stem} {seed} "
                      f"psnr={met.get('psnr', float('nan')):.4f} "
                      f"wall={tm['wall_s']:.2f}s hot={tm['hot_total_s']:.2f}s "
                      f"peak={tm['peak_mib']}/{tm['peak_full_mib']}MiB "
                      f"nerfq={tm['nerf_queries']} nerfr={tm['nerf_rays']} "
                      f"cache={met['stats'].get('cache', {})}", flush=True)
                append_log({"kind": "image", "host": args.host, "tag": tag,
                            "frame": stem, "seed": seed, "wall_s": tm["wall_s"],
                            "hot_total_s": tm["hot_total_s"],
                            "render_s": tm["render_s"], "denoise_s": tm["denoise_s"],
                            "sensor_s": tm["sensor_s"], "peak_mib": tm["peak_mib"],
                            "peak_full_mib": tm["peak_full_mib"],
                            "nerf_queries": tm["nerf_queries"],
                            "nerf_rays": tm["nerf_rays"],
                            "cache": met["stats"].get("cache", {}),
                            "source_rows": met["stats"].get("source_rows", {}),
                            "regions": met["stats"].get("regions", {}),
                            "capture_fp": bool(capture_fp_flag),
                            "capture_film": bool(capture_film_flag),
                            "outdir": os.path.abspath(args.outdir)})
                save_rep(tag)
                if not args.skip_npz:
                    npz_path = os.path.join(args.outdir, f"{args.host}_{tag}_lin.npz")
                    save_npz(npz_path, stem, seed, prgb, pd)
                import gc
                gc.collect()
                torch.cuda.empty_cache()

    # finalize each rep
    for tag in tags:
        rep = reps[tag]
        rep["frames"] = jsonify(rep["frames"])
        mean = {}
        for s in seeds:
            vals = [r["seeds"][str(s)]["psnr"] for r in rep["frames"].values()
                    if str(s) in r.get("seeds", {})]
            mean[str(s)] = {"psnr": float(np.mean(vals)) if vals else None,
                            "n_frames": len(vals)}
        rep["mean"] = mean
        rep["nerf_queries_total"] = None
        rep["completed"] = all(
            all(str(s) in rep["frames"].get(f, {}).get("seeds", {}) for s in seeds)
            for f in want)
        rep["written_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        save_rep(tag)
        print(f"[{tag}] DONE complete={rep['completed']} mean={mean}", flush=True)


def save_mask(path, mask_out, stem, seed):
    if os.path.exists(path):
        z = np.load(path)
        if str(z["mixed_mask_sha16"].item()) != mask_out["mixed_mask_sha16"]:
            raise SystemExit(f"mixed mask sha mismatch on existing {path}")
        return
    meta = {k: mask_out[k] for k in mask_out if not isinstance(mask_out[k], np.ndarray)}
    np.savez_compressed(path, mixed_mask=mask_out["mixed_mask"],
                        pure_obj_mask=mask_out["pure_obj_mask"],
                        mixed_mask_sha16=np.array(mask_out["mixed_mask_sha16"]),
                        stem=np.array(stem), seed=np.array(int(seed)),
                        meta=json.dumps(jsonify(meta)))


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
