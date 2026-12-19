"""§5.14 three-environment official relight evaluation for one frozen arm.

Each invocation is a fresh process for one (arm, environment):
  * installs the §5.14 relight whitelist for exactly that environment's 20
    held-out relight frames (blocks everything else, disables train cache);
  * loads the official XML environment scenes/emitters/<env>/scene.xml with
    gs_env_checkpoint explicitly cleared, and the official
    data/instant-ngp/relight_evaluate/head_in_<env> test_data;
  * runs the archived official nerfstudio/scripts/eval.py entry point
    (ComputePSNR.main -> pipeline.get_average_eval_image_metrics) with
    effective 512 spp = base 128 x primal_spp_mult 4, seed 0,
    mock_zero_rotation=True, pre_mult_mask=False, eval_mode=all, load_mask=True,
    eval_use_mask=True;
  * independently records per-frame metrics/fg MAE/mask pixels/query counts
    from the same official render calls and saves the normalized export JSON;
  * cross-checks the official eval.py aggregate against the per-row mean.
"""
from __future__ import annotations
import argparse, gc, json, math, os, subprocess, sys, threading, time
from pathlib import Path

from head_common514 import *  # noqa: F401,F403
import head_guard514 as G
from head_common514 import (ROOT, REPO, RESULTS, ENVS, REL, ARMS, REL_ROOT,
                            XML_ROOT, REL_BASE_SPP, REL_PRIMAL_SPP_MULT,
                            REL_EFFECTIVE_SPP, lock_for, dump, jsonify,
                            sha256_file, load_arm_config, install_nerf_counter,
                            gs_stats, ge_stats, NERF_COUNTER, verify_eval_dataset,
                            object_summary, param_digest, fg_metrics,
                            peak_rss_mib, write_json_atomic, clone_batch,
                            freeze_eval_state, torch_param_digest)

EXPORT = RESULTS / "export"
REL_DIR = RESULTS / "relight"
TIMING_KEYS = ("hot_total_s", "wall_s")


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


def _rows_mean(rows, key):
    return float(np.mean([float(r[key]) for r in rows]))


def run_one(arm, env):
    t_proc = time.time()
    if arm not in ARMS or env not in ENVS:
        raise ValueError((arm, env))
    G.install("relight", env)
    install_nerf_counter()
    info = load_arm_config(arm, "relight", env=env)
    cfg = info["cfg"]
    lk = lock_for(arm)
    # ensure source config remains byte-exact and lock hashes match
    if sha256_file(info["source_config_path"]) != lk["config"]:
        raise RuntimeError("source config hash mismatch")
    if sha256_file(info["expected_checkpoint_path"]) != lk["checkpoint"]:
        raise RuntimeError("checkpoint hash mismatch")

    import nerfstudio.scripts.eval as eval_mod
    import yaml
    orig_yaml_load = yaml.load
    orig_eval_setup = eval_mod.eval_setup

    src_text = info["source_config_path"].read_text(encoding="utf8")

    def yaml_load_shim(stream, Loader=None, **kw):
        # Only intercept the official eval.py reload of this exact source file;
        # all eval overrides are on the in-memory cfg, never saved to the file.
        if isinstance(stream, str) and stream.strip() == src_text.strip():
            CAP["yaml_shim_hits"] += 1
            return cfg
        return orig_yaml_load(stream, Loader=Loader, **kw)

    CAP = {"pipeline": None, "config": None, "checkpoint": None, "step": None,
           "rows": [], "pending": None, "cred": None, "yaml_shim_hits": 0}

    def wrap_pipeline(config, pipeline, ckpt_path, step):
        ckpt_resolved = Path(ckpt_path).resolve()
        if int(step) != 2319:
            raise RuntimeError(("loaded step", step))
        if ckpt_resolved != info["expected_checkpoint_path"]:
            raise RuntimeError(("checkpoint path mismatch", ckpt_resolved))
        ck_sha = sha256_file(ckpt_resolved)
        if ck_sha != lk["checkpoint"]:
            raise RuntimeError(("checkpoint sha mismatch", ck_sha))
        env_obj = pipeline.sdf_scene.environment()
        dm = pipeline.datamanager
        # verify relight data source and no capture caches
        ev = verify_eval_dataset(pipeline, "relight", env=env)
        if getattr(dm, "cached_train", []) != []:
            raise RuntimeError("train cache not empty")
        if getattr(env_obj, "gs_env", None) is not None:
            raise RuntimeError("relight loaded GS capture light")
        if getattr(env_obj, "nerf_emitter_op", None) is not None:
            raise RuntimeError("relight loaded NeRF capture light")
        if config.pipeline.gs_env_checkpoint is not None:
            raise RuntimeError("relight gs_env_checkpoint not cleared")
        if type(env_obj).__name__ in ("VonMisesFisherEmitter", "NeRFEmitter"):
            raise RuntimeError(("relight neural environment", type(env_obj).__name__))
        xml = (XML_ROOT / env / "scene.xml").resolve()
        if str(Path(config.pipeline.emitter_xml_path).resolve()) != str(xml):
            raise RuntimeError(("XML override mismatch", config.pipeline.emitter_xml_path))
        if str(config.pipeline.guiding_type) != "emitter_xml":
            raise RuntimeError(("guiding_type", config.pipeline.guiding_type))
        if pipeline.path_guiding.__class__.__name__ != "EmitterXMLGuiding":
            raise RuntimeError(("guiding class", pipeline.path_guiding.__class__.__name__))
        tex = {"lythwood": XML_ROOT / "lythwood/textures/lythwood.exr",
               "ballroom": XML_ROOT / "ballroom/textures/ballroom.hdr",
               "cathedral_prerotate": XML_ROOT / "cathedral_prerotate/textures/env.exr"}[env]
        # verify mock zero rotation state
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
        # try to inspect loaded Mitsuba environment parameters for provenance
        env_info = {
            "env_class": type(env_obj).__name__,
            "xml_path": str(xml), "xml_sha256": sha256_file(xml),
            "texture_path": str(tex.resolve()), "texture_sha256": sha256_file(tex),
            "guiding_class": pipeline.path_guiding.__class__.__name__,
            "config_guiding_type": str(config.pipeline.guiding_type),
            "config_emitter_xml_path": str(config.pipeline.emitter_xml_path),
            "config_gs_env_checkpoint": (None if config.pipeline.gs_env_checkpoint is None
                                          else str(config.pipeline.gs_env_checkpoint)),
        }
        try:
            ep = mi.traverse(env_obj)
            env_info["env_param_keys"] = list(ep.keys())
        except Exception as exc:
            env_info["env_param_keys_error"] = repr(exc)
        cred = {
            "arm": arm, "mode": "relight", "env": env, "pid": os.getpid(),
            "python": sys.version.split()[0], "torch": torch.__version__,
            "mitsuba": mi.__version__, "drjit": dr.__version__,
            "cwd": os.getcwd(),
            "source_config_path": str(info["source_config_path"]),
            "source_config_sha256": info["source_config_sha256"],
            "checkpoint_path": str(ckpt_resolved), "checkpoint_sha256": ck_sha,
            "step": int(step), "eval_overrides": info["overrides"],
            "config_load_dir_after": str(Path(config.load_dir).resolve()),
            "model_class": pipeline.model.__class__.__name__,
            "model_target": str(getattr(config.pipeline.model._target, "__name__",
                                         config.pipeline.model._target)),
            "env_class": type(env_obj).__name__,
            "guiding_class": pipeline.path_guiding.__class__.__name__,
            "guiding_type": str(config.pipeline.guiding_type),
            "relight_env": env_info,
            "rotation_state": rot_rec,
            "param_digest": param_digest(pipeline),
            "object_summary": object_summary(pipeline, ckpt_resolved),
            "eval_dataset": ev,
            "guard": G.summary(),
            "official_eval_entry": "nerfstudio/scripts/eval.py ComputePSNR.main",
            "official_eval_config_shim": "in-memory preloaded cfg returned for exact source text; source file untouched; only eval overrides applied",
            "protocol": {
                "effective_spp": REL_EFFECTIVE_SPP, "base_spp": REL_BASE_SPP,
                "primal_spp_mult": REL_PRIMAL_SPP_MULT,
                "spp_per_batch": int(config.pipeline.spp_per_batch),
                "power_of_two": bool(config.pipeline.power_of_two),
                "denoise": bool(config.pipeline.denoise),
                "filter": "gaussian" if not config.pipeline.denoise else "box",
                "mock_zero_rotation": bool(config.pipeline.datamanager.mock_zero_rotation),
                "pre_mult_mask": bool(config.pipeline.datamanager.pre_mult_mask),
                "eval_mode": str(config.pipeline.datamanager.dataparser.eval_mode),
                "load_mask": bool(config.pipeline.datamanager.dataparser.load_mask),
                "eval_use_mask": bool(config.pipeline.model.eval_use_mask),
                "seed": 0,
            },
        }
        # wrap render to measure actual query counters and render time
        orig_render = pipeline.render_camera_outputs
        orig_metric = pipeline.model.get_image_metrics_and_images
        eval_files = ev["image_filenames"]
        raw_dir = REL_DIR / "raw" / env / arm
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
                raise RuntimeError(("camera idx mismatch in official loop", counts.get("camera_idx"), idx))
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
            fg = fg_metrics(pred, obs[..., :3], mask_bool)
            if counts.get("nerf_queries", 0) != 0 or counts.get("gs_query_rays", 0) != 0:
                raise RuntimeError(("capture light query leak in relight", env, arm, stem, counts))
            raw_path = raw_dir / f"{stem}.npy"
            np.save(str(raw_path), pred)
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
                "mape": float(metrics.get("mape", float("nan"))),
                "local_index": idx,
                "raw_rgb_npy": str(raw_path),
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
        CAP["checkpoint"] = ckpt_resolved
        CAP["step"] = int(step)
        CAP["cred"] = cred
        before_digest = param_digest(pipeline)
        before_td = torch_param_digest(pipeline)
        fs = freeze_eval_state(pipeline)
        cred["param_digest_before_eval"] = before_digest
        cred["torch_param_digest_before_eval"] = before_td
        cred["freeze_state"] = fs
        CAP["before_td"] = before_td
        CAP["before_dd"] = before_digest
        return config, pipeline, ckpt_resolved, step

    def ev_setup_wrapped(*a, **kw):
        config, pipeline, ckpt, step = orig_eval_setup(*a, **kw)
        return wrap_pipeline(config, pipeline, ckpt, step)

    eval_mod.eval_setup = ev_setup_wrapped
    yaml.load = yaml_load_shim
    try:
        from nerfstudio.scripts.eval import ComputePSNR
        out_dir = REL_DIR / "official" / env
        out_dir.mkdir(parents=True, exist_ok=True)
        official_path = out_dir / f"{arm}.json"
        job = ComputePSNR(
            load_config=info["source_config_path"],
            output_path=official_path,
            render_output_path=None,
            mesh_xml_path=None,
            emitter_xml_path=(XML_ROOT / env / "scene.xml").resolve(),
            test_data=(REL_ROOT / f"head_in_{env}").resolve(),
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
    after_td = torch_param_digest(CAP["pipeline"])
    if after_td != CAP["before_td"]:
        raise RuntimeError(("relight model parameters changed during evaluation",
                            CAP["before_td"], after_td))
    CAP["cred"]["torch_param_digest_after_eval"] = after_td
    CAP["cred"]["param_digest_after_eval"] = param_digest(CAP["pipeline"])
    if any(r["nerf_queries"] != 0 or r["gs_query_rays"] != 0 for r in rows):
        raise RuntimeError("relight capture-light query count nonzero")
    official = json.loads(Path(official_path).read_text(encoding="utf8"))
    off_means = official["results"]
    mean_rows = {k: _rows_mean(rows, k) for k in ("psnr", "ssim", "lpips", "mape")}
    diffs = {k: float(mean_rows[k] - float(off_means[k])) for k in mean_rows}
    # torch float32 mean vs NumPy float64 row mean can differ by ~1-2e-6 dB;
    # 1e-4 is still far below any scientific resolution (technical fix A8).
    if any(abs(v) > 1e-4 for v in diffs.values()):
        raise RuntimeError(("official vs row mean mismatch", env, arm, diffs))
    export = {
        "arm": arm, "mode": env, "step": 2319,
        "checkpoint_sha256": lk["checkpoint"],
        "source_config_sha256": lk["config"],
        "reloaded": True, "training_updates": 0, "eval_use_mask": True,
        "emitter": env, "effective_spp": REL_EFFECTIVE_SPP,
        "mock_zero_rotation": True, "pre_mult_mask": False, "eval_mode": "all",
        "rows": rows,
    }
    exp_dir = EXPORT / env
    exp_dir.mkdir(parents=True, exist_ok=True)
    dump(export, exp_dir / f"{arm}.json")
    cred = CAP["cred"]
    cred["guard"] = G.summary()
    cred["process"] = {
        "rows": len(rows), "complete": True,
        "official_result_path": str(official_path),
        "official_result_sha256": sha256_file(official_path),
        "row_mean": mean_rows,
        "official_mean": {k: float(off_means[k]) for k in mean_rows},
        "row_minus_official_mean": diffs,
        "mean_fg_srgb_mae": _rows_mean(rows, "fg_srgb_mae"),
        "mean_hot_s": _rows_mean(rows, "hot_total_s"),
        "process_wall_s": float(time.time() - t_proc),
        "host_peak_rss_mib": peak_rss_mib(),
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    cdir = REL_DIR / "credentials"
    cdir.mkdir(parents=True, exist_ok=True)
    dump(cred, cdir / f"credentials_{env}_{arm}.json")
    dump({"env": env, "arm": arm, "rows": rows,
          "official_result": official, "official_vs_rows": {
              "row_mean": mean_rows,
              "official_mean": {k: float(off_means[k]) for k in mean_rows},
              "diffs": diffs},
          "credential_path": str(cdir / f"credentials_{env}_{arm}.json")},
         REL_DIR / env / f"rows_{arm}.json")
    print(f"[relight {env} {arm}] DONE n={len(rows)} "
          f"psnr={mean_rows['psnr']:.6f} ssim={mean_rows['ssim']:.6f} "
          f"lpips={mean_rows['lpips']:.6f} fgmae={_rows_mean(rows,'fg_srgb_mae'):.6f} "
          f"official_diff={max(abs(v) for v in diffs.values()):.2e} "
          f"wall={time.time()-t_proc:.1f}s", flush=True)


def main():
    os.environ["PAIR_EVAL_SEED"] = "0"
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS, default=None)
    ap.add_argument("--env", choices=ENVS, default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.all:
        envs = ["lythwood", "ballroom", "cathedral_prerotate"]
        order = ["Nold", "N", "A", "J", "SF", "SU"]
        script = str(Path(__file__).resolve())
        for env in envs:
            for arm in order:
                out = EXPORT / env / f"{arm}.json"
                if args.resume and out.exists():
                    try:
                        old = json.loads(out.read_text(encoding="utf8"))
                        if len(old.get("rows", [])) == 20:
                            print(f"[relight {env} {arm}] resume skip", flush=True)
                            continue
                    except Exception:
                        pass
                logdir = RESULTS / "logs"
                logdir.mkdir(parents=True, exist_ok=True)
                log = logdir / f"relight_{env}_{arm}.log"
                cmd = [sys.executable, script, "--arm", arm, "--env", env]
                print("[relight-dispatch]", " ".join(cmd), flush=True)
                with open(log, "w", encoding="utf8") as lf:
                    rc = subprocess.call(cmd, cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT)
                if rc != 0:
                    raise SystemExit(f"relight failed env={env} arm={arm} rc={rc}; see {log}")
        print("RELIGHT_ALL_DONE", flush=True)
        return
    if not args.arm or not args.env:
        raise SystemExit("--arm and --env required (or --all)")
    out = EXPORT / args.env / f"{args.arm}.json"
    if args.resume and out.exists():
        old = json.loads(out.read_text(encoding="utf8"))
        if len(old.get("rows", [])) == 20:
            print(f"[relight {args.env} {args.arm}] resume exists; done", flush=True)
            return
    run_one(args.arm, args.env)


if __name__ == "__main__":
    main()
