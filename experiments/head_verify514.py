"""Independent replay of saved novel-view linear EXRs against same-named GT.

For one frozen arm (fresh process), load its own step-2319 checkpoint through
the §5.14 whitelist, read each saved denoised/raw linear EXR from disk, load
the paired same-named test GT/mask via the official eval_dataset dataloader,
and recompute the official model metrics plus §5.13 foreground sRGB MAE from
those files alone.  Compares against the exported per-row values.
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path
from head_common514 import *  # noqa: F401,F403
import head_guard514 as G
from head_common514 import (RESULTS, TEST, SEEDS, ARMS, DATA_ROOT, dump,
                            sha256_file, load_arm, clone_batch, fg_metrics,
                            torch_param_digest)
import cv2


def _load_exr_rgb(path):
    a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if a is None:
        raise RuntimeError(("cannot read EXR", path))
    a = np.asarray(a, dtype=np.float32)
    if a.ndim != 3 or a.shape[2] < 3:
        raise RuntimeError(("EXR channels", path, a.shape))
    return np.ascontiguousarray(a[..., 2::-1])


def verify(arm):
    t0 = time.time()
    G.install("novel")
    ctx = load_arm(arm, "novel", witness_dir=RESULTS / "verify" / "credentials",
                   require_guard=False)
    pipeline = ctx["pipeline"]
    dm = ctx["dm"]
    device = pipeline.device
    export_path = RESULTS / "export" / "novel" / f"{arm}.json"
    export = json.loads(export_path.read_text(encoding="utf8"))
    by_key = {(r["frame"], int(r["seed"])): r for r in export["rows"]}
    if set(by_key) != {(f, s) for f in TEST for s in SEEDS}:
        raise RuntimeError("export row set mismatch")
    out = {"arm": arm, "mode": "novel_verify", "frames": {},
           "tolerance": {"official_metrics_abs": 1e-4, "fg_srgb_mae_abs": 1e-5},
           "source_export_sha256": sha256_file(export_path),
           "checkpoint_sha256": ctx["checkpoint_sha"],
           "source_config_sha256": ctx["source"]["source_config_sha256"]}
    max_d = {"psnr": 0.0, "ssim": 0.0, "lpips": 0.0, "fg_srgb_mae": 0.0,
             "raw_psnr": 0.0, "raw_ssim": 0.0, "raw_lpips": 0.0,
             "raw_fg_srgb_mae": 0.0}
    failures = []
    for i, stem in enumerate(TEST):
        _, batch = dm.fixed_indices_eval_dataloader.get_data_from_image_idx(i)
        if int(batch["image_idx"]) != int(i):
            raise RuntimeError(("local index mismatch", stem, int(batch["image_idx"])))
        obs = batch["image"].detach().cpu().numpy().astype(np.float32)
        m = batch["mask"].detach().cpu().numpy()
        if m.ndim == 3:
            m = m[..., 0]
        mask_bool = m > 0.5
        fg_pixels = int(mask_bool.sum())
        # saved same-named GT copies must be byte-identical to source files
        for key, src in (("gt_exr", DATA_ROOT / "images" / f"{stem}.exr"),
                         ("gt_mask", DATA_ROOT / "masks" / f"{stem}.png")):
            if sha256_file(src) != sha256_file(RESULTS / "novel" / "gt" / src.name):
                raise RuntimeError(("saved GT copy mismatch", stem, key))
        frec = {"sensor_index": i, "fg_pixels_loader": fg_pixels,
                "gt_copy_sha256_matches_source": True, "seeds": {}}
        for seed in SEEDS:
            row = by_key[(stem, int(seed))]
            if int(row["fg_pixels"]) != fg_pixels:
                failures.append([stem, seed, "fg_pixels", row["fg_pixels"], fg_pixels])
            den_path = Path(row["den_exr"])
            raw_path = Path(row["raw_exr"])
            if sha256_file(den_path) != row["den_exr_sha256"]:
                raise RuntimeError(("den EXR sha changed", stem, seed))
            if sha256_file(raw_path) != row["raw_exr_sha256"]:
                raise RuntimeError(("raw EXR sha changed", stem, seed))
            den_rgb = _load_exr_rgb(den_path)
            raw_rgb = _load_exr_rgb(raw_path)
            if den_rgb.shape != (512, 512, 3) or raw_rgb.shape != (512, 512, 3):
                raise RuntimeError(("EXR shape", stem, seed, den_rgb.shape, raw_rgb.shape))
            b2 = clone_batch(batch)
            out_den = {"rgb": torch.as_tensor(den_rgb, dtype=torch.float32, device=device)}
            met_den, _ = pipeline.model.get_image_metrics_and_images(out_den, b2)
            b3 = clone_batch(batch)
            out_raw = {"rgb": torch.as_tensor(raw_rgb, dtype=torch.float32, device=device)}
            met_raw, _ = pipeline.model.get_image_metrics_and_images(out_raw, b3)
            fg_den = fg_metrics(den_rgb, obs[..., :3], mask_bool)
            fg_raw = fg_metrics(raw_rgb, obs[..., :3], mask_bool)
            got = {
                "psnr": float(met_den["psnr"]), "ssim": float(met_den["ssim"]),
                "lpips": float(met_den["lpips"]),
                "fg_srgb_mae": float(fg_den["fg_srgb_mae"]),
                "raw_psnr": float(met_raw["psnr"]), "raw_ssim": float(met_raw["ssim"]),
                "raw_lpips": float(met_raw["lpips"]),
                "raw_fg_srgb_mae": float(fg_raw["fg_srgb_mae"]),
            }
            diffs = {k: float(got[k] - float(row[k])) for k in got}
            for k, d in diffs.items():
                max_d[k] = max(max_d[k], abs(d))
                tol = 1e-5 if k in ("fg_srgb_mae", "raw_fg_srgb_mae") else 1e-4
                if abs(d) > tol:
                    failures.append([stem, seed, k, float(row[k]), got[k], abs(d)])
            frec["seeds"][str(seed)] = {
                "den_exr": str(den_path), "raw_exr": str(raw_path),
                "export": {k: float(row[k]) for k in got},
                "recomputed": got, "diff": diffs,
                "tol_ok": not any(f[0] == stem and int(f[1]) == seed for f in failures),
            }
        out["frames"][stem] = frec
    out["max_abs_diff"] = max_d
    out["failures"] = failures
    out["all_within_tolerance"] = (len(failures) == 0)
    out["guard"] = G.summary()
    out["torch_param_digest_before"] = ctx["cred"].get("torch_param_digest_before_eval")
    out["torch_param_digest_after"] = torch_param_digest(pipeline)
    out["wall_s"] = float(time.time() - t0)
    vdir = RESULTS / "verify"
    vdir.mkdir(parents=True, exist_ok=True)
    dump(out, vdir / f"novel_{arm}.json")
    print(f"[verify {arm}] all_within_tolerance={out['all_within_tolerance']} "
          f"max_diffs={max_d} failures={len(failures)} wall={out['wall_s']:.1f}s", flush=True)
    if failures:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    if args.all:
        script = str(Path(__file__).resolve())
        for arm in ["Nold", "N", "A", "J", "SF", "SU"]:
            log = RESULTS / "logs" / f"verify_novel_{arm}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, script, "--arm", arm]
            print("[verify-dispatch]", " ".join(cmd), flush=True)
            with open(log, "w", encoding="utf8") as lf:
                rc = subprocess.call(cmd, cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT)
            if rc != 0:
                raise SystemExit(f"verify failed arm={arm} rc={rc}; see {log}")
        print("VERIFY_ALL_DONE", flush=True)
        return
    if not args.arm:
        raise SystemExit("--arm or --all required")
    verify(args.arm)


if __name__ == "__main__":
    main()
