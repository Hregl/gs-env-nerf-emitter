"""§5.9 baseline reuse verification for A256/O256/N256.

Verifies asset hashes, §5.8 protocol fields/fingerprints/stored images, the new
four-frame/four-seed A/O reproductions in reuse_check/, the full N binding on
both hosts, and then copies the verified old baseline evals into
results/head_direction_59/eval/.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
from pathlib import Path

sys.path.insert(0, r"D:/projPaperNew/Head_5_9/Head_5_9")
sys.path.insert(0, r"D:/projPaperNew/experiments")
import audit59
import head_light59 as HL

ROOT = Path(r"D:/projPaperNew")
REPO = ROOT / "third_party" / "nerf-emitter-main"
OLD = ROOT / "results" / "head_sampling_58"
NEW = ROOT / "results" / "head_direction_59"
REPLAY = ["0004", "0066", "0104", "0166"]
SEEDS = [1, 1001]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rel_l1(a, b):
    return float(np.abs(a - b).sum() / max(np.abs(b).sum(), 1e-300))


def extract_json_block(text):
    # find the last balanced {...} block that parses
    starts = [i for i, ch in enumerate(text) if ch == "{"]
    for st in reversed(starts):
        for en in range(len(text), st, -1):
            if text[en - 1] != "}":
                continue
            try:
                return json.loads(text[st:en])
            except Exception:
                continue
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-dir", default=str(NEW / "reuse_check"))
    ap.add_argument("--out", default=str(NEW / "reuse59.json"))
    ap.add_argument("--skip-binding", action="store_true")
    ap.add_argument("--no-copy", action="store_true")
    args = ap.parse_args()
    rep = {"old_dir": str(OLD), "check_dir": args.check_dir, "assets": {},
           "old_protocol": {}, "reproductions": {}, "binding": {},
           "copied": {}, "checks": {}}
    # 1. assets vs manifest
    manifest = json.load(open(NEW / "manifest59.json"))
    for k, v in manifest["inputs"].items():
        p = ROOT / v["path"]
        got = sha256(p) if p.exists() else None
        ok = (got == v["sha256"])
        rep["assets"][k] = {"path": v["path"], "expected": v["sha256"],
                            "got": got, "ok": bool(ok)}
        if not ok:
            raise SystemExit(f"asset hash mismatch {k}")
    # 2. old protocol + stored images + fingerprints
    for h in ("gs", "nerf"):
        z = {}
        for tag, mix in (("A256", "gs"), ("O256", "mix57"), ("N256", "full")):
            p = OLD / "eval" / f"{h}_{tag}.json"
            d = audit59.read(p)
            if d["light_sha256"] != HL.LIGHT_SHA:
                raise SystemExit(("old light sha", h, tag))
            if d["mix"] != mix:
                raise SystemExit(("old mix", h, tag, d["mix"]))
            arr = audit59.scores(OLD / "eval", h, tag, 256)
            z[tag] = arr
            npz = OLD / "eval" / f"{h}_{tag}_lin.npz"
            nz = np.load(npz)
            keys = [f"{f}_{s}_{kind}" for f in audit59.FRAMES for s in SEEDS
                    for kind in ("raw", "den")]
            missing = [k for k in keys if k not in nz.files]
            if missing:
                raise SystemExit(("old npz missing", h, tag, missing[:4]))
            rep["old_protocol"][f"{h}_{tag}"] = {
                "json_sha256": sha256(p), "npz_sha256": sha256(npz),
                "npz_keys": len(nz.files),
                "mean_met": dict(zip(audit59.MET, arr.mean((0, 1)).tolist())),
                "protocol_sha16": d.get("protocol_sha16")}
        # warmup A/N fingerprints
        fa = audit59.read(OLD / "fp58" / f"fp_{h}_A256.json")["hashes"]
        fn = audit59.read(OLD / "fp58" / f"fp_{h}_N256.json")["hashes"]
        seq = lambda q: [(e.get("call"), e.get("n"), e.get("p_sha16"),
                          e.get("wi_sha16"), e.get("T_sha16")) for e in q]
        rep["old_protocol"][f"{h}_fingerprints_equal_A_N"] = bool(seq(fa) == seq(fn))
        rep["old_protocol"][f"{h}_fingerprint_n_calls"] = len(fa)
        if not rep["old_protocol"][f"{h}_fingerprints_equal_A_N"]:
            raise SystemExit(("fingerprints differ", h))
    # 3. new reproductions on 4 replay frames x 2 seeds
    for h in ("gs", "nerf"):
        for tag in ("A256", "O256"):
            p = Path(args.check_dir) / f"{h}_{tag}.json"
            if not p.exists():
                rep["reproductions"][f"{h}_{tag}"] = {"missing": str(p)}
                continue
            d = audit59.read(p)
            if set(d["frames"]) != set(REPLAY):
                raise SystemExit(("repro frames", p, list(d["frames"])))
            oldd = audit59.read(OLD / "eval" / f"{h}_{tag}.json")
            oldz = np.load(OLD / "eval" / f"{h}_{tag}_lin.npz")
            newz_path = Path(args.check_dir) / f"{h}_{tag}_lin.npz"
            newz = np.load(newz_path) if newz_path.exists() else {}
            rec = {"frames": {}, "max_psnr_diff": 0.0, "max_metric_diff": 0.0,
                   "raw_rel_l1_max": 0.0, "den_rel_l1_max": 0.0,
                   "raw_maxabs_max": 0.0, "den_maxabs_max": 0.0,
                   "raw_bitwise_min": 1.0}
            for stem in REPLAY:
                fr = {}
                for s in SEEDS:
                    a = d["frames"][stem]["seeds"][str(s)]
                    b = oldd["frames"][stem]["seeds"][str(s)]
                    mdiff = {k: abs(float(a[k]) - float(b[k])) for k in audit59.MET}
                    rec["max_metric_diff"] = max(rec["max_metric_diff"],
                                                 max(mdiff.values()))
                    rec["max_psnr_diff"] = max(rec["max_psnr_diff"], mdiff["psnr"])
                    kraw = f"{stem}_{s}_raw"
                    kden = f"{stem}_{s}_den"
                    rdiff = {}
                    if kraw in newz and kraw in oldz.files:
                        na = newz[kraw].astype(np.float64)
                        oa = oldz[kraw].astype(np.float64)
                        rdiff["raw_rel_l1"] = rel_l1(na, oa)
                        rdiff["raw_maxabs"] = float(np.abs(na - oa).max())
                        rdiff["raw_bitwise_frac"] = float((newz[kraw] == oldz[kraw]).mean())
                        rec["raw_rel_l1_max"] = max(rec["raw_rel_l1_max"],
                                                    rdiff["raw_rel_l1"])
                        rec["raw_maxabs_max"] = max(rec["raw_maxabs_max"],
                                                    rdiff["raw_maxabs"])
                        rec["raw_bitwise_min"] = min(rec["raw_bitwise_min"],
                                                     rdiff["raw_bitwise_frac"])
                    if kden in newz and kden in oldz.files:
                        nd = newz[kden].astype(np.float64)
                        od = oldz[kden].astype(np.float64)
                        rdiff["den_rel_l1"] = rel_l1(nd, od)
                        rdiff["den_maxabs"] = float(np.abs(nd - od).max())
                        rec["den_rel_l1_max"] = max(rec["den_rel_l1_max"],
                                                    rdiff["den_rel_l1"])
                        rec["den_maxabs_max"] = max(rec["den_maxabs_max"],
                                                    rdiff["den_maxabs"])
                    fr[f"{stem}_{s}"] = {"metric_diff": mdiff, **rdiff,
                                         "protocol_sha16_new": d.get("protocol_sha16"),
                                         "protocol_sha16_old": oldd.get("protocol_sha16")}
                rec["frames"][stem] = fr
            rep["reproductions"][f"{h}_{tag}"] = rec
            ok = (rec["raw_rel_l1_max"] <= 1e-6 and rec["den_maxabs_max"] <= 1e-5
                  and rec["max_psnr_diff"] <= 1e-5)
            rep["checks"][f"repro_{h}_{tag}"] = bool(ok)
            print(f"[reuse] repro {h} {tag}: raw_l1 {rec['raw_rel_l1_max']:.2e} "
                  f"raw_max {rec['raw_maxabs_max']:.2e} den_max {rec['den_maxabs_max']:.2e} "
                  f"psnr_diff {rec['max_psnr_diff']:.2e} ok={ok}", flush=True)
    # 4. N binding check via subprocess
    if not args.skip_binding:
        env = dict(os.environ)
        env["PYTHONPATH"] = ("D:/projPaperNew/third_party/nerf-emitter-main;"
                             "D:/projPaperNew/third_party/nerf-emitter-main/"
                             "differentiable-sdf-rendering/python;D:/projPaperNew;"
                             "D:/projPaperNew/tools;D:/projPaperNew/experiments;"
                             "D:/projPaperNew/Head_5_9/Head_5_9")
        env["PYTHONUTF8"] = "1"
        env["OPENCV_IO_ENABLE_OPENEXR"] = "1"
        env["GS_FAST_QUERY"] = "1"
        env["GS_FAST_MODE"] = "cuda_shell"
        env["GS_FAST_BACKWARD"] = "cuda"
        for h in ("gs", "nerf"):
            cmd = [sys.executable, str(ROOT / "experiments" / "head_render59.py"),
                   "--host", h, "--tag", "N256", "--frames", "0004", "--check-binding"]
            pr = subprocess.run(cmd, cwd=str(REPO), env=env, capture_output=True,
                                text=True, encoding="utf-8", errors="replace")
            info = extract_json_block(pr.stdout)
            rep["binding"][h] = {"returncode": pr.returncode, "info": info}
            print(f"[reuse] binding {h} rc={pr.returncode} info={info}", flush=True)
        # compare with old bind logs
        for h in ("gs", "nerf"):
            old_txt = (OLD / f"bind_{h}.log").read_text(encoding="utf-8", errors="replace")
            oi = extract_json_block(old_txt)
            ni = (rep["binding"].get(h) or {}).get("info") or {}
            rep["binding"][f"{h}_old"] = oi
            rep["checks"][f"binding_{h}_eq_direct_zero"] = bool(
                ni.get("env_eq_direct_maxabs") == 0.0 and ni.get("subset_maxabs") == 0.0)
            rep["checks"][f"binding_{h}_matches_old"] = bool(
                oi is not None and ni.get("direct_mean") == oi.get("direct_mean")
                and ni.get("camera_idx") == oi.get("camera_idx")
                and ni.get("class") == oi.get("class"))
    # 5. copy verified baselines
    if not args.no_copy:
        os.makedirs(NEW / "eval", exist_ok=True)
        for h in ("gs", "nerf"):
            for tag in ("A256", "O256", "N256"):
                for suf in (".json", "_lin.npz"):
                    src = OLD / "eval" / f"{h}_{tag}{suf}"
                    dst = NEW / "eval" / f"{h}_{tag}{suf}"
                    if not dst.exists():
                        import shutil
                        shutil.copy2(src, dst)
                    if sha256(src) != sha256(dst):
                        raise SystemExit(("copy mismatch", src, dst))
                    rep["copied"][str(dst)] = sha256(dst)
    rep["checks"]["assets_all_ok"] = all(v["ok"] for v in rep["assets"].values())
    with open(args.out, "w") as fh:
        json.dump(rep, fh, indent=1)
    print("[reuse] DONE checks", rep["checks"], flush=True)


if __name__ == "__main__":
    main()
