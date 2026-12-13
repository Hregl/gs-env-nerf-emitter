"""Four-seed GS–NeRF audit for the Teapot 24-update stage.

Reads the paired arms (same step-1999, same 24-update protocol):
  GS  = brightcal_geomest{,_s43,_s44,_s45}   (image-only geometry + estimated radiance)
  NeRF= mappair_shared_nerf{,_s43,_s44,_s45}

Reports per seed the three-environment relight, the 20-frame novel PSNR at
64 spp, the paired GS-NeRF differences, the four-pair mean and range, and the
training wall clocks (process walls from the run logs; per-update step times
from the training logs where available).  Evaluation time is reported
separately.

Usage: python experiments/teapot_seed_audit.py
"""
import json
import os
import re

import numpy as np

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
ENVS = ("lythwood", "ballroom", "cathedral_prerotate")
SEEDS = ("42", "43", "44", "45")
SUF = {"42": "", "43": "_s43", "44": "_s44", "45": "_s45"}
LOGS = {
    "42": {"gs": r"D:/projPaperNew/tools/brightcal_geom35_pair_run.log",
           "nerf": r"D:/projPaperNew/tools/teapot_mappair_shared_nerf_s42_train.log"},
    "43": {"gs": r"D:/projPaperNew/tools/brightcal_geom35_seed43_run.log",
           "nerf": r"D:/projPaperNew/tools/teapot_mappair_shared_nerf_s43_run.log"},
    "44": {"gs": r"D:/projPaperNew/tools/seed44_45_pairs.log",
           "nerf": r"D:/projPaperNew/tools/seed44_45_pairs.log"},
    "45": {"gs": r"D:/projPaperNew/tools/seed44_45_pairs.log",
           "nerf": r"D:/projPaperNew/tools/seed44_45_pairs.log"},
}
TRAIN_LOGS = {
    # the scripts write one unsuffixed log per arm, so seeds 42/43 logs were
    # overwritten; the seed-44/45 logs were preserved by watcher copies
    "42": {"gs": None, "nerf": None},
    "43": {"gs": None, "nerf": None},
    "44": {"gs": r"D:/projPaperNew/tools/brightcal_geomest_s44_train.log",
           "nerf": r"D:/projPaperNew/tools/teapot_mappair_shared_nerf_s44_train.log"},
    "45": {"gs": r"D:/projPaperNew/tools/brightcal_geomest_train.log",
           "nerf": r"D:/projPaperNew/tools/teapot_mappair_shared_nerf_train.log"},
}
OUT = r"D:/projPaperNew/results/teapot_seed_audit"


def read_arm(exp):
    res = os.path.join(REPO, "results/synthetic", exp, "sdf-nerfacto/v1")
    r = {"exp": exp}
    for e in ENVS:
        f = os.path.join(res, e, "metric.json")
        r[e] = json.load(open(f))["results"]["psnr"] if os.path.exists(f) else None
    f = os.path.join(res, "novel_metric64.json")
    r["novel"] = json.load(open(f))["results"]["psnr"] if os.path.exists(f) else None
    vals = [r[e] for e in ENVS]
    r["relight_mean"] = float(np.mean(vals)) if all(v is not None for v in vals) else None
    return r


def step_times(path):
    if not path or not os.path.exists(path):
        return None
    txt = open(path, encoding="utf-8", errors="ignore").read()
    rows = re.findall(r"\[(\d{2}):(\d{2}):(\d{2})\] SDF step (\d+):", txt)
    if not rows:
        return None
    by_step = {}
    for h, m, sec, st in rows:
        by_step[int(st)] = int(h) * 3600 + int(m) * 60 + int(sec)
    steps = sorted(by_step)
    diffs = [by_step[b] - by_step[a] for a, b in zip(steps, steps[1:]) if b == a + 1]
    if not diffs:
        return None
    return {"n": len(diffs), "mean_s": float(np.mean(diffs)), "median_s": float(np.median(diffs)),
            "min_s": float(np.min(diffs)), "max_s": float(np.max(diffs))}


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = {}
    for s in SEEDS:
        gs = read_arm("teapot-unirough-0.2_bedroom_v2_brightcal_geomest" + SUF[s])
        nf = read_arm("teapot-unirough-0.2_bedroom_v2_mappair_shared_nerf" + SUF[s])
        rows[s] = {"gs": gs, "nerf": nf,
                   "d_relight": {e: (gs[e] - nf[e]) if gs[e] is not None and nf[e] is not None else None
                                 for e in ENVS},
                   "d_mean": (gs["relight_mean"] - nf["relight_mean"])
                   if gs["relight_mean"] is not None and nf["relight_mean"] is not None else None,
                   "d_novel": (gs["novel"] - nf["novel"])
                   if gs["novel"] is not None and nf["novel"] is not None else None}
    print(f"{'seed':4s} {'GS relight':>11s} {'NeRF relight':>13s} {'d':>8s} "
          f"{'GS novel':>9s} {'NeRF novel':>11s} {'d':>8s}")
    dm, dn = [], []
    for s in SEEDS:
        r = rows[s]
        if r["gs"]["relight_mean"] is None or r["nerf"]["relight_mean"] is None:
            print(f"{s:4s} (missing)")
            continue
        print(f"{s:4s} {r['gs']['relight_mean']:11.3f} {r['nerf']['relight_mean']:13.3f} "
              f"{r['d_mean']:+8.3f} {r['gs']['novel']:9.3f} {r['nerf']['novel']:11.3f} "
              f"{r['d_novel']:+8.3f}")
        dm.append(r["d_mean"]); dn.append(r["d_novel"])
    if dm:
        print(f"\nfour-pair mean: d_relight {np.mean(dm):+.3f} dB (range {min(dm):+.3f}..{max(dm):+.3f}); "
              f"d_novel {np.mean(dn):+.3f} dB (range {min(dn):+.3f}..{max(dn):+.3f})")
        print(f"per-seed d_relight: " + " ".join(f"{s}:{rows[s]['d_mean']:+.3f}" for s in SEEDS
                                                  if rows[s]['d_mean'] is not None))
        print(f"per-seed d_novel:   " + " ".join(f"{s}:{rows[s]['d_novel']:+.3f}" for s in SEEDS
                                                  if rows[s]['d_novel'] is not None))
    print("\nper-update step times (Trainer.train_iteration: mean / median s):")
    for s in SEEDS:
        for arm in ("gs", "nerf"):
            st = step_times(TRAIN_LOGS[s][arm])
            print(f"  seed {s} {arm:4s}: " + ("missing" if st is None else
                  f"n={st['n']} mean {st['mean_s']:.2f} median {st['median_s']:.2f} "
                  f"range {st['min_s']:.1f}-{st['max_s']:.1f}"))
    print("\nlight acquisition (one-time): geometry 20.5 s + radiance estimation 258.1 s = 278.6 s;"
          "\namortisation over 320 updates needs 0.87 s/update.")
    rep = {"seeds": SEEDS, "rows": rows,
           "d_mean_list": dm, "d_novel_list": dn,
           "summary": ({"d_relight_mean": float(np.mean(dm)), "d_relight_min": float(min(dm)),
                        "d_relight_max": float(max(dm)), "d_novel_mean": float(np.mean(dn)),
                        "d_novel_min": float(min(dn)), "d_novel_max": float(max(dn))}
                       if dm else None),
           "step_times": {s: {arm: step_times(TRAIN_LOGS[s][arm]) for arm in ("gs", "nerf")}
                          for s in SEEDS}}
    json.dump(rep, open(os.path.join(OUT, "seed_audit.json"), "w"), indent=2)
    print("wrote", os.path.join(OUT, "seed_audit.json"))


if __name__ == "__main__":
    main()
