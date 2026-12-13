"""§3.4 report: GT-radiance Bm vs training-background estimated radiance.

Rows: GT-radiance Bm (`brightcal_depthBm`), estimated-radiance arm
(`brightcal_imgest`), and the same-stage NeRF reference values.
Columns: three-environment relight PSNR (and the mean), 20-frame novel view at
effective 64 spp, light-acquisition time, training wall clock and total wall
clock.  Also reports the background HDR MAE on the bright lamp region and the
remaining background, comparing the estimated light with the GT-radiance Bm.

Usage: python experiments/teapot_light_estimate_report.py
"""
import json
import os
import re
import sys

import cv2
import numpy as np
import torch
import yaml
from pathlib import Path

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/sdf-nerfacto/v1/config.yml"
CKPTS = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/sdf-nerfacto/v1/nerfstudio_models"
ENVS = ("lythwood", "ballroom", "cathedral_prerotate")
NOVEL_NERF = 22.264
RELIGHT_NERF = {"lythwood": 21.499, "ballroom": 23.545, "cathedral_prerotate": 22.389}
RELIGHT_NERF_MEAN = 22.478
EST = "teapot-unirough-0.2_bedroom_v2_brightcal_imgest"
GT = "teapot-unirough-0.2_bedroom_v2_brightcal_depthBm"
SHELL_EST = r"D:/projPaperNew/results/teapot_gs_near4k_depthB_imgest.pt"
EST_JSON = r"D:/projPaperNew/results/teapot_light_estimate/estimate.json"
OUT = r"D:/projPaperNew/results/teapot_light_estimate"


def read_arm(exp):
    out = os.path.join(REPO, "outputs/synthetic", exp, "sdf-nerfacto/v1")
    res = os.path.join(REPO, "results/synthetic", exp, "sdf-nerfacto/v1")
    r = {"exp": exp}
    for e in ENVS:
        f = os.path.join(res, e, "metric.json")
        r[e] = json.load(open(f))["results"]["psnr"] if os.path.exists(f) else None
    f = os.path.join(res, "novel_metric64.json")
    r["novel"] = json.load(open(f))["results"]["psnr"] if os.path.exists(f) else None
    vals = [r[e] for e in ENVS]
    r["relight_mean"] = float(np.mean(vals)) if all(v is not None for v in vals) else None
    cks = os.path.join(out, "nerfstudio_models")
    r["ckpt"] = None
    if os.path.isdir(cks):
        fs = [x for x in os.listdir(cks) if x.endswith(".ckpt")]
        if fs:
            r["ckpt"] = os.path.join(cks, sorted(fs)[-1])
    r["rough"] = None
    if r["ckpt"]:
        d = torch.load(r["ckpt"], map_location="cpu", weights_only=False)["pipeline"]
        r["rough"] = float(d["principled-bsdf.roughness.volume.data"].numpy().reshape(-1)[0])
    return r


def parse_wall(log):
    if not os.path.exists(log):
        return None
    txt = open(log, encoding="utf-8", errors="ignore").read()
    tr = re.findall(r"train exit=0 wall=(\d+)s", txt)
    tot = re.findall(r"total wall=(\d+)s", txt)
    return {"train_s": int(tr[-1]) if tr else None, "total_s": int(tot[-1]) if tot else None}


def bg_region_errors():
    """Render the estimated light on the five held-out views (spp 64, seed 0) and
    compare background errors with the saved GT-radiance Bm floats."""
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(CKPTS); cfg.load_step = 1999
    cfg.pipeline.env_map_path = None; cfg.pipeline.gs_env_checkpoint = None
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment(); env.set_guiding_weight(mi.Float(1.0))
    s = float(pipeline.scene_scale)
    cams = pipeline.datamanager.eval_dataset.cameras
    files = [os.path.basename(str(x)) for x in pipeline.datamanager.eval_dataset._dataparser_outputs.image_filenames]
    ck = torch.load(SHELL_EST, map_location="cpu", weights_only=False)
    gs = GaussianEnv(*(ck[k].double().to("cuda") for k in
                       ("centers", "scales", "quats", "opacities", "sh")))
    ix = AngularIndex(gs, (0.0, 0.0, 0.0), 1.5, 0.6, support="sigma3")
    qc = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                     candidate_k=min(ix.k_bin, max(64, ix.k_req)))
    env.set_gs(gs, qc, s, ix)
    rows = {}
    for k in range(5):
        name = files[k]
        stem = os.path.splitext(name)[0]
        o = cv2.imread(os.path.join(DATA, "images", name), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
        m = cv2.imread(os.path.join(DATA, "masks", name.replace(".exr", ".png")),
                       cv2.IMREAD_UNCHANGED)[:, :, 0] > 128
        obs = o.mean(-1)
        sensor = pipeline.get_mi_sensor(cams, k)
        est = np.asarray(render_aggregate(scene, sensor=sensor, spp=64, spp_per_batch=64,
                                          seed=0))[..., :3].astype(np.float32)
        bm_path = os.path.join(r"D:/projPaperNew/results/teapot_depth_forward", f"{stem}_Bm_s0.npy")
        bm = np.load(bm_path).astype(np.float32) if os.path.exists(bm_path) else None
        bg = ~m
        lamp = bg & (obs > 20.0)
        rest = bg & ~lamp
        def mae(img, sel):
            return float(np.abs(img[sel].mean(-1) - obs[sel]).mean()) if img is not None and sel.any() else None
        rows[name] = {"n_bg": int(bg.sum()), "n_lamp": int(lamp.sum()),
                      "Bm": {"bg": mae(bm, bg), "lamp": mae(bm, lamp), "rest": mae(bm, rest)},
                      "est": {"bg": mae(est, bg), "lamp": mae(est, lamp), "rest": mae(est, rest)}}
    return rows


def main():
    gt = read_arm(GT); est = read_arm(EST)
    gtwall = {"train_s": 849, "total_s": 1401}
    estwall = parse_wall(os.path.join(r"D:/projPaperNew/tools", "brightcal_imgest_run.log"))
    estjson = json.load(open(EST_JSON)) if os.path.exists(EST_JSON) else None
    light = None
    if estjson:
        t = estjson["timing_s"]
        light = t["dumps_and_observed"] + t["weights"] + t["solve"]
    print(f"{'arm':22s} {'lyth':>7s} {'ball':>7s} {'cath':>7s} {'mean':>7s} {'novel':>7s} "
          f"{'light_s':>8s} {'train_s':>8s} {'total_s':>8s}")
    rows = [("GT-radiance Bm", gt, gtwall, 22.5), ("estimated Bm", est, estwall, light),
            ("NeRF (same stage)", {"lythwood": RELIGHT_NERF["lythwood"],
                                   "ballroom": RELIGHT_NERF["ballroom"],
                                   "cathedral_prerotate": RELIGHT_NERF["cathedral_prerotate"],
                                   "relight_mean": RELIGHT_NERF_MEAN, "novel": NOVEL_NERF},
             {"train_s": 2900, "total_s": None}, None)]
    for name, r, w, l in rows:
        print(f"{name:22s} {r['lythwood']:7.3f} {r['ballroom']:7.3f} {r['cathedral_prerotate']:7.3f} "
              f"{r['relight_mean']:7.3f} {r['novel']:7.3f} "
              f"{(f'{l:.1f}' if l is not None else '-'):>8s} "
              f"{(str(w['train_s']) if w and w.get('train_s') else '-'):>8s} "
              f"{(str(w['total_s']) if w and w.get('total_s') else '-'):>8s}")
    print("\nroughness: GT-Bm %.4f  estimated %.4f" % (gt["rough"] or float('nan'), est["rough"] or float('nan')))
    print("estimator:", json.dumps({k: estjson[k] for k in
                                     ("n_views", "n_rays", "timing_s", "unobserved_gaussians",
                                      "observed_fraction", "e_stats")}, indent=1) if estjson else "missing")
    bgr = bg_region_errors()
    print("\nbackground HDR MAE (seed 0, spp 64, frozen step-1999 object):")
    def ff(x, spec=".3f"):
        return "-" if x is None else format(x, spec)
    for name, v in bgr.items():
        print(f"  {name}: lamp n={v['n_lamp']}  GT-Bm {ff(v['Bm']['lamp'], '.2f')} / est {ff(v['est']['lamp'], '.2f')}"
              f" | rest GT-Bm {ff(v['Bm']['rest'])} / est {ff(v['est']['rest'])}"
              f" | all GT-Bm {ff(v['Bm']['bg'])} / est {ff(v['est']['bg'])}")
    rep = {"GT_Bm": {k: gt[k] for k in ("exp", *ENVS, "relight_mean", "novel", "rough")},
           "est": {k: est[k] for k in ("exp", *ENVS, "relight_mean", "novel", "rough")},
           "NeRF": {"relight_mean": RELIGHT_NERF_MEAN, "novel": NOVEL_NERF, **RELIGHT_NERF},
           "wall": {"GT_Bm": gtwall, "est": estwall, "light_est_s": light},
           "estimator": estjson, "bg_regions": bgr}
    json.dump(rep, open(os.path.join(OUT, "report.json"), "w"), indent=2)
    print("wrote", os.path.join(OUT, "report.json"))


if __name__ == "__main__":
    main()
