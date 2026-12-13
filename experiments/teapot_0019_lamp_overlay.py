"""§3.1 low-cost check on view 0019: do the moved Gaussians line up with the lamp?

View 0019 (eval file 0019.exr, eval-local index 1) has 2,930 observed bright
lamp pixels.  This script

1. renders the view with light A and dumps the background direct paths
   (HL_DUMP, strategy 4);
2. restricts to the lamp-region background paths and, for light A and light B
   (the 16 lamp Gaussians at measured depths), reports
      - the fraction of those paths that actually hit the 16 Gaussians
        (query of the 16-Gaussian subset > 0),
      - their radiance share of the lamp-region background (weighted by the
        path weight w, and unweighted),
      - the A->B relative change of the total and of the moved part separately;
3. projects the 7 validated emitter points and the 16 A/B Gaussian centres with
   their footprint radii into the camera and measures how close they land to
   the observed lamp pixels;
4. writes an overlay PNG: observed lamp pixels, the 7 points, A centres (blue)
   and B centres (red) with footprint circles.

Usage: python experiments/teapot_0019_lamp_overlay.py
"""
import json
import os

import cv2
import numpy as np
import torch
import yaml
from pathlib import Path

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/sdf-nerfacto/v1/config.yml"
CKPTS = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/sdf-nerfacto/v1/nerfstudio_models"
SHELL_A = r"D:/projPaperNew/results/teapot_env_gs_near4k.pt"
SHELL_B = r"D:/projPaperNew/results/teapot_gs_near4k_depthB.pt"
BUILD = r"D:/projPaperNew/results/teapot_depth_build/build.json"
OUT = r"D:/projPaperNew/results/teapot_0019_lamp"
VIEW = 1  # eval-local index: file 0019


def main():
    import drjit as dr
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    os.makedirs(OUT, exist_ok=True)
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex

    build = json.load(open(BUILD))
    moved = np.array(build["moved_index"], dtype=np.int64)
    emitters = np.array([e["P"] for e in build["emitters"]], dtype=np.float64)

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(CKPTS); cfg.load_step = 1999
    cfg.pipeline.env_map_path = None; cfg.pipeline.gs_env_checkpoint = None
    cfg.pipeline.datamanager.dataparser.load_mask = True
    cfg.pipeline.model.eval_use_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment()
    env.set_guiding_weight(mi.Float(1.0))
    s = float(pipeline.scene_scale)
    dm = pipeline.datamanager
    cams = dm.eval_dataset.cameras
    eval_files = [os.path.basename(str(x)) for x in dm.eval_dataset._dataparser_outputs.image_filenames]
    name = eval_files[VIEW]
    sensor = pipeline.get_mi_sensor(cams, VIEW)

    def load(path):
        c = torch.load(path, map_location="cpu", weights_only=False)
        return c

    ckA = load(SHELL_A)
    ckB = load(SHELL_B)

    def make_gs(ck):
        return GaussianEnv(*(ck[k].double().to("cuda") for k in
                             ("centers", "scales", "quats", "opacities", "sh")))

    def with_rows(ck, rows=None, zero=False):
        o = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in ck.items()}
        if zero:
            op = o["opacities"].clone(); op[rows] = 0.0; o["opacities"] = op
        elif rows is not None:
            for k in ("centers", "scales", "quats", "opacities", "sh"):
                o[k] = o[k][rows]
        return o

    shells = {}
    for tag, ck in (("A", ckA), ("B", ckB)):
        shells[tag] = make_gs(ck)
        shells[tag + "_sub"] = make_gs(with_rows(ck, moved))
        shells[tag + "_zero"] = make_gs(with_rows(ck, moved, zero=True))

    qinfo = {}
    for tag, g in shells.items():
        ix = AngularIndex(g, (0.0, 0.0, 0.0), 1.5, 0.6, support="sigma3")
        qc = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                         candidate_k=min(ix.k_bin, max(64, ix.k_req)))
        qinfo[tag] = (qc, ix)

    def use(tag):
        env.set_gs(shells[tag], qinfo[tag][0], s, qinfo[tag][1])

    # ---- observed image and lamp region
    o = cv2.imread(os.path.join(DATA, "images", name), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float64)
    m = cv2.imread(os.path.join(DATA, "masks", name.replace(".exr", ".png")),
                   cv2.IMREAD_UNCHANGED)[..., 0] > 128
    obs = o.mean(-1)
    lamp = (~m) & (obs > 20.0)
    print(f"{name}: {int(lamp.sum())} observed lamp pixels", flush=True)

    # ---- render with A and dump background direct paths
    use("A")
    pre = os.path.join(OUT, "dump_")
    for f in os.listdir(OUT):
        if f.startswith("dump_") and (f.endswith(".npz") or f.endswith(".json")):
            os.remove(os.path.join(OUT, f))
    os.environ["HL_DUMP"] = pre
    render_aggregate(scene, sensor=sensor, spp=1, spp_per_batch=1, seed=0)
    os.environ.pop("HL_DUMP", None)
    zs = [np.load(os.path.join(OUT, f)) for f in sorted(os.listdir(OUT))
          if f.startswith("dump_") and f.endswith(".npz")]
    P = np.concatenate([z["p"] for z in zs], 0).astype(np.float64)
    W = np.concatenate([z["wi"] for z in zs], 0).astype(np.float64)
    WT = np.concatenate([z["w"] for z in zs], 0).astype(np.float64)
    PX = np.concatenate([z["px"] for z in zs], 0).astype(np.int64)
    PY = np.concatenate([z["py"] for z in zs], 0).astype(np.int64)
    ST = np.concatenate([z["strategy"] for z in zs], 0).astype(np.int64)
    # camera origins in the MI world leave [0,1], so do not clip background p
    bgp = (ST == 4)
    in_lamp = np.zeros(len(P), bool)
    ok = (PX >= 0) & (PX < 512) & (PY >= 0) & (PY < 512)
    in_lamp[ok] = lamp[PY[ok], PX[ok]]
    sel = bgp & in_lamp
    print(f"background direct paths {int(bgp.sum())}, lamp-region {int(sel.sum())}", flush=True)

    def eval_paths(tag):
        use(tag)
        outs = []
        for st in range(0, len(P), 50000):
            en = min(st + 50000, len(P))
            si = mi.SurfaceInteraction3f()
            si.wi = mi.Vector3f(*[W[st:en, k].astype(np.float32) for k in range(3)])
            si.p = mi.Point3f(*[P[st:en, k].astype(np.float32) for k in range(3)])
            with torch.no_grad():
                outs.append(np.asarray(dr.migrate(dr.detach(env.eval(si)),
                                                  dr.AllocType.Host)).reshape(-1, 3))
        return np.concatenate(outs, 0)

    L = {}
    for tag in ("A", "B", "A_sub", "B_sub", "A_zero", "B_zero"):
        L[tag] = eval_paths(tag)
    w = WT.mean(1) if WT.ndim == 2 else WT
    idx = np.nonzero(sel)[0]

    def stats(tag, baseline=None):
        rec = {}
        lum = L[tag].mean(-1)
        rec["mean_Le"] = float(lum[idx].mean())
        rec["weighted_sum"] = float((w[idx] * lum[idx]).sum())
        if baseline is not None:
            base = L[baseline].mean(-1)
            rec["share_weighted"] = float(((w[idx] * (base[idx] - lum[idx])).sum()) /
                                          max((w[idx] * base[idx]).sum(), 1e-12))
            rec["share_unweighted"] = float((base[idx] - lum[idx]).mean() /
                                            max(base[idx].mean(), 1e-12))
            rec["rel_change_weighted"] = float(((w[idx] * lum[idx]).sum()) /
                                               max((w[idx] * base[idx]).sum(), 1e-12) - 1.0)
        return rec

    hit_A = float((L["A_sub"][idx].mean(-1) > 0).mean())
    hit_B = float((L["B_sub"][idx].mean(-1) > 0).mean())
    share_A = stats("A_zero", "A")
    share_B = stats("B_zero", "B")
    total_AB = float((w[idx] * L["B"][idx].mean(-1)).sum() /
                     max((w[idx] * L["A"][idx].mean(-1)).sum(), 1e-12) - 1.0)
    moved_AB = float((w[idx] * L["B_sub"][idx].mean(-1)).sum() /
                     max((w[idx] * L["A_sub"][idx].mean(-1)).sum(), 1e-12) - 1.0)

    # ---- projections into the camera
    c2w = cams.camera_to_worlds[VIEW].numpy()
    R, C = c2w[:3, :3], c2w[:3, 3]

    def project(X):
        pc = R.T @ (X - C)
        if pc[2] >= -1e-9:
            return None
        return 256.0 * pc[0] / (-pc[2]) + 256.0, -256.0 * pc[1] / (-pc[2]) + 256.0, -pc[2]

    # distance transform to the observed lamp pixels (in pixels)
    dt = cv2.distanceTransform((~lamp).astype(np.uint8), cv2.DIST_L2, 5)

    def land(X):
        pr = project(X)
        if pr is None:
            return None
        u, v, d = pr
        if not (0 <= u < 512 and 0 <= v < 512):
            return None
        return u, v, d, float(dt[int(round(v)), int(round(u))])

    pts = [land(X) for X in emitters]
    Acent = ckA["centers"].numpy()[moved].astype(np.float64)
    Bcent = ckB["centers"].numpy()[moved].astype(np.float64)
    Ascl = ckA["scales"][moved].double().mean(1).numpy()
    Bscl = ckB["scales"][moved].double().mean(1).numpy()
    Aproj = [land(X) for X in Acent]
    Bproj = [land(X) for X in Bcent]

    def summarize(proj, scl):
        d = [p[3] for p in proj if p is not None]
        inside = sum(1 for p in proj if p is not None and p[3] == 0)
        return {"n": len(proj), "n_valid": len(d), "n_on_lamp": int(inside),
                "dist_px_median": float(np.median(d)) if d else None,
                "dist_px_mean": float(np.mean(d)) if d else None,
                "dist_px": d}
    sumA, sumB = summarize(Aproj, Ascl), summarize(Bproj, Bscl)
    sumP = summarize(pts, None)

    # ---- overlay
    g = np.clip(np.log1p(obs) / np.log1p(max(obs.max(), 1.0)), 0, 1)
    img = (g * 255).astype(np.uint8); img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    img[lamp] = (0.4 * img[lamp] + 0.6 * np.array([255, 200, 0])).astype(np.uint8)
    for (u, v, d, dist) in pts:
        cv2.drawMarker(img, (int(round(u)), int(round(v))), (0, 255, 0),
                       cv2.MARKER_CROSS, 14, 2)
    for k in range(len(Aproj)):
        pr = Aproj[k]
        if pr is None or not (0 <= pr[0] < 512 and 0 <= pr[1] < 512):
            continue
        u, v, d = pr[0], pr[1], pr[2]
        r = max(2, int(round(256.0 * Ascl[k] / d)))
        cv2.circle(img, (int(round(u)), int(round(v))), r, (255, 0, 0), 1)
        cv2.drawMarker(img, (int(round(u)), int(round(v))), (255, 0, 0),
                       cv2.MARKER_TILTED_CROSS, 8, 1)
    for k in range(len(Bproj)):
        pr = Bproj[k]
        if pr is None or not (0 <= pr[0] < 512 and 0 <= pr[1] < 512):
            continue
        u, v, d = pr[0], pr[1], pr[2]
        r = max(2, int(round(256.0 * Bscl[k] / d)))
        cv2.circle(img, (int(round(u)), int(round(v))), r, (0, 0, 255), 2)
        cv2.drawMarker(img, (int(round(u)), int(round(v))), (0, 0, 255),
                       cv2.MARKER_TILTED_CROSS, 10, 2)
    cv2.putText(img, f"{name}  observed=lamp px {int(lamp.sum())}  green=7 emitters  blue=A  red=B",
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    png = os.path.join(OUT, "overlay_0019.png")
    cv2.imwrite(png, img)

    rep = {"view": name, "n_lamp_px": int(lamp.sum()),
           "background_paths": int(bgp.sum()), "lamp_paths": int(sel.sum()),
           "hit_fraction_A": hit_A, "hit_fraction_B": hit_B,
           "share_A": share_A, "share_B": share_B,
           "total_rel_change_A_to_B": total_AB, "moved_rel_change_A_to_B": moved_AB,
           "points": sumP, "A_centres": sumA, "B_centres": sumB,
           "emitters": emitters.tolist(), "moved_index": moved.tolist(),
           "overlay": png}
    json.dump(rep, open(os.path.join(OUT, "lamp_check.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in rep.items()
                      if k not in ("points", "A_centres", "B_centres", "emitters")}, indent=1))
    print("points:", {k: v for k, v in sumP.items() if k != "dist_px"})
    print("A centres:", {k: v for k, v in sumA.items() if k != "dist_px"})
    print("B centres:", {k: v for k, v in sumB.items() if k != "dist_px"})
    print("wrote", png)


if __name__ == "__main__":
    main()
