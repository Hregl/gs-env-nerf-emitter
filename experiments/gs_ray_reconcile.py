"""§3.6 same-ray reconciliation: dump entry vs sensor entry.

For one view in each light-rotation group (0/90/180/270) we take the observed
lamp pixels and ordinary background pixels, and for each pixel build the same
ray through two independent entries:

  A (dump):   the renderer's background path (px,py) -> p_dump, wi_dump
              transformed by the estimator's dump pipeline:
                  p_gl = ((2 * inv(p) - 1) * s, permuted)
                  d_gl = inv(-wi)   (the dump's wi is minus the ray direction)
  B (sensor): sensor.sample_ray at the pixel centre -> o, d
              transformed by the sampled estimator's sensor pipeline:
                  p_gl = ((2 * inv(o) - 1) * s, permuted)
                  d_gl = inv(d)     (the sensor's d is already the ray direction)

Checks, per pixel: origin difference, direction dot (must be ~ +1, a sign error
would give -1), and the radiance of the same known light queried at both GL
rays (A vs B).  This catches direction/rotation mistakes before any PSNR.

Usage: python experiments/gs_ray_reconcile.py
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
LIGHT = r"D:/projPaperNew/results/teapot_geom_from_images_est.pt"
OUT = r"D:/projPaperNew/results/teapot_ray_reconcile"
VIEWS = (0, 50, 90, 140)  # one view per rotation group


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    os.makedirs(OUT, exist_ok=True)
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    from gs_env.query import query_indexed

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(CKPTS); cfg.load_step = 1999
    cfg.pipeline.env_map_path = None; cfg.pipeline.gs_env_checkpoint = None
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment(); env.set_guiding_weight(mi.Float(1.0))
    s = float(pipeline.scene_scale)
    dm = pipeline.datamanager; rot = pipeline.rotater
    train_files = [os.path.basename(str(x))
                   for x in dm.train_dataset._dataparser_outputs.image_filenames]

    ck = torch.load(LIGHT, map_location="cpu", weights_only=False)
    gs = GaussianEnv(*(ck[k].double().to("cuda") for k in
                       ("centers", "scales", "quats", "opacities", "sh")))
    ix = AngularIndex(gs, (0.0, 0.0, 0.0), 1.5, 0.6, support="sigma3")
    qcfg = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                       candidate_k=min(ix.k_bin, max(64, ix.k_req)))

    def to_gl(p, d, sensor_style):
        inv = env.world_transform().inverse()
        w = (-d) if not sensor_style else d
        pp = inv.transform_affine(mi.Point3f(*[p[:, c].astype(np.float32) for c in range(3)]))
        dd = inv.transform_affine(mi.Vector3f(*[w[:, c].astype(np.float32) for c in range(3)]))
        p_gl = np.stack([np.asarray(pp.z), np.asarray(pp.x), np.asarray(pp.y)], 1).astype(np.float64)
        d_gl = np.stack([np.asarray(dd.z), np.asarray(dd.x), np.asarray(dd.y)], 1).astype(np.float64)
        p_gl = (p_gl * 2 - 1) * s
        d_gl /= np.maximum(np.linalg.norm(d_gl, axis=1, keepdims=True), 1e-12)
        return p_gl, d_gl

    rows = []
    for j in VIEWS:
        img = cv2.imread(os.path.join(DATA, "images", train_files[j]), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
        mask = cv2.imread(os.path.join(DATA, "masks", train_files[j].replace(".exr", ".png")),
                          cv2.IMREAD_UNCHANGED)[:, :, 0] > 128
        obs = img.mean(-1)
        # pick pixels: up to 4 lamp pixels (obs > 20) and 4 ordinary background pixels
        lamp_y, lamp_x = np.nonzero((~mask) & (obs > 20.0))
        bg_y, bg_x = np.nonzero((~mask) & (obs > 0.05) & (obs < 0.5))
        sel = []
        rng = np.random.default_rng(0)
        for ys, xs, tag in ((lamp_y, lamp_x, "lamp"), (bg_y, bg_x, "bg")):
            if len(xs) == 0:
                continue
            k = min(4, len(xs))
            idx = rng.choice(len(xs), k, replace=False)
            sel += [(int(ys[i]), int(xs[i]), tag) for i in idx]
        # dump entry for this view
        rot.apply_sdf_scene(scene, j)
        sensor = dm.mi_train_sensor_generator(j)
        rot.apply_mi_sensor(sensor, j)
        pre = os.path.join(OUT, f"dump_{j:03d}_")
        for f in os.listdir(OUT):
            if f.startswith(f"dump_{j:03d}_"):
                os.remove(os.path.join(OUT, f))
        os.environ["HL_DUMP"] = pre
        render_aggregate(scene, sensor=sensor, spp=1, spp_per_batch=1, seed=0)
        os.environ.pop("HL_DUMP", None)
        fs = [os.path.join(OUT, f) for f in sorted(os.listdir(OUT))
              if f.startswith(f"dump_{j:03d}_") and f.endswith(".npz")]
        P, W, PX, PY, ST = [], [], [], [], []
        for f in fs:
            with np.load(f) as z:
                P.append(z["p"]); W.append(z["wi"]); PX.append(z["px"]); PY.append(z["py"]); ST.append(z["strategy"])
        P = np.concatenate(P, 0); W = np.concatenate(W, 0); PX = np.concatenate(PX, 0)
        PY = np.concatenate(PY, 0); ST = np.concatenate(ST, 0)
        for (r, c, tag) in sel:
            m = (PY == r) & (PX == c) & (ST == 4)
            if m.sum() == 0:
                continue
            p_d = P[m][0].astype(np.float64)[None, :]
            w_d = W[m][0].astype(np.float64)[None, :]
            pos = mi.Point2f(np.array([(c + 0.5) / 512.], dtype=np.float32),
                             np.array([(r + 0.5) / 512.], dtype=np.float32))
            rays, _ = sensor.sample_ray(0.0, 0.0, pos, mi.Point2f(0.5, 0.5))
            o_s = np.asarray(rays.o).reshape(-1, 3)[0].astype(np.float64)[None, :]
            d_s = np.asarray(rays.d).reshape(-1, 3)[0].astype(np.float64)[None, :]
            pA, dA = to_gl(p_d, w_d, sensor_style=False)
            pB, dB = to_gl(o_s, d_s, sensor_style=True)
            origin_gap = float(np.linalg.norm(pA[0] - pB[0]))
            dot = float(np.dot(dA[0], dB[0]))
            with torch.no_grad():
                LA = query_indexed(gs, torch.tensor(pA).double().cuda(),
                                   torch.tensor(dA).double().cuda(), ix, cfg=qcfg).cpu().numpy()[0]
                LB = query_indexed(gs, torch.tensor(pB).double().cuda(),
                                   torch.tensor(dB).double().cuda(), ix, cfg=qcfg).cpu().numpy()[0]
            rl = float(np.abs(LA - LB).mean() / max(np.abs(LA).mean(), 1e-9))
            rows.append({"view": int(j), "rot": float(rot.unique_rotations[int(rot.map_rotation_ids(j))]),
                         "pixel": [int(c), int(r)], "tag": tag, "origin_gap": origin_gap,
                         "dir_dot": dot, "rgbA": LA.tolist(), "rgbB": LB.tolist(),
                         "rgb_rel_diff": rl})
            print(f"view {j:3d} rot {rows[-1]['rot']:3.0f} {tag:4s} px({c},{r}) "
                  f"origin_gap {origin_gap:.2e} dot {dot:+.6f} rgbA {np.round(LA,3)} "
                  f"rgbB {np.round(LB,3)} rel {rl:.2e}", flush=True)
    json.dump(rows, open(os.path.join(OUT, "reconcile.json"), "w"), indent=2)
    print("wrote", os.path.join(OUT, "reconcile.json"))


if __name__ == "__main__":
    main()
