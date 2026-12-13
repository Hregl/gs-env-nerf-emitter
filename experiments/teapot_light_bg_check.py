"""§4.9 check 2: the capture light on the background, per rotation group.

For training frames (validated path: rotate the light and sensor per frame) and
held-out frames (rotation taken from transforms.json), sample every 8th pixel,
query the frozen GS light at the actual camera rays, and compare with the
linear HDR image.  Reports, per frame: predicted/observed integral ratio and
mean luminance residual separately for the lamp region and the ordinary
background, plus the lamp centroid offset (pixels).

Outputs: results/teapot_light_bg/{summary.json, frames.json}
"""
import json
import os

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np
import torch
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = (REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320"
       "/sdf-nerfacto/v1/eval_config.yml")
LIGHT = r"D:/projPaperNew/results/teapot_light_estimate_s16/snap_2000.pt"
OUT = r"D:/projPaperNew/results/teapot_light_bg"
STRIDE = 8
LAMP_THR = 20.0


def load_exr(p):
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    return im[..., :3][..., ::-1].astype(np.float32)


def main():
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from pathlib import Path
    from nerfstudio.utils.eval_utils import eval_setup
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    from gs_env.query import query_indexed

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment()
    env.set_guiding_weight(mi.Float(1.0))
    s = float(pipeline.scene_scale)
    dm = pipeline.datamanager
    rot = pipeline.rotater
    train_files = [os.path.basename(str(x))
                   for x in dm.mi_train_dataset._dataparser_outputs.image_filenames]
    eval_files = [os.path.basename(str(x))
                  for x in dm.eval_dataset._dataparser_outputs.image_filenames]
    tr = json.load(open(os.path.join(DATA, "transforms.json")))
    rot_by_file = {os.path.basename(f["file_path"]): float(f.get("rotation", 0.0))
                   for f in tr["frames"]}

    ck = torch.load(LIGHT, map_location="cpu", weights_only=False)
    gs = GaussianEnv(*(ck[k].double().to("cuda") for k in
                       ("centers", "scales", "quats", "opacities", "sh")))
    ix = AngularIndex(gs, (0.0, 0.0, 0.0), 1.5, 0.6, support="sigma3")
    qcfg = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                       candidate_k=min(ix.k_bin, max(64, ix.k_req)))

    def to_gl(o, d):
        inv = env.world_transform().inverse()
        p = inv.transform_affine(mi.Point3f(*[o[:, c].astype(np.float32) for c in range(3)]))
        dv = inv.transform_affine(mi.Vector3f(*[d[:, c].astype(np.float32) for c in range(3)]))
        p_gl = np.stack([np.asarray(p.z), np.asarray(p.x), np.asarray(p.y)], 1).astype(np.float64)
        d_gl = np.stack([np.asarray(dv.z), np.asarray(dv.x), np.asarray(dv.y)], 1).astype(np.float64)
        p_gl = (p_gl * 2 - 1) * s
        d_gl /= np.maximum(np.linalg.norm(d_gl, axis=1, keepdims=True), 1e-12)
        return p_gl, d_gl

    def measure(sensor, name):
        img = load_exr(os.path.join(DATA, "images", name))
        mask = cv2.imread(os.path.join(DATA, "masks", name.replace(".exr", ".png")),
                          cv2.IMREAD_UNCHANGED)[..., 0] > 128
        lum = img.mean(-1)
        bg = ~mask
        ly, lx = np.nonzero(bg & (lum > LAMP_THR))
        if len(ly) > 4000:
            sel = np.arange(0, len(ly), max(1, len(ly) // 4000))
            ly, lx = ly[sel], lx[sel]
        yy, xx = np.mgrid[0:512:STRIDE, 0:512:STRIDE]
        yy, xx = yy.ravel(), xx.ravel()
        keep = bg[yy, xx] & (lum[yy, xx] <= LAMP_THR)
        yy, xx = yy[keep], xx[keep]
        yy = np.concatenate([yy, ly]); xx = np.concatenate([xx, lx])
        pos = mi.Point2f(((xx + 0.5) / 512.0).astype(np.float32),
                         ((yy + 0.5) / 512.0).astype(np.float32))
        rays, _ = sensor.sample_ray(0.0, 0.0, pos, mi.Point2f(0.5, 0.5))
        o = np.asarray(rays.o).reshape(-1, 3).astype(np.float32)
        d = np.asarray(rays.d).reshape(-1, 3).astype(np.float32)
        p_gl, d_gl = to_gl(o, d)
        outs = []
        for st in range(0, len(p_gl), 20000):
            en = min(st + 20000, len(p_gl))
            with torch.no_grad():
                outs.append(query_indexed(gs, torch.tensor(p_gl[st:en]).double().cuda(),
                                          torch.tensor(d_gl[st:en]).double().cuda(),
                                          ix, cfg=qcfg).cpu().numpy())
        pred = np.concatenate(outs, 0)
        obs = img[yy, xx]
        pl, ol = pred.mean(-1), obs.mean(-1)
        lamp = ol > LAMP_THR
        rest = ~lamp
        out = {"file": name, "n_bg": int(len(ol)), "n_lamp": int(lamp.sum()),
               "lamp_ratio": float(pl[lamp].sum() / max(ol[lamp].sum(), 1e-9)) if lamp.any() else None,
               "lamp_mean_pred": float(pl[lamp].mean()) if lamp.any() else None,
               "lamp_mean_obs": float(ol[lamp].mean()) if lamp.any() else None,
               "lamp_resid": float((pl[lamp] - ol[lamp]).mean()) if lamp.any() else None,
               "rest_ratio": float(pl[rest].sum() / max(ol[rest].sum(), 1e-9)),
               "rest_mean_pred": float(pl[rest].mean()), "rest_mean_obs": float(ol[rest].mean()),
               "rest_resid": float((pl[rest] - ol[rest]).mean())}
        if lamp.sum() > 4:
            def centroid(w):
                return np.array([(w * xx)[lamp].sum(), (w * yy)[lamp].sum()]) / w[lamp].sum()
            cp = centroid(np.maximum(pl, 0)); co = centroid(np.maximum(ol, 0))
            out["lamp_centroid_offset_px"] = float(np.linalg.norm(cp - co))
            out["lamp_centroid_pred"] = cp.tolist(); out["lamp_centroid_obs"] = co.tolist()
        return out

    rows = []
    # training frames: validated rotation path
    for group, frames in {0: [0, 10, 20, 30], 90: [45, 55, 65, 75],
                          180: [90, 100, 110, 120], 270: [135, 145, 155, 165]}.items():
        for j in frames:
            sensor = dm.mi_train_sensor_generator(j)
            if rot is not None:
                rot.apply_sdf_scene(scene, j)
                rot.apply_mi_sensor(sensor, j)
            r = measure(sensor, train_files[j])
            r.update({"split": "train", "index": j, "group": group})
            rows.append(r)
            print("train", group, j, r["lamp_ratio"], r["rest_ratio"], flush=True)
    # held-out frames, rotation from transforms.json
    first_of = {0: 0, 90: 45, 180: 90, 270: 135}
    for k in [0, 1, 3, 5, 10, 15]:
        name = eval_files[k]
        r0 = rot_by_file.get(name, 0.0)
        j = first_of.get(int(r0) % 360, 0)
        sensor = pipeline.get_mi_sensor(dm.eval_dataset.cameras, k)
        if rot is not None:
            rot.apply_sdf_scene(scene, j)
            rot.apply_mi_sensor(sensor, j)
        r = measure(sensor, name)
        r.update({"split": "test", "index": k, "group": int(r0)})
        rows.append(r)
        print("test", k, name, r0, r["lamp_ratio"], r["rest_ratio"], flush=True)
    json.dump(rows, open(os.path.join(OUT, "frames.json"), "w"), indent=2)
    summary = {}
    for split in ("train", "test"):
        for g in (0, 90, 180, 270):
            v = [r for r in rows if r["split"] == split and r["group"] == g]
            if not v:
                continue
            lamp = [r for r in v if r.get("lamp_ratio") is not None]
            summary[f"{split}_{g}"] = {
                "n": len(v),
                "lamp_ratio_mean": float(np.mean([r["lamp_ratio"] for r in lamp])) if lamp else None,
                "rest_ratio_mean": float(np.mean([r["rest_ratio"] for r in v])),
                "rest_resid_mean": float(np.mean([r["rest_resid"] for r in v])),
                "lamp_offset_mean": float(np.mean([r["lamp_centroid_offset_px"] for r in lamp]))
                if lamp and all("lamp_centroid_offset_px" in r for r in lamp) else None}
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
