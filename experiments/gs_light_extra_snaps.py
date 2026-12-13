"""§3.6 supplementary forward pass for the 5k and 2k sampled snapshots.

Same protocol as gs_light_forward_compare36.py: five held-out views at spp 64,
seed 0, frozen step-1999 object; lamp/rest/all background HDR MAE, official
foreground PSNR; weighted incident RGB on the common training surface paths.

Usage: python experiments/gs_light_extra_snaps.py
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
OUT = r"D:/projPaperNew/results/teapot_light_estimate_s16"
ARMS = {"s16_5k": os.path.join(OUT, "snap_5000.pt"), "s16_2k": os.path.join(OUT, "snap_2000.pt")}
VIEWS = 5


def main():
    import drjit as dr
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(CKPTS); cfg.load_step = 1999
    cfg.pipeline.env_map_path = None; cfg.pipeline.gs_env_checkpoint = None
    cfg.pipeline.datamanager.dataparser.load_mask = True
    cfg.pipeline.model.eval_use_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment(); env.set_guiding_weight(mi.Float(1.0))
    s = float(pipeline.scene_scale)
    dm = pipeline.datamanager
    cams = dm.eval_dataset.cameras
    eval_files = [os.path.basename(str(x)) for x in dm.eval_dataset._dataparser_outputs.image_filenames]
    batches = {int(b["image_idx"]): b for _, b in dm.fixed_indices_eval_dataloader}

    arms = {}
    for name, path in ARMS.items():
        c = torch.load(path, map_location="cpu", weights_only=False)
        g = GaussianEnv(*(c[k].double().to("cuda") for k in
                          ("centers", "scales", "quats", "opacities", "sh")))
        ix = AngularIndex(g, (0.0, 0.0, 0.0), 1.5, 0.6, support="sigma3")
        qc = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                         candidate_k=min(ix.k_bin, max(64, ix.k_req)))
        arms[name] = (g, qc, ix)

    def use(a):
        g, qc, ix = arms[a]; env.set_gs(g, qc, s, ix)

    def official_psnr(pred, batch):
        out = {"rgb": torch.as_tensor(pred, dtype=torch.float32, device=pipeline.device)}
        m, _ = pipeline.model.get_image_metrics_and_images(out, batch)
        return float(m["psnr"])

    res = {a: {"views": {}} for a in arms}
    for a in arms:
        use(a)
        for k in range(VIEWS):
            name = eval_files[k]
            o = cv2.imread(os.path.join(DATA, "images", name), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
            m = cv2.imread(os.path.join(DATA, "masks", name.replace(".exr", ".png")),
                           cv2.IMREAD_UNCHANGED)[:, :, 0] > 128
            obs = o.mean(-1); bg = ~m; lamp = bg & (obs > 20.0); rest = bg & ~lamp
            sensor = pipeline.get_mi_sensor(cams, k)
            im = np.asarray(render_aggregate(scene, sensor=sensor, spp=64, spp_per_batch=64,
                                             seed=0))[..., :3].astype(np.float32)
            row = {"lamp_mae": float(np.abs(im[lamp].mean(-1) - obs[lamp]).mean()) if lamp.any() else None,
                   "rest_mae": float(np.abs(im[rest].mean(-1) - obs[rest]).mean()),
                   "bg_mae": float(np.abs(im[bg].mean(-1) - obs[bg]).mean()),
                   "fg_psnr": official_psnr(im, batches[k])}
            res[a]["views"][name] = row
            print(a, name, {kk: (None if vv is None else round(vv, 3)) for kk, vv in row.items()}, flush=True)

    tpaths = []
    for v in range(5):
        sensor = pipeline.get_mi_sensor(dm.mi_train_dataset.cameras, v)
        pre = os.path.join(OUT, f"pathsx_{v:02d}_")
        for f in os.listdir(OUT):
            if f.startswith(f"pathsx_{v:02d}_") and f.endswith(".npz"):
                os.remove(os.path.join(OUT, f))
        os.environ["HL_DUMP"] = pre
        render_aggregate(scene, sensor=sensor, spp=1, spp_per_batch=1, seed=0)
        os.environ.pop("HL_DUMP", None)
        files = [os.path.join(OUT, f) for f in sorted(os.listdir(OUT))
                 if f.startswith(f"pathsx_{v:02d}_") and f.endswith(".npz")]
        P, W, WT = [], [], []
        for f in files:
            with np.load(f) as z:
                P.append(z["p"]); W.append(z["wi"]); WT.append(z["w"])
        P = np.concatenate(P, 0).astype(np.float64); W = np.concatenate(W, 0).astype(np.float64)
        WT = np.concatenate(WT, 0).astype(np.float64)
        ins = ((P >= 0) & (P <= 1)).all(1)
        tpaths.append((P[ins], W[ins], WT[ins]))

    def eval_light(a, P, W):
        use(a)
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

    rep = {"arms": {}}
    for a in arms:
        tot = 0.0; num = np.zeros(3)
        for P, W, WT in tpaths:
            wgt = WT.mean(1)
            L = eval_light(a, P, W)
            num += (wgt[:, None] * L).sum(0); tot += float(wgt.sum())
        inc = (num / tot).tolist()
        vs = res[a]["views"].values()
        lamp = [v["lamp_mae"] for v in vs if v["lamp_mae"] is not None]
        rep["arms"][a] = {"views": res[a]["views"], "incident_rgb": inc,
                          "mean": {"lamp_mae": float(np.mean(lamp)) if lamp else None,
                                   "rest_mae": float(np.mean([v["rest_mae"] for v in vs])),
                                   "bg_mae": float(np.mean([v["bg_mae"] for v in vs])),
                                   "fg_psnr": float(np.mean([v["fg_psnr"] for v in vs]))}}
        print(a, "incident", np.round(inc, 4), "means",
              {k: (None if v is None else round(v, 4)) for k, v in rep["arms"][a]["mean"].items()}, flush=True)
    json.dump(rep, open(os.path.join(OUT, "forward_extra_snaps.json"), "w"), indent=2)
    print("wrote", os.path.join(OUT, "forward_extra_snaps.json"))


if __name__ == "__main__":
    main()
