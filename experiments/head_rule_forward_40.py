"""§4.40: frozen-object forward comparison on Head under the rule-built light.

The Head NeRF endpoint (step-2319) is frozen.  Sixteen training views are
rendered twice with the same sampling: (a) the endpoint's own NeRF emitter
(reference) and (b) the image-built 4608-Gaussian light (3 near + shell,
depth-2 query).  Foreground and ordinary-background sRGB PSNR/MAE against the
observed training images are reported.  Test views are not used.
"""
import json, os, sys
import cv2, numpy as np, torch, yaml
from pathlib import Path
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/head_in_staircase_v2_rotated"
CFG = REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml"
LIGHT = r"D:/projPaperNew/results/head_rule_light_40/head_rule_light.pt"
OUT = r"D:/projPaperNew/results/head_rule_light_40"
FRAMES = [0, 10, 18, 27, 36, 44, 55, 64, 73, 82, 90, 99, 108, 117, 135, 152]
SPP = 64


def srgb(x):
    lim = 0.0031308
    return np.clip(np.where(x > lim, 1.055 * np.maximum(x, 0) ** (1 / 2.4) - 0.055, 12.92 * x), 0, 1)


def psnr(a, b, m):
    se = ((a[m] - b[m]) ** 2).mean()
    return float(10 * np.log10(1 / max(se, 1e-12)))


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; env = scene.environment(); dm = pipeline.datamanager; rot = pipeline.rotater
    s = float(pipeline.scene_scale)
    train_files = [os.path.basename(str(x))
                   for x in dm.train_dataset._dataparser_outputs.image_filenames]
    ck = torch.load(LIGHT, map_location="cpu", weights_only=False)
    gs = GaussianEnv(*(ck[k].double().to("cuda") for k in
                       ("centers", "scales", "quats", "opacities", "sh")))
    ix = AngularIndex(gs, (0., 0., 0.), 1.5, 0.6, support="sigma3")
    qcfg = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                       candidate_k=min(ix.k_bin, max(64, ix.k_req)))

    def render_set():
        rows = []
        for j in FRAMES:
            img = cv2.imread(os.path.join(DATA, "images", train_files[j]), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
            m = cv2.imread(os.path.join(DATA, "masks", train_files[j].replace(".exr", ".png")),
                           cv2.IMREAD_UNCHANGED)[:, :, 0] > 128
            sensor = dm.mi_train_sensor_generator(j)
            if rot is not None:
                rot.apply_sdf_scene(scene, j); rot.apply_mi_sensor(sensor, j)
            pred = np.asarray(render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=256, seed=0)[..., :3]).astype(np.float32)
            a, b = srgb(pred), srgb(img)
            fg = psnr(a, b, m); bg = psnr(a, b, ~m)
            rows.append({"j": j, "fg_psnr": fg, "bg_psnr": bg,
                         "fg_mae": float(np.abs(pred[m] - img[m]).mean()),
                         "bg_mae": float(np.abs(pred[~m] - img[~m]).mean()),
                         "fg_mean_pred": float(pred[m].mean()), "fg_mean_obs": float(img[m].mean()),
                         "bg_mean_pred": float(pred[~m].mean()), "bg_mean_obs": float(img[~m].mean())})
        return rows

    ref = render_set()
    env.set_gs(gs, qcfg, s, ix)
    new = render_set()
    env.set_gs(None, None, s, None)
    def agg(rows):
        return {k: float(np.mean([r[k] for r in rows])) for k in
                ("fg_psnr", "bg_psnr", "fg_mae", "bg_mae", "fg_mean_pred", "fg_mean_obs", "bg_mean_pred", "bg_mean_obs")}
    rep = {"frames": FRAMES, "spp": SPP, "reference": agg(ref), "rule_light": agg(new),
           "per_frame": [{"j": r["j"], "ref": r, "new": n} for r, n in zip(ref, new)]}
    rep["delta_fg_psnr"] = rep["rule_light"]["fg_psnr"] - rep["reference"]["fg_psnr"]
    rep["delta_bg_psnr"] = rep["rule_light"]["bg_psnr"] - rep["reference"]["bg_psnr"]
    json.dump(rep, open(os.path.join(OUT, "forward.json"), "w"), indent=2)
    print(json.dumps({k: rep[k] for k in ("reference", "rule_light", "delta_fg_psnr", "delta_bg_psnr")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
