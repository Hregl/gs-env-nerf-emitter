"""§4.75 reading 2: base-color gradient at fixed spp, for the equal-time
comparison against a high-spp reference gradient.

Renders one frame, computes the foreground photometric L2 loss against the
observation, backprops, and saves the diffuse reflectance volume gradient
(per-voxel luminance of the 3-channel gradient) plus its scalar summary.
"""
import argparse, os, sys, time
import cv2, numpy as np, yaml
from pathlib import Path

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
LIGHT = r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
OUT = r"D:/projPaperNew/results/head_sampling_75"
STEM = "0016"
KEY = "diffuse-bsdf.reflectance.volume.data"
W_LUM = np.array([0.2126, 0.7152, 0.0722], np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--spp", type=int, required=True)
    ap.add_argument("--seeds", type=int, default=1)
    args = ap.parse_args()
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import drjit as dr
    sys.path.insert(0, r"D:/projPaperNew/tools")
    import head_gs_bounded_eval  # noqa
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.gs_env_checkpoint = Path(LIGHT)
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    dm = pipeline.datamanager; rot = pipeline.rotater
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    j = next(j for j in range(len(files)) if files[j][:-4] == STEM)
    sensor = dm.mi_train_sensor_generator(j); batch = dm.cached_train[j]
    idx = int(batch.get("image_idx", j))
    rot.apply_sdf_scene(pipeline.sdf_scene, idx); rot.apply_mi_sensor(sensor, idx)
    obs = batch["image"].float().numpy()
    m = (batch["mask"].detach().cpu().numpy()[..., 0] > 0.5).astype(np.float32)
    H, W = obs.shape[:2]
    t0 = time.time()
    grad_sum = None
    loss_mean = 0.0
    for s in range(args.seeds):
        dr.set_grad(pipeline.params[KEY], 0.0)
        img = render_aggregate(pipeline.sdf_scene, sensor=sensor, spp=args.spp, spp_per_batch=args.spp,
                               power_of_two=False, seed=1 + s, params=pipeline.params)
        pred = img[..., :3]
        mt = mi.TensorXf(m[..., None].astype(np.float32))
        obs_t = mi.TensorXf(obs[..., :3].astype(np.float32))
        diff = (pred - obs_t) ** 2 * mt
        loss = dr.mean(diff)
        dr.backward(loss)
        loss_mean += float(loss[0]) / args.seeds
        g = dr.grad(pipeline.params[KEY]).torch().cpu().numpy() @ W_LUM
        grad_sum = g if grad_sum is None else grad_sum + g
    t1 = time.time()
    lum_grad = grad_sum / args.seeds
    np.save(os.path.join(OUT, f"grad_{args.tag}.npy"), lum_grad.astype(np.float32))
    nz = np.abs(lum_grad)
    print("%s spp %d seeds %d wall %.1f s loss %.6f |grad| mean %.6e max %.6e l2 %.6e" % (
        args.tag, args.spp, args.seeds, t1 - t0, loss_mean, float(nz.mean()), float(nz.max()),
        float(np.sqrt((lum_grad ** 2).sum()))), flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
