"""§4.74 probe 2: manual fg PSNR vs the official metric on the same render."""
import os
import cv2, numpy as np, torch, yaml
from pathlib import Path

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.model.eval_use_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    dm = pipeline.datamanager; rot = pipeline.rotater
    for j in (15, 46):
        sensor = dm.mi_train_sensor_generator(j); batch = dm.cached_train[j]
        idx = int(batch.get("image_idx", j))
        rot.apply_sdf_scene(pipeline.sdf_scene, idx); rot.apply_mi_sensor(sensor, idx)
        img = render_aggregate(pipeline.sdf_scene, sensor=sensor, spp=16, spp_per_batch=16,
                               power_of_two=False, seed=1, params=pipeline.params)
        prgb = np.asarray(img, dtype=np.float32)[..., :3]
        obs = batch["image"].float().numpy()
        H, W = obs.shape[:2]
        if prgb.shape[:2] != (H, W):
            prgb = cv2.resize(prgb, (W, H), interpolation=cv2.INTER_AREA)
        m = batch["mask"].detach().cpu().numpy()[..., 0] > 0.5
        d = srgb(prgb)[m] - srgb(obs[..., :3])[m]
        manual = 10 * np.log10(1.0 / max(float(np.mean(d * d)), 1e-12))
        out = {"rgb": torch.as_tensor(prgb, dtype=torch.float32, device=pipeline.device)}
        metrics, _ = pipeline.model.get_image_metrics_and_images(out, batch)
        # internal values
        gt = batch["image"].to(pipeline.device)
        from nerfstudio.utils.colormaps import linear_to_srgb_torch
        sg = linear_to_srgb_torch(gt).clamp(0, 1)
        sp = linear_to_srgb_torch(out["rgb"])
        print(j, "manual %.3f official %.3f | pred lin max %.3f gt lin max %.3f | "
              "mean|sg-sp| %.5f fg %.5f" % (
                  manual, float(metrics["psnr"]), float(prgb.max()), float(obs.max()),
                  float((sg - sp).abs().mean()), float((sg - sp).abs()[m].mean())))
    print("DONE")


if __name__ == "__main__":
    main()
