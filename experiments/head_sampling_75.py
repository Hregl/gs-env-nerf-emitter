"""§4.75 A/B sampling arms: render one frame at the given spp and save the
foreground luminance for the convergence and gradient comparisons.

Run with GS_NEAR_MIS=1 for arm B; the arm label comes from --tag.
"""
import argparse, os, sys, time
import cv2, numpy as np, yaml
from pathlib import Path

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
LIGHT = r"D:/projPaperNew/results/head_build_180/lp/head_redistributed.pt"
OUT = r"D:/projPaperNew/results/head_sampling_75"
STEM = "0016"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--spp", default="64")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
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
    m = batch["mask"].detach().cpu().numpy()[..., 0] > 0.5
    for spp in [int(x) for x in args.spp.split(",") if x]:
        t0 = time.time()
        img = render_aggregate(pipeline.sdf_scene, sensor=sensor, spp=spp, spp_per_batch=64,
                               power_of_two=False, seed=1, params=pipeline.params)
        dt = time.time() - t0
        prgb = np.asarray(img, dtype=np.float32)[..., :3]
        lum = prgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        np.save(os.path.join(OUT, f"{args.tag}_{spp}.npy"), lum.astype(np.float32))
        print("%s spp %4d wall %.1f s fg mean %.6f" % (args.tag, spp, dt, float(lum[m].mean())), flush=True)
    np.save(os.path.join(OUT, "mask.npy"), m)
    print("DONE")


if __name__ == "__main__":
    main()
