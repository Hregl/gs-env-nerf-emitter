import os, sys
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main")
import yaml
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = (REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320"
       "/sdf-nerfacto/v1/eval_config.yml")
OUT = r"D:/projPaperNew/results/teapot_bc_regions_seed1"
FRAMES = [45, 55, 65, 75, 90, 100, 110, 120]
def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from pathlib import Path
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.datamanager.dataparser.load_mask = False
    cfg.pipeline.model.eval_use_mask = False
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    dm = pipeline.datamanager
    rot = pipeline.rotater
    os.makedirs(OUT, exist_ok=True)
    for j in FRAMES:
        sensor = dm.mi_train_sensor_generator(j)
        if rot is not None:
            rot.apply_sdf_scene(scene, j)
            rot.apply_mi_sensor(sensor, j)
        os.environ["HL_DUMP"] = os.path.join(OUT, f"dump_{j:03d}_")
        render_aggregate(scene, sensor=sensor, spp=1, spp_per_batch=1, seed=1)
        os.environ.pop("HL_DUMP", None)
        print("dumped", j, flush=True)
if __name__ == "__main__":
    main()
