"""§4.36: dump frame 5 with the training/eval GS query (depth 2) for validation."""
import os
os.environ["GS_MAX_DEPTH"] = "2"
os.environ["GS_CANDIDATE_K"] = "64"
os.environ["GS_QUERY_CHUNK"] = "8192"
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np, cv2, yaml
from pathlib import Path
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = (REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320"
       "/sdf-nerfacto/v1/eval_config.yml")
OUT = r"D:/projPaperNew/results/teapot_coverage_35"


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.datamanager.dataparser.load_mask = False
    cfg.pipeline.model.eval_use_mask = False
    cfg.pipeline.spp = 16; cfg.pipeline.primal_spp_mult = 1
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; dm = pipeline.datamanager; rot = pipeline.rotater
    j = 5
    sensor = dm.mi_train_sensor_generator(j)
    rot.apply_sdf_scene(scene, j); rot.apply_mi_sensor(sensor, j)
    pre = os.path.join(OUT, "objdump2_005__")
    for f in os.listdir(OUT):
        if f.startswith("objdump2_005_") and f.endswith(".npz"):
            os.remove(os.path.join(OUT, f))
    os.environ["HL_DUMP"] = pre
    img = render_aggregate(scene, sensor=sensor, spp=1, spp_per_batch=1, seed=0)
    os.environ.pop("HL_DUMP", None)
    n = 0
    for f in sorted(os.listdir(OUT)):
        if f.startswith("objdump2_005_") and f.endswith(".npz"):
            with np.load(os.path.join(OUT, f)) as z:
                n += len(z["p"])
    print("dumped paths", n, "image mean", float(np.asarray(img)[..., :3].mean()), flush=True)


if __name__ == "__main__":
    main()
