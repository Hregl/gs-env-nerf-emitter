import os, sys, json
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main")
import numpy as np, yaml
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = (REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320"
       "/sdf-nerfacto/v1/eval_config.yml")
PAIRS = r"D:/projPaperNew/results/teapot_matched/pairs.npz"
CENT = r"D:/projPaperNew/results/teapot_bc_regions/region_points.npz"
seed = int(sys.argv[1]); spp = int(sys.argv[2]); outdir = sys.argv[3]
FRAMES = [45, 55, 65, 75, 90, 100, 110, 120]
def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from pathlib import Path
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.datamanager.dataparser.load_mask = False
    cfg.pipeline.model.eval_use_mask = False
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; dm = pipeline.datamanager; rot = pipeline.rotater
    d = np.load(PAIRS); cent = np.load(CENT)["centroids"]
    reg = ((d["p90"][:,None,:]-cent[None,:,:])**2).sum(-1).argmin(1)
    m = (reg==2)|(reg==5)
    pix = {}
    for j,y,x in zip(d["j90"][m], d["y90"][m], d["x90"][m]): pix.setdefault(int(j),set()).add((int(x),int(y)))
    for j,y,x in zip(d["j180"][m], d["y180"][m], d["x180"][m]): pix.setdefault(int(j),set()).add((int(x),int(y)))
    os.makedirs(outdir, exist_ok=True)
    for j in FRAMES:
        arr = np.array(sorted(pix.get(j,[])), np.int64)
        pf = os.path.join(outdir, f"pixels_{j:03d}.npy"); np.save(pf, arr)
        sensor = dm.mi_train_sensor_generator(j)
        if rot is not None:
            rot.apply_sdf_scene(scene, j); rot.apply_mi_sensor(sensor, j)
        os.environ["HL_DUMP_PIXELS"] = pf
        os.environ["HL_DUMP"] = os.path.join(outdir, f"dump_{j:03d}_")
        render_aggregate(scene, sensor=sensor, spp=spp, spp_per_batch=spp, seed=seed)
        os.environ.pop("HL_DUMP", None); os.environ.pop("HL_DUMP_PIXELS", None)
        print("dumped", j, len(arr), flush=True)
if __name__ == "__main__":
    main()
