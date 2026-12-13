import os, yaml, numpy as np, torch
from pathlib import Path
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1"); os.environ.setdefault("PYTHONUTF8", "1")
import mitsuba as mi
mi.set_variant("cuda_ad_rgb")
from nerfstudio.utils.eval_utils import eval_setup
CFG = r"D:/projPaperNew/third_party/nerf-emitter-main/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320/sdf-nerfacto/v1/eval_config.yml"
cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
_, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
print("step", step)
scene = pipeline.sdf_scene; env = scene.environment(); dm = pipeline.datamanager; rot = pipeline.rotater
files = [Path(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
print("train files", len(files), [f.name for f in files[:3]], [f.name for f in files[40:45]])
# rotations per mi train index
rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))]) for j in range(len(files))]
import collections; print("rot counts", collections.Counter(rots))
for j in (0, 4, 15, 26, 37):
    sensor = dm.mi_train_sensor_generator(j); batch = dm.cached_train[j]
    idx = int(batch.get("image_idx", j))
    if rot is not None:
        rot.apply_sdf_scene(scene, idx); rot.apply_mi_sensor(sensor, idx)
    obs = batch["image"].float().numpy()
    print("j", j, "idx", idx, "file", files[j].name, "obs shape", obs.shape, "mean", obs.mean())
    H, W = obs.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    pos = np.stack([((xx.ravel() + .5) / W), ((yy.ravel() + .5) / H)], -1).astype(np.float32)
    ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5), mi.Point2f(pos[:, 0], pos[:, 1]),
                               mi.Point2f(0.5, 0.5), mi.Bool(True))
    si = mi.SurfaceInteraction3f(); si.p = ray.o; si.wi = -ray.d
    pred = np.asarray(env.eval(si)).reshape(H, W, 3)
    mpath = files[j].parent.parent / "masks" / (files[j].stem + ".png")
    import cv2
    m = cv2.imread(str(mpath), cv2.IMREAD_GRAYSCALE)
    if m is None:
        print("  no mask", mpath); continue
    if m.shape != (H, W): m = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA)
    bg = m < 64
    lo = obs.mean(-1); lp = pred.mean(-1)
    print("  bg", bg.mean(), "obs bg mean", lo[bg].mean(), "pred bg mean", lp[bg].mean())
    for thr in (20.0, 40.0):
        core = bg & (lo > thr)
        print("  thr", thr, "core px", int(core.sum()), "obs core mean", lo[core].mean() if core.any() else None,
              "pred core mean", lp[core].mean() if core.any() else None,
              "ratio", (lp[core].mean()/lo[core].mean()) if core.any() else None)
    core = bg & (lo > 20)
    if core.any():
        ker = np.ones((31, 31), np.uint8)
        ring = (cv2.dilate(core.astype(np.uint8), ker) > 0) & bg & (~core)
        print("  ring px", int(ring.sum()), "obs ring mean", lo[ring].mean() if ring.any() else None,
              "pred ring mean", lp[ring].mean() if ring.any() else None)
