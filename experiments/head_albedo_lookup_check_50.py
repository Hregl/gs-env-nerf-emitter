import os, yaml, numpy as np, torch
from pathlib import Path
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1"); os.environ.setdefault("PYTHONUTF8", "1")
import mitsuba as mi
mi.set_variant("cuda_ad_rgb")
from nerfstudio.utils.eval_utils import eval_setup
from scipy import ndimage
CFG = r"D:/projPaperNew/third_party/nerf-emitter-main/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
cfg.pipeline.emitter_xml_path = Path("scenes/emitters/lythwood/scene.xml").resolve()
cfg.pipeline.gs_env_checkpoint = None; cfg.pipeline.env_map_path = None
cfg.pipeline.datamanager.dataparser.test_data = Path("data/instant-ngp/relight_evaluate/head_in_lythwood").resolve()
cfg.pipeline.datamanager.dataparser.load_mask = True
cfg.pipeline.datamanager.mock_zero_rotation = True
cfg.pipeline.datamanager.dataparser.eval_mode = "all"
cfg.pipeline.model.eval_use_mask = True
_, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
scene = pipeline.sdf_scene; sdf = pipeline.sdf_object
params = mi.traverse(scene)
key = "diffuse-bsdf.reflectance.volume.data"
vol = np.asarray(params[key], dtype=np.float32)
print("vol", vol.shape, vol.min(), vol.max(), vol.mean(axis=(0,1,2)))
print("shape bbox", sdf.bbox())
print("vol tex object type?", type(params[key]))
# build the same texture via Mitsuba and evaluate at hit points
tex = mi.load_dict({"type": "volume",
                    "volume": {"type": "gridvolume", "data": mi.TensorXf(vol)}})
bsdf = mi.load_dict({"type": "diffuse", "reflectance": tex})
cam_idx = 0
sensor = pipeline.get_mi_sensor(pipeline.datamanager.eval_dataset.cameras, cam_idx, filter_type="box")
N = 512
yy, xx = np.mgrid[0:N, 0:N]
pos = np.stack([((xx.ravel() + .5) / N), ((yy.ravel() + .5) / N)], -1).astype(np.float32)
ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5), mi.Point2f(pos[:, 0], pos[:, 1]),
                           mi.Point2f(0.5, 0.5), mi.Bool(True))
pi = sdf.ray_intersect_preliminary(ray, active=mi.Bool(True))
t = np.asarray(pi.t).reshape(N, N); hit = np.isfinite(t) & (t > 0)
si = sdf.compute_surface_interaction(ray, pi.t)
P = np.asarray(si.p).reshape(N, N, 3)
print("p min", P.reshape(-1, 3).min(0), "max", P.reshape(-1, 3).max(0))
al = np.asarray(bsdf.eval_diffuse_reflectance(si)).reshape(N, N, 3)
print("mitsuba albedo in hit mean", al[hit].mean(0), "min", al[hit].min(0), "max", al[hit].max(0))
# manual trilinear as in the existing script
qa = np.clip(P.reshape(-1, 3) * vol.shape[0] - 0.5, 0, vol.shape[0] - 1)
am = np.stack([ndimage.map_coordinates(vol[..., c], qa.T, order=1, mode="nearest") for c in range(3)], -1).reshape(N, N, 3)
print("manual albedo in hit mean", am[hit].mean(0))
print("mean abs diff mitsuba-manual", float(np.abs(al[hit] - am[hit]).mean()))
def srgb(x):
    x = np.clip(x, 0, 1); return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
def save(name, a):
    a = a.copy(); a[~hit] = 0
    import cv2
    cv2.imwrite(name, cv2.cvtColor((srgb(a) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
os.makedirs(r"D:/projPaperNew/results/head_material_decomp_50/probe", exist_ok=True)
save(r"D:/projPaperNew/results/head_material_decomp_50/probe/albedo_mitsuba.png", al)
save(r"D:/projPaperNew/results/head_material_decomp_50/probe/albedo_manual.png", am)
np.save(r"D:/projPaperNew/results/head_material_decomp_50/probe/albedo_mitsuba.npy", al)
np.save(r"D:/projPaperNew/results/head_material_decomp_50/probe/p.npy", P)
print("saved")
