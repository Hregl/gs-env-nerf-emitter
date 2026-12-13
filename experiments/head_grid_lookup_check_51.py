import os, yaml, numpy as np, torch
from pathlib import Path
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1"); os.environ.setdefault("PYTHONUTF8", "1")
import mitsuba as mi
mi.set_variant("cuda_ad_rgb")
from nerfstudio.utils.eval_utils import eval_setup
from scipy import ndimage
CFG = r"D:/projPaperNew/third_party/nerf-emitter-main/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
CK = r"D:/projPaperNew/third_party/nerf-emitter-main/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/nerfstudio_models/step-000002319.ckpt"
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
sdf_shape = pipeline.sdf_object
ck = torch.load(CK, map_location="cpu", weights_only=False)["pipeline"]
sdf_vol = np.asarray(ck["SamplingIntegrator.sdf.data"], dtype=np.float32)[..., 0]
alb_vol = np.asarray(ck["diffuse-bsdf.reflectance.volume.data"], dtype=np.float32)
print("sdf", sdf_vol.shape, sdf_vol.min(), sdf_vol.max(), "alb", alb_vol.shape)
sdf_tex = mi.load_dict({"type": "volume", "volume": {"type": "gridvolume", "data": mi.TensorXf(sdf_vol[..., None])}})
cam = pipeline.datamanager.eval_dataset.cameras
sensor = pipeline.get_mi_sensor(cam, 0, filter_type="box")
N = 512
yy, xx = np.mgrid[0:N, 0:N]
pos = np.stack([((xx.ravel() + .5) / N), ((yy.ravel() + .5) / N)], -1).astype(np.float32)
ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5), mi.Point2f(pos[:, 0], pos[:, 1]),
                           mi.Point2f(0.5, 0.5), mi.Bool(True))
pi = sdf_shape.ray_intersect_preliminary(ray, active=mi.Bool(True))
t = np.asarray(pi.t).reshape(N, N); hit = np.isfinite(t) & (t > 0)
si = sdf_shape.compute_surface_interaction(ray, pi.t)
P = np.asarray(si.p).reshape(N, N, 3)
Pv = P.reshape(-1, 3); Pv = Pv[np.isfinite(Pv).all(1)]; print("p range", Pv.min(0), Pv.max(0))
sv = np.asarray(sdf_tex.eval(si)).reshape(N, N, -1)[..., 0]
print("sdf texture at hits: mean %.6f absmean %.6f p99abs %.6f" % (sv[hit].mean(), np.abs(sv[hit]).mean(), np.percentile(np.abs(sv[hit]), 99)))
# numpy trilinear candidates vs mitsuba
def tri(vol, q):
    return ndimage.map_coordinates(vol, q.T, order=1, mode="nearest")
import itertools
best=[]
for perm in itertools.permutations(range(3)):
    for scale in (256.0, 255.0):
        for off in (-0.5, 0.0, 0.5):
            q = P.reshape(-1, 3)[:, list(perm)] * scale + off
            v = tri(sdf_vol, np.clip(q, 0, 255)).reshape(N, N)
            d = float(np.abs(v[hit] - sv[hit]).mean())
            best.append((d, perm, scale, off, float(v[hit].mean())))
best.sort()
for b in best[:6]:
    print("perm", b[1], "scale", b[2], "off", b[3], "diff", b[0], "mean", b[4])
