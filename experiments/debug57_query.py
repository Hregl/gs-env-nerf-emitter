"""Debug: NeRF emitter query semantics at surface origins vs lamp points."""
import os
import sys
import functools

import numpy as np

os.environ["PYTHONUTF8"] = "1"
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG_GS = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
CFG_NERF = REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml"
LIGHT = r"D:/projPaperNew/results/head_capacity_55/lights/A.pt"
sys.path[:0] = [REPO + "/differentiable-sdf-rendering/python", r"D:/projPaperNew",
                r"D:/projPaperNew/tools", r"D:/projPaperNew/experiments", r"D:/projPaperNew/Head_5_7"]
import mitsuba as mi
mi.set_variant("cuda_ad_rgb")
import yaml
import torch
from pathlib import Path
from nerfstudio.utils.eval_utils import eval_setup
import head_gs_bounded_shell_eval  # noqa
from gs_env import nearfield_50 as nf
from emitters.nerf import NeRFEmitter
from emitters.nerf_emitter_op import nerf_emitter_op
import cross57_lib as L

cfg = yaml.load(open(CFG_GS, encoding="utf-8"), Loader=yaml.Loader)
cfg.vis = "none"
cfg.load_dir = Path(CFG_GS).parent / "nerfstudio_models"
cfg.pipeline.gs_env_checkpoint = Path(LIGHT)
_, pipe, _, step = eval_setup(None, _config=cfg, test_mode="test")
scene = pipe.sdf_scene
env = scene.environment()
rot = pipe.rotater
dm = pipe.datamanager
from nerfstudio.data.datasets.base_dataset import InputDataset
InputDataset.exclude_batch_keys_from_device = ["image", "mask"]
cn = yaml.load(open(CFG_NERF, encoding="utf-8"), Loader=yaml.Loader)
cn.vis = "none"
cn.load_dir = Path(CFG_NERF).parent / "nerfstudio_models"
_, np_, _, nstep = eval_setup(None, _config=cn, test_mode="test")
env.set_op(functools.partial(nerf_emitter_op, pipeline=np_,
                             torch_mi2gl_left=np_.torch_mi2gl_left, scene_scale=np_.scene_scale,
                             path_guiding=np_.path_guiding, rotater=np_.rotater))
files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
j = [k for k, f in enumerate(files) if f == "0002.exr"][0]
idx = int(dm.cached_train[j].get("image_idx", j))
rot.apply_sdf_scene(scene, idx)
t = dict(np.load(r"D:/projPaperNew/results/head_cross_57/table57.npz"))
el = dict(cen=t["ell_cen"], u=t["ell_u"], f1=t["ell_f1"], f2=t["ell_f2"],
          a=float(t["ell_ab"][0]), b=float(t["ell_ab"][1]))


def gl2w(P, D):
    s = env.gs_scale
    T = env.world_transform()
    pc = mi.Point3f(mi.Float(((P[:, 1] / s + 1) / 2).astype(np.float32)),
                    mi.Float(((P[:, 2] / s + 1) / 2).astype(np.float32)),
                    mi.Float(((P[:, 0] / s + 1) / 2).astype(np.float32)))
    dc = mi.Vector3f(mi.Float(D[:, 1].astype(np.float32)), mi.Float(D[:, 2].astype(np.float32)),
                     mi.Float(D[:, 0].astype(np.float32)))
    pw = T.transform_affine(pc); dw = T.transform_affine(dc)
    return (np.stack([np.asarray(pw.x), np.asarray(pw.y), np.asarray(pw.z)], 1),
            np.stack([np.asarray(dw.x), np.asarray(dw.y), np.asarray(dw.z)], 1))


def QN(P, D):
    outs = []
    step = 4096
    for s in range(0, len(P), step):
        Pc, Dc = P[s:s + step], D[s:s + step]
        pw, dw = gl2w(Pc, Dc)
        si = mi.SurfaceInteraction3f()
        si.p = mi.Point3f(*[mi.Float(pw[:, i].astype(np.float32)) for i in range(3)])
        si.wi = mi.Vector3f(*[mi.Float((-dw[:, i]).astype(np.float32)) for i in range(3)])
        env.set_guiding_weight(mi.Float(np.ones(len(pw), np.float32)))
        outs.append(np.asarray(NeRFEmitter.eval(env, si, True), np.float64).reshape(-1, 3))
    return np.concatenate(outs, 0)


from gs_env import fast_query as fq
from gs_env.shell_cuda import get_shell
from gs_env.query import QueryConfig
qc = get_shell(env.gs_env, fq.BOUNDARY)
QCFG = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                   candidate_k=305, alpha_clamp=0.9999, transmittance_cutoff=0.01)


def QA(o, d):
    L, _ = qc.forward(torch.tensor(o, dtype=torch.float64, device="cuda"),
                      torch.tensor(d, dtype=torch.float64, device="cuda"), QCFG)
    torch.cuda.synchronize()
    return L.detach().cpu().numpy().reshape(-1, 3) if hasattr(L, "detach") else np.asarray(L).reshape(-1, 3)


O, D, T = t["origins"], t["dirs"], t["dists"]
sel = np.random.default_rng(0).choice(len(D), 512, replace=False)
# surface origins of the direction nodes (their own frame is unknown here; use canonical O)
print("A at dir-node origins", QA(O[sel], D[sel]).mean(0))
print("N at dir-node origins", QN(O[sel], D[sel]).mean(0))
# N at lamp points (crossed ray end)
Pend = O[sel] + T[sel, None] * D[sel]
print("N at lamp points   ", QN(Pend, D[sel]).mean(0))
# N at crossed origins
P = t["positions"][np.random.default_rng(1).choice(len(t["positions"]), 512)]
o = P - T[sel, None] * D[sel]
print("N at crossed origins", QN(o, D[sel]).mean(0))
print("A at crossed origins", QA(o, D[sel]).mean(0))

# rotation-conditioning diagnosis: same canonical ray, frame 0002 vs 0052
T0 = env.world_transform()
s0 = env.gs_scale


def gl2w_fixed(P, D, T, s):
    pc = mi.Point3f(mi.Float(((P[:, 1] / s + 1) / 2).astype(np.float32)),
                    mi.Float(((P[:, 2] / s + 1) / 2).astype(np.float32)),
                    mi.Float(((P[:, 0] / s + 1) / 2).astype(np.float32)))
    dc = mi.Vector3f(mi.Float(D[:, 1].astype(np.float32)), mi.Float(D[:, 2].astype(np.float32)),
                     mi.Float(D[:, 0].astype(np.float32)))
    pw = T.transform_affine(pc); dw = T.transform_affine(dc)
    return (np.stack([np.asarray(pw.x), np.asarray(pw.y), np.asarray(pw.z)], 1),
            np.stack([np.asarray(dw.x), np.asarray(dw.y), np.asarray(dw.z)], 1))


def QN_fixed(P, D, T, s):
    pw, dw = gl2w_fixed(P, D, T, s)
    si = mi.SurfaceInteraction3f()
    si.p = mi.Point3f(*[mi.Float(pw[:, i].astype(np.float32)) for i in range(3)])
    si.wi = mi.Vector3f(*[mi.Float((-dw[:, i]).astype(np.float32)) for i in range(3)])
    env.set_guiding_weight(mi.Float(np.ones(len(pw), np.float32)))
    return np.asarray(NeRFEmitter.eval(env, si, True), np.float64).reshape(-1, 3)


j90 = [k for k, f in enumerate(files) if f == "0052.exr"][0]
idx90 = int(dm.cached_train[j90].get("image_idx", j90))
ref_o = o[:256]
for cam_name, cam_idx in (("ref", idx), ("g90", idx90)):
    rot.apply_sdf_scene(scene, cam_idx)
    Tg = env.world_transform(); sg = env.gs_scale
    r_rot = QN_fixed(ref_o, D[sel][:256], Tg, sg).mean(0)
    r_ref = QN_fixed(ref_o, D[sel][:256], T0, s0).mean(0)
    print(f"N crossed cam {cam_name}: mapped with own T {r_rot}, with ref T {r_ref}")

# replicate the calibration probe construction for frame 0002
rot.apply_sdf_scene(scene, idx)
import numpy as np
dm_ = dm
sdf = pipe.sdf_object
from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator
sensor = MitsubaSensorGenerator(dm.mi_train_dataset.cameras.to(pipe.device),
                                dm.train_dataparser_outputs.dataparser_scale,
                                dm.train_camera_optimizer, filter_type="box")(j)
rot.apply_mi_sensor(sensor, idx)
batch = dm.cached_train[j]
obs = batch["image"].float().numpy()
H_, W_ = obs.shape[:2]
import cv2
pth = Path(str(dm.mi_train_dataparser_outputs.image_filenames[j]))
m = cv2.imread(str(pth.parent.parent / "masks" / (pth.stem + ".png")), cv2.IMREAD_GRAYSCALE)
ys, xs = np.nonzero(m > 127)
pos = np.stack([((xs + .5) / W_), ((ys + .5) / H_)], -1).astype(np.float32)
ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5), mi.Point2f(pos[:, 0], pos[:, 1]),
                           mi.Point2f(0.5, 0.5), mi.Bool(True))
pi = sdf.ray_intersect_preliminary(ray, active=mi.Bool(True))
tt = np.asarray(pi.t).reshape(-1)
hit = np.isfinite(tt) & (tt > 0)
si = sdf.compute_surface_interaction(ray, pi.t)
spw = np.asarray(si.p).reshape(-1, 3).astype(np.float64)
sn = np.asarray(si.n).reshape(-1, 3).astype(np.float64)
sn /= np.maximum(np.linalg.norm(sn, axis=1, keepdims=True), 1e-12)
rd = np.asarray(ray.d).reshape(-1, 3).astype(np.float64)
rd /= np.maximum(np.linalg.norm(rd, axis=1, keepdims=True), 1e-12)
good = hit & (-(sn * rd).sum(1) > 0.3)
spw = spw[good]
rng = np.random.default_rng([5703, j])
selp = rng.choice(len(spw), 256, replace=False)
spw = spw[selp]
inv = env.world_transform().inverse()
og = mi.Point3f(*[mi.Float(spw[:, i].astype(np.float32)) for i in range(3)])
pc = inv.transform_affine(og)
Ocal = np.stack([(np.asarray(pc.z) * 2 - 1) * env.gs_scale,
                 (np.asarray(pc.x) * 2 - 1) * env.gs_scale,
                 (np.asarray(pc.y) * 2 - 1) * env.gs_scale], 1).astype(np.float64)
u1 = rng.random((256, 64)); u2 = rng.random((256, 64))
r = np.sqrt(u1); th = 2 * np.pi * u2
Pp = (el["cen"][None, None] + el["a"] * r[..., None] * np.cos(th)[..., None] * el["f1"][None, None]
      + el["b"] * r[..., None] * np.sin(th)[..., None] * el["f2"][None, None])
Orep = np.repeat(Ocal, 64, 0)
Dcal = (Pp.reshape(-1, 3) - Orep)
Dcal /= np.linalg.norm(Dcal, axis=1, keepdims=True)
sprep = np.repeat(spw, 64, 0)
pwchk, dwchk = gl2w(Orep, Dcal)
print("roundtrip world diff max", float(np.abs(pwchk - sprep).max()))
Nm = QN(Orep, Dcal)
lumN = np.maximum(Nm,0) @ np.array([0.2126,0.7152,0.0722])
print("calib-style N at surface mean/median/p90/zero", float(lumN.mean()), float(np.median(lumN)), float(np.percentile(lumN,90)), float((lumN<=1e-9).mean()))
lumA = np.maximum(QA(Orep, Dcal),0) @ np.array([0.2126,0.7152,0.0722])
print("calib-style A mean/median", float(lumA.mean()), float(np.median(lumA)))


