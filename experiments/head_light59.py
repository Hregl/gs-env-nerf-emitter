"""§5.9 shared helpers: frozen-host setup, light A decode, ellipse metadata.

No NeRF-light-derived quantity is used to fit or deploy pure-GS lights.
"""
import functools
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")

ROOT = r"D:/projPaperNew"
REPO = ROOT + "/third_party/nerf-emitter-main"
CFG = {"gs": REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml",
       "nerf": REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml"}
LIGHT = ROOT + "/results/head_capacity_55/lights/A.pt"
LIGHT_SHA = "83de9c91d70ed1a4590ae1653ea216425f1b790ce7e10b8c7c7cc1b42d2c9163"
TABLE = ROOT + "/results/head_cross_57/table57.npz"
OUT = ROOT + "/results/head_direction_59"
DATA = REPO + "/data/instant-ngp/head_in_staircase_v2_rotated"
C0 = 0.28209479177387814
Y = np.array([0.2126, 0.7152, 0.0722])
NEAR_FIRST = 4605
NEAR_N = 13
WIDTH = 0.15

FRAMES = "0004 0016 0028 0041 0054 0066 0078 0091 0104 0116 0128 0141 0154 0166 0178 0191".split()
CALIB = "0002 0008 0014 0021 0027 0034 0040 0046 0052 0058 0064 0071 0077 0084 0090 0096 0102 0108 0114 0121 0127 0134 0140 0146 0152 0158 0164 0171 0177 0184 0190 0196".split()
REPLAY = ["0004", "0066", "0104", "0166"]
BANDS = ((0.0, 0.7), (0.7, 0.9), (0.9, 1.0))


def cfg_for(host):
    import yaml
    p = CFG[host]
    c = yaml.load(open(p, encoding="utf-8"), Loader=yaml.Loader)
    c.vis = "none"
    c.load_dir = Path(p).parent / "nerfstudio_models"
    c.pipeline.model.eval_use_mask = True
    c.pipeline.datamanager.dataparser.load_mask = True
    return c


def ellipse(table=TABLE):
    t = np.load(table)
    el = dict(cen=t["ell_cen"].astype(np.float64), u=t["ell_u"].astype(np.float64),
              f1=t["ell_f1"].astype(np.float64), f2=t["ell_f2"].astype(np.float64),
              a=float(t["ell_ab"][0]), b=float(t["ell_ab"][1]))
    for k in ("u", "f1", "f2"):
        el[k] = el[k] / np.linalg.norm(el[k])
    return el


def light_e0(path=LIGHT):
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    e = torch.clamp(0.5 + C0 * ck["sh"].double()[:, 0, :], min=0).numpy()
    return e, ck


def setup_host(host, lightpath=LIGHT, attach_nerf=True):
    """Load one frozen host exactly as the §5.8 replay/render entry points."""
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    sys.path.insert(0, ROOT + "/tools")
    sys.path.insert(0, ROOT + "/experiments")
    import head_gs_bounded_shell_eval  # noqa: F401
    from emitters.vMF import VonMisesFisherEmitter
    from emitters.nerf import NeRFEmitter
    c = cfg_for(host)
    c.pipeline.gs_env_checkpoint = Path(lightpath)
    _, pipeline, _, step = eval_setup(None, _config=c, test_mode="test")
    scene = pipeline.sdf_scene
    dm = pipeline.datamanager
    rot = pipeline.rotater
    env = scene.environment()
    assert type(env).__name__ == "VonMisesFisherEmitter", type(env).__name__
    nerf_step = None
    if host == "gs" and attach_nerf:
        from nerfstudio.data.datasets.base_dataset import InputDataset
        InputDataset.exclude_batch_keys_from_device = ["image", "mask"]
        from nerfstudio.utils.eval_utils import eval_setup as es
        _, nerf_pipe, _, nerf_step = es(None, _config=cfg_for("nerf"), test_mode="test")
        from emitters.nerf_emitter_op import nerf_emitter_op
        env.set_op(functools.partial(
            nerf_emitter_op, pipeline=nerf_pipe,
            torch_mi2gl_left=nerf_pipe.torch_mi2gl_left,
            scene_scale=nerf_pipe.scene_scale,
            path_guiding=nerf_pipe.path_guiding, rotater=nerf_pipe.rotater))
    return dict(pipeline=pipeline, scene=scene, dm=dm, rot=rot, env=env,
                step=int(step), nerf_step=nerf_step)


def frame_index_map(dm):
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    return {f[:-4]: j for j, f in enumerate(files)}, files


def load_mask(stem, dm, cv2):
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    j = files.index(stem + ".exr") if (stem + ".exr") in files else files.index(stem + ".png")
    pth = Path(str(dm.mi_train_dataparser_outputs.image_filenames[j]))
    m = cv2.imread(str(pth.parent.parent / "masks" / (pth.stem + ".png")), cv2.IMREAD_GRAYSCALE)
    if m.shape != (512, 512):
        m = cv2.resize(m, (512, 512), interpolation=cv2.INTER_AREA)
    return m > 127


def gl_bundle(P_w, W_w, Wmat, s):
    """world p/wi -> canonical GL P and D (D = -wi canonical direction)."""
    inv = np.linalg.inv(Wmat)
    ph = np.concatenate([P_w, np.ones((len(P_w), 1))], 1) @ inv.T
    dh = -np.concatenate([W_w, np.zeros((len(W_w), 1))], 1) @ inv.T
    pc, dc = ph[:, :3], dh[:, :3]
    P = np.stack([(pc[:, 2] * 2 - 1) * s, (pc[:, 0] * 2 - 1) * s,
                  (pc[:, 1] * 2 - 1) * s], 1)
    D = np.stack([dc[:, 2], dc[:, 0], dc[:, 1]], 1)
    return P, D


def gl_to_world(P, D, Wmat, s):
    pcs = np.stack([(P[:, 1] / s + 1) / 2, (P[:, 2] / s + 1) / 2,
                    (P[:, 0] / s + 1) / 2], 1)
    pch = np.concatenate([pcs, np.ones((len(pcs), 1))], 1) @ Wmat.T
    dch = np.stack([D[:, 1], D[:, 2], D[:, 0]], 1) @ Wmat[:3, :3].T
    return pch[:, :3], dch


def basis(d, f1, f2, width=WIDTH):
    """paths59/fit59 angular basis for canonical GL directions d pointing at lamp."""
    d = np.asarray(d, np.float64)
    d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-30)
    F = np.stack([f1, f2], 0)
    s, t = np.tanh((-d @ F.T) / width).T
    return 0.25 * np.stack([(1 - s) * (1 - t), (1 - s) * (1 + t),
                              (1 + s) * (1 - t), (1 + s) * (1 + t)], 0).T


def rel_l1(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    den = np.abs(b).sum()
    return float(np.abs(a - b).sum() / den) if den > 0 else None
