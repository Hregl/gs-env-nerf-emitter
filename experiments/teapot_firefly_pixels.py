"""Replay the firefly pixels sample by sample (view 19, spp 32, seed 0).

Renders the map arm and the same-map GS arm with the integrator's per-sample
dump restricted to a fixed pixel list (HL_DUMP_PIXELS), then, for each target
pixel, lists every sample that entered the pixel accumulation:

    strategy (1 emitter, 3 BSDF, 4 background), path weight w before the light,
    Le from both arms at the same (p, wi, pose), w x Le, film weight 1/spp,

and checks the reconstruction sum against the stored arm images.

Usage: python experiments/teapot_firefly_pixels.py [spp]
"""
import json
import os
import sys

import cv2
import numpy as np
import torch
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2/sdf-nerfacto/v1/config.yml"
EXR = DATA + "/env.exr"
GS_EXR = r"D:/projPaperNew/results/teapot_env_gs.pt"
IMG_DIR = r"D:/projPaperNew/results/teapot_map_arm"
OUT = r"D:/projPaperNew/results/teapot_firefly"
PIX = IMG_DIR + "/firefly_pixels.npy"
VIEW = 19
SPP = int(sys.argv[1]) if len(sys.argv) > 1 else 32
SEED = 0


def main():
    import drjit as dr
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    os.makedirs(OUT, exist_ok=True)

    env_img = cv2.imread(EXR, cv2.IMREAD_UNCHANGED)[:, :, ::-1].astype(np.float64)
    env_img[:, 0] = env_img[:, -1] = 0.5 * (env_img[:, 0] + env_img[:, -1])
    ry, rx = env_img.shape[:2]

    def map_lookup(em, si, active=True):
        v = em.world_transform().inverse().transform_affine(-si.wi)
        u = (np.asarray(dr.atan2(v.x, -v.z)) * (0.5 / np.pi) - 0.5 / (rx - 1)) % 1.0
        vv = np.asarray(dr.safe_acos(v.y)) / np.pi
        uv = np.stack([u, vv], 1) * np.array([rx - 1, ry - 1])
        p = np.minimum(uv.astype(np.int64), np.array([rx - 2, ry - 2]))
        w1 = uv - p
        w0 = 1 - w1
        out = (w0[:, 0:1] * w0[:, 1:2] * env_img[p[:, 1], p[:, 0]]
               + w1[:, 0:1] * w0[:, 1:2] * env_img[p[:, 1], p[:, 0] + 1]
               + w0[:, 0:1] * w1[:, 1:2] * env_img[p[:, 1] + 1, p[:, 0]]
               + w1[:, 0:1] * w1[:, 1:2] * env_img[p[:, 1] + 1, p[:, 0] + 1])
        return mi.Color3f(out[:, 0].astype(np.float32), out[:, 1].astype(np.float32),
                          out[:, 2].astype(np.float32))

    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from emitters.vMF import VonMisesFisherEmitter

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.pipeline.gs_env_checkpoint = None
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment()
    s = float(pipeline.scene_scale)
    env.set_guiding_weight(mi.Float(1.0))
    sensor = pipeline.get_mi_sensor(pipeline.datamanager.mi_train_dataset.cameras, VIEW)
    mi_img = {k: np.load(os.path.join(IMG_DIR, f"v{VIEW}_{k}.npy"))
              for k in ("map", "gs")}

    def dump_arm(tag):
        pre = os.path.join(OUT, f"{tag}_")
        for f in os.listdir(OUT):
            if f.startswith(tag + "_") and f.endswith(".npz"):
                os.remove(os.path.join(OUT, f))
        os.environ["HL_DUMP"] = pre
        os.environ["HL_DUMP_PIXELS"] = PIX
        render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=SPP, seed=SEED)
        recs = {}
        for f in sorted(os.listdir(OUT)):
            if f.startswith(tag + "_") and f.endswith(".npz"):
                z = np.load(os.path.join(OUT, f))
                for k in z.files:
                    recs.setdefault(k, []).append(z[k])
        return {k: np.concatenate(v, 0) for k, v in recs.items()}

    orig = VonMisesFisherEmitter.eval
    VonMisesFisherEmitter.eval = lambda self, si, active=True: map_lookup(self, si, active)
    M = dump_arm("map")
    VonMisesFisherEmitter.eval = orig
    print("map dump rows:", len(M["p"]))

    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    ck = torch.load(GS_EXR, map_location="cpu", weights_only=False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    shell = GaussianEnv(*(ck[k].double().to(dev) for k in
                          ("centers", "scales", "quats", "opacities", "sh")))
    qcfg = QueryConfig(max_depth=3, support="sigma3", chunk_size=8192,
                       fast_topk=True, candidate_k=128)
    idx = AngularIndex(shell, (0.0, 0.0, 0.0), 10.0, 0.6, support="sigma3")
    env.set_gs(shell, qcfg, s, idx)
    G = dump_arm("gs")
    env.gs_env = None
    print("gs dump rows:", len(G["p"]))

    pix = np.load(PIX).astype(np.int64)
    out = {"view": VIEW, "spp": SPP, "seed": SEED,
           "n_map_rows": int(len(M["p"])), "n_gs_rows": int(len(G["p"])), "pixels": {}}
    uniq = sorted(set((int(a), int(b)) for a, b in pix[:20]))
    for (x, y) in uniq:
        def rows(D):
            m = (D["px"] == x) & (D["py"] == y)
            return {k: v[m] for k, v in D.items()}
        rm, rg = rows(M), rows(G)
        px_val = {k: float(mi_img[k][y, x].mean()) for k in mi_img}
        rec = {"n_samples": int(len(rm["Le"])), "image": px_val}
        rec["sum_map"] = float((rm["w"] * rm["Le"]).sum(0).mean() / SPP) if len(rm["Le"]) else 0.0
        rec["sum_gs"] = float((rg["w"] * rg["Le"]).sum(0).mean() / SPP) if len(rg["Le"]) else 0.0
        rec["w_identical"] = bool(len(rm["w"]) == len(rg["w"]) and
                                  np.abs(rm["w"] - rg["w"]).max() < 1e-6)
        samples = []
        for j in range(len(rm["Le"])):
            row = {"j": j,
                   "strategy": float(rm["strategy"][j]) if "strategy" in rm else None,
                   "w": np.round(rm["w"][j], 5).tolist(),
                   "Le_map": np.round(rm["Le"][j], 4).tolist(),
                   "wLe_map": np.round(rm["w"][j] * rm["Le"][j], 5).tolist(),
                   "Le_gs": np.round(rg["Le"][j], 4).tolist() if j < len(rg["Le"]) else None,
                   "wLe_gs": np.round(rg["w"][j] * rg["Le"][j], 5).tolist() if j < len(rg["Le"]) else None,
                   "p": np.round(rm["p"][j], 4).tolist(),
                   "wi": np.round(rm["wi"][j], 4).tolist()}
            samples.append(row)
        samples.sort(key=lambda r: -max(r["wLe_map"]))
        rec["samples"] = samples[:8]
        out["pixels"][f"{x},{y}"] = rec
        print(f"px ({x},{y}) n={rec['n_samples']} image map {px_val['map']:.2f} gs {px_val['gs']:.2f} "
              f"| sum/spp map {rec['sum_map']:.2f} gs {rec['sum_gs']:.2f} | w identical {rec['w_identical']}")
        for s_ in samples[:3]:
            print("   ", json.dumps(s_))
    json.dump(out, open(os.path.join(OUT, f"firefly_v{VIEW}_spp{SPP}.json"), "w"), indent=2)
    print("wrote", os.path.join(OUT, f"firefly_v{VIEW}_spp{SPP}.json"))


if __name__ == "__main__":
    main()
