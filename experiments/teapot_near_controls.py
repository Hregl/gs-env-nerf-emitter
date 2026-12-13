"""Zero-training controls for the near-field light (object frozen at step-1999).

Four light queries on the five held-out views, two render seeds:
  q1 init   - the pre-fit near shell (GT-map init, 4,608 Gaussians, r=1.5),
              queried at the actual surface point;
  q2 gain   - the same init shell with ONE global brightness gain estimated
              from training views (least-squares on linear foreground);
  q3 fit    - the fitted near shell, queried at the actual surface point;
  q4 centre - the fitted shell with the surface query origin moved to the
              object centre (position dependence removed).

Also measures the surface-path weighted light integral (the light the object
actually receives) for the four queries on the same held-out paths.

Usage: python experiments/teapot_near_controls.py [n_views] [spp]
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
INIT_CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/sdf-nerfacto/v1/config.yml"
INIT_SHELL = r"D:/projPaperNew/results/teapot_env_gs_near4k.pt"
FIT_SHELL = r"D:/projPaperNew/results/teapot_gs_light_fit.pt"
GAIN_SHELL = r"D:/projPaperNew/results/teapot_env_gs_near4k_gain.pt"
OUT = r"D:/projPaperNew/results/teapot_near_controls"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 5
SPP = int(sys.argv[2]) if len(sys.argv) > 2 else 8
SEEDS = (0, 12345)
MASK_SEED, MASK_SPP = 999, 64


def main():
    import drjit as dr
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    os.makedirs(OUT, exist_ok=True)
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from emitters.vMF import VonMisesFisherEmitter
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex

    cfg = yaml.load(open(INIT_CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    # the init run was trained with the map light; strip it so the emitter's
    # own (NeRF) eval is loaded and the GS arms below actually switch the light
    cfg.pipeline.env_map_path = None
    cfg.pipeline.gs_env_checkpoint = None
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment()
    s = float(pipeline.scene_scale)
    cams = pipeline.datamanager.eval_dataset.cameras
    tr_cams = pipeline.datamanager.mi_train_dataset.cameras
    # eval split is every 10th file (0009, 0019, ...), not the last N files;
    # the training-view gain must still be fitted against the TRAIN images
    ed = pipeline.datamanager.eval_dataset
    files = [os.path.basename(str(x)) for x in ed._dataparser_outputs.image_filenames]
    tr_files = [os.path.basename(str(x)) for x in
                pipeline.datamanager.mi_train_dataset._dataparser_outputs.image_filenames]
    test_ids = list(range(len(files)))[:N]

    def _obs(name):
        o = cv2.imread(os.path.join(DATA, "images", name),
                       cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float64)
        m = cv2.imread(os.path.join(DATA, "masks", name.replace(".exr", ".png")),
                       cv2.IMREAD_UNCHANGED)[..., 0] > 128
        return o, m

    def obs_of(tid):
        return _obs(files[tid])

    def obs_train(tid):
        return _obs(tr_files[tid])

    def load_shell(path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        return GaussianEnv(*(ck[k].double().to(dev) for k in
                             ("centers", "scales", "quats", "opacities", "sh"))), ck

    init_gs, init_ck = load_shell(INIT_SHELL)
    fit_gs, fit_ck = load_shell(FIT_SHELL)
    index = AngularIndex(init_gs, (0.0, 0.0, 0.0), 1.5, 0.6, support="sigma3")
    # k_req-aware candidate count: bit-exact vs brute force (§2.92), no fallback
    qcfg = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192,
                       fast_topk=True,
                       candidate_k=min(index.k_bin, max(64, index.k_req)))
    orig_eval = VonMisesFisherEmitter.eval

    def use(shell):
        VonMisesFisherEmitter.eval = orig_eval
        env.set_gs(shell, qcfg, s, index)

    def use_centre(shell):
        env.set_gs(shell, qcfg, s, index)
        w2c = env.world_transform().inverse()

        def centre_eval(self, si, active=True):
            pc = w2c.transform_affine(si.p)
            inside = ((pc.x >= 0) & (pc.x <= 1) & (pc.y >= 0) & (pc.y <= 1)
                      & (pc.z >= 0) & (pc.z <= 1))
            si2 = mi.SurfaceInteraction3f()
            si2.wi = si.wi
            si2.p = mi.Point3f(dr.select(inside, 0.5, si.p.x),
                               dr.select(inside, 0.5, si.p.y),
                               dr.select(inside, 0.5, si.p.z))
            return orig_eval(self, si2, active)
        VonMisesFisherEmitter.eval = centre_eval

    def render(sensor, spp, seed):
        return np.asarray(render_aggregate(scene, sensor=sensor, spp=spp,
                                           spp_per_batch=spp, seed=seed))[..., :3].astype(np.float64)

    # 1) global gain from five training views
    use(init_gs)
    num = den = 0.0
    for k in range(5):
        sensor = pipeline.get_mi_sensor(tr_cams, k)
        o, m = obs_train(k)
        P = render(sensor, SPP, 0)
        num += float((P[m].mean(1) * o[m].mean(1)).sum())
        den += float((P[m].mean(1) ** 2).sum())
    gain = num / max(den, 1e-12)
    print(f"global gain from 5 training views: {gain:.4f}")
    C0 = 0.28209479177387814
    gck = dict(init_ck)
    with torch.no_grad():
        r = 0.5 + C0 * init_ck["sh"].double()
        gck["sh"] = ((gain * r - 0.5) / C0).float()
    torch.save(gck, GAIN_SHELL)
    gain_gs, _ = load_shell(GAIN_SHELL)

    # 2) masks + observations for the held-out views
    masks = {}
    for k, tid in enumerate(test_ids):
        sensor = pipeline.get_mi_sensor(cams, k)
        use(init_gs)
        T = render(sensor, MASK_SPP, MASK_SEED)
        o, m = obs_of(tid)
        thr = np.percentile(T.mean(-1)[m], 99.0)
        masks[k] = {"obs": o, "mask": m, "hm": m & (T.mean(-1) >= thr)}

    # 3) four queries x two seeds
    arms = (("q1_init_surface", lambda: use(init_gs)),
            ("q2_gain_surface", lambda: use(gain_gs)),
            ("q3_fit_surface", lambda: use(fit_gs)),
            ("q4_fit_centre", lambda: use_centre(fit_gs)))
    rep = {"gain": gain, "spp": SPP, "seeds": SEEDS, "views": {}, "arms": {}}
    for name, setup in arms:
        setup()
        per_seed = {}
        for seed in SEEDS:
            rows = {}
            for k, tid in enumerate(test_ids):
                sensor = pipeline.get_mi_sensor(cams, k)
                im = render(sensor, SPP, seed)
                d = masks[k]
                rows[files[tid]] = {
                    "fg_mae": float(np.abs(im[d["mask"]] - d["obs"][d["mask"]]).mean()),
                    "hl_mae": float(np.abs(im[d["hm"]] - d["obs"][d["hm"]]).mean()),
                    "fg_mean": float(im[d["mask"]].mean())}
            per_seed[str(seed)] = rows
        rep["arms"][name] = per_seed
        m0 = np.mean([r["fg_mae"] for r in per_seed[str(SEEDS[0])].values()])
        m1 = np.mean([r["fg_mae"] for r in per_seed[str(SEEDS[1])].values()])
        print(f"{name}: fg MAE seed {SEEDS[0]} {m0:.4f} | seed {SEEDS[1]} {m1:.4f}")

    # 4) surface-path weighted light integral on the held-out paths
    VonMisesFisherEmitter.eval = orig_eval
    light_stats = {}
    for k, tid in enumerate(test_ids):
        sensor = pipeline.get_mi_sensor(cams, k)
        pre = os.path.join(OUT, f"dump{k}_")
        for f in os.listdir(OUT):
            if f.startswith(f"dump{k}_") and f.endswith(".npz"):
                os.remove(os.path.join(OUT, f))
        os.environ["HL_DUMP"] = pre
        use(init_gs)
        render(sensor, 1, 0)
        zs = [np.load(os.path.join(OUT, f)) for f in sorted(os.listdir(OUT))
              if f.startswith(f"dump{k}_") and f.endswith(".npz")]
        P = np.concatenate([z["p"] for z in zs], 0).astype(np.float64)
        W = np.concatenate([z["wi"] for z in zs], 0).astype(np.float64)
        WT = np.concatenate([z["w"] for z in zs], 0).astype(np.float64)
        ins = ((P >= 0) & (P <= 1)).all(1)
        if len(P) > 20000:
            sel = np.random.default_rng(0).choice(len(P), 20000, replace=False)
            P, W, WT, ins = P[sel], W[sel], WT[sel], ins[sel]

        def integral(shell, centre):
            env.gs_env = shell
            pp = P.copy()
            if centre:
                pp[ins] = 0.5
            outs = []
            for st in range(0, len(pp), 50000):
                en = min(st + 50000, len(pp))
                si = mi.SurfaceInteraction3f()
                si.wi = mi.Vector3f(*[W[st:en, j].astype(np.float32) for j in range(3)])
                si.p = mi.Point3f(*[pp[st:en, j].astype(np.float32) for j in range(3)])
                with torch.no_grad():
                    outs.append(np.asarray(dr.migrate(dr.detach(env.eval(si)),
                                                      dr.AllocType.Host)).reshape(-1, 3))
            L = np.concatenate(outs, 0)
            w = WT[ins].mean(1); a = L[ins].mean(1)
            return float((w * a).sum())

        VonMisesFisherEmitter.eval = orig_eval
        i1 = integral(init_gs, False)
        i2 = integral(gain_gs, False)
        i3 = integral(fit_gs, False)
        i4 = integral(fit_gs, True)
        light_stats[files[tid]] = {"init_surface": i1, "gain_surface": i2,
                                   "fit_surface": i3, "fit_centre": i4}
        print(f"view {tid}: light integral init {i1:.1f} gain {i2:.1f} fit {i3:.1f} "
              f"fit_centre {i4:.1f} | fit/init {i3/max(i1,1e-9):.3f}")
    rep["light_integral"] = light_stats
    json.dump(rep, open(os.path.join(OUT, "near_controls.json"), "w"), indent=2)
    print("wrote", os.path.join(OUT, "near_controls.json"))


if __name__ == "__main__":
    main()
