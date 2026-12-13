"""Zero-training replacement error: native envmap vs same-map GS shell.

Fixed geometry / material / poses (the NeRF baseline checkpoint), the same
view-19 surface paths dumped by the integrator at spp 1, seed 0.  Three arms
are evaluated on the very same (p, wi):

  map     - a Mitsuba envmap emitter reading the dataset's own env.exr,
            evaluated in the emitter's canonical frame (the frame the GS shell
            was built in: d_c = world2cam(-si.wi), the toward-light direction);
  gs      - the Gaussian-splat shell built from that same EXR
            (results/teapot_env_gs.pt), queried through the pipeline's own
            emitter branch (identical p_gl/d_gl mapping as training);
  teacher - the frozen NeRF environment light (pipeline default).

Reports relL1 / correlation / error concentration for map-vs-GS (the
conversion error), teacher-vs-map (the teacher light's own error), and
teacher-vs-GS (the total), so the representation error can be separated from
the light-source error.

Usage: python experiments/teapot_envmap_vs_gs.py
"""
import json
import os

import numpy as np
import torch
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2/sdf-nerfacto/v1/config.yml"
DUMP = r"D:/projPaperNew/results/teapot_1128_trace"
GS_EXR = r"D:/projPaperNew/results/teapot_env_gs.pt"
ENVMAP = REPO + "/scenes/emitters/bedroom_v2/textures/bedroom_v2.exr"
OUT = r"D:/projPaperNew/results/teapot_envmap_vs_gs"
CH = 60000


def H(x):
    import drjit as dr
    return np.array(dr.migrate(dr.detach(x), dr.AllocType.Host))


def stats(a, b):
    """a = reference (map), b = arm.  Returns L1-style numbers."""
    da = np.abs(b - a).mean(1)
    ma = a.mean(1)
    rel = da / np.maximum(np.abs(ma), 1e-6)
    out = {"relL1": float(da.mean() / max(np.abs(ma).mean(), 1e-12)),
           "mae": float(da.mean()),
           "corr": float(np.corrcoef(ma, b.mean(1))[0, 1]),
           "ref_mean": float(ma.mean()), "arm_mean": float(b.mean()),
           "rel_median": float(np.median(rel)), "rel_p99": float(np.percentile(rel, 99))}
    # error concentration: share of total |err| carried by the top 1% ref-bright
    thr = np.percentile(ma, 99.0)
    bright = ma >= thr
    out["bright_frac_rays"] = float(bright.mean())
    out["bright_share_err"] = float(da[bright].sum() / max(da.sum(), 1e-12))
    out["bright_relL1"] = float(da[bright].mean() / max(np.abs(ma[bright]).mean(), 1e-12))
    out["dark_relL1"] = float(da[~bright].mean() / max(np.abs(ma[~bright]).mean(), 1e-12))
    return out


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    os.makedirs(OUT, exist_ok=True)

    P = np.concatenate([np.load(os.path.join(DUMP, f))["p"] for f in sorted(os.listdir(DUMP))
                        if f.startswith("hl_") and f.endswith(".npz")], 0).astype(np.float64)
    W = np.concatenate([np.load(os.path.join(DUMP, f))["wi"] for f in sorted(os.listdir(DUMP))
                        if f.startswith("hl_") and f.endswith(".npz")], 0).astype(np.float64)
    print(f"rays: {len(P)}")

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.pipeline.gs_env_checkpoint = None
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment()
    s = float(pipeline.scene_scale)
    env.set_guiding_weight(mi.Float(1.0))
    w2c = env.world_transform().inverse()
    print("environment world transform:", np.round(np.array(env.world_transform().matrix)[0], 4).tolist())

    def eval_env(chunk_mask=None):
        outs = []
        for st in range(0, len(P), CH):
            en = min(st + CH, len(P))
            si = mi.SurfaceInteraction3f()
            si.p = mi.Point3f(*[P[st:en, k].astype(np.float32) for k in range(3)])
            si.wi = mi.Vector3f(*[W[st:en, k].astype(np.float32) for k in range(3)])
            with torch.no_grad():
                outs.append(H(env.eval(si)).reshape(-1, 3))
        return np.concatenate(outs, 0)

    # teacher
    env.gs_env = None
    L_t = eval_env()
    print(f"teacher: mean {L_t.mean():.4f} max {L_t.max():.3f}")

    # same-map GS shell through the pipeline's branch
    from gs_env import GaussianEnv, QueryConfig
    ck = torch.load(GS_EXR, map_location="cpu", weights_only=False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    shell = GaussianEnv(*(ck[k].double().to(dev) for k in
                          ("centers", "scales", "quats", "opacities", "sh")))
    qcfg = QueryConfig(max_depth=3, support="sigma3", chunk_size=8192,
                       fast_topk=True, candidate_k=128)
    from gs_env.angular import AngularIndex
    idx_shell = AngularIndex(shell, (0.0, 0.0, 0.0), 10.0, 0.6, support="sigma3")
    env.set_gs(shell, qcfg, s, idx_shell)
    L_g = eval_env()
    env.gs_env = None
    torch.cuda.empty_cache()
    print(f"gs(same map): mean {L_g.mean():.4f} max {L_g.max():.3f}")

    # native GT map, read with the authors' own lookup convention
    # (MyEnvironmentMapEmitter.eval): u = atan2(v.x, -v.z)/2pi, v = acos(v.y)/pi,
    # with v = world2cam(-si.wi).  The stock Mitsuba "envmap" plugin uses a
    # different convention (checked separately: corr < 0.02 with the authors'
    # lookup on the same EXR), so it is not used here.
    import drjit as dr
    em = mi.load_dict({"type": "vMF", "filename": ENVMAP})  # loads m_data only
    vW = mi.Vector3f(*[W[:, k].astype(np.float32) for k in range(3)])
    dc = w2c.transform_affine(-vW)          # toward-light direction, canonical frame
    outs = []
    for st in range(0, len(P), CH):
        en = min(st + CH, len(P))
        d = dr.gather(mi.Vector3f, dc, dr.arange(mi.UInt32, st, en))
        uv = mi.Point2f(dr.atan2(d.x, -d.z) * dr.inv_two_pi,
                        dr.safe_acos(d.y) * dr.inv_pi)
        uv.x -= dr.floor(uv.x)
        active = mi.Bool(True)
        with torch.no_grad():
            outs.append(H(em.eval_spectrum(uv, mi.Color0f(0.0), active)).reshape(-1, 3))
    L_m = np.concatenate(outs, 0)
    print(f"map: mean {L_m.mean():.4f} max {L_m.max():.3f}")

    rep = {"n_rays": int(len(P))}
    rep["map_vs_gs"] = stats(L_m, L_g)
    rep["map_vs_teacher"] = stats(L_m, L_t)
    rep["teacher_vs_gs"] = stats(L_t, L_g)
    rep["means"] = {"map": float(L_m.mean()), "gs": float(L_g.mean()),
                    "teacher": float(L_t.mean())}
    rep["max"] = {"map": float(L_m.max()), "gs": float(L_g.max()),
                  "teacher": float(L_t.max())}
    for k, v in rep.items():
        if isinstance(v, dict):
            print(k, json.dumps({kk: (round(vv, 4) if isinstance(vv, float) else vv)
                                 for kk, vv in v.items()}))
    json.dump(rep, open(os.path.join(OUT, "map_vs_gs_v19.json"), "w"), indent=2)
    np.savez_compressed(os.path.join(OUT, "per_ray_v19.npz"), p=P, wi=W,
                        L_map=L_m, L_gs=L_g, L_teacher=L_t)
    print("wrote", os.path.join(OUT, "map_vs_gs_v19.json"))


if __name__ == "__main__":
    main()
