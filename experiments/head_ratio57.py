"""§5.7 diagnostic: NeRF/GS radiance ratio at real render-query samples.

Uses op dumps captured while rendering the §5.6 mixed light M (o, v are in
the environment's camera frame at dump time; ci is the camera index).  The
dump's rgb is the NeRF radiance N for the same query.  We restore the world
query, test the lamp ellipse, and evaluate the frozen GS light A there.

This measures whether the object-probe calibration ratio (seed 5703) is
representative of the queries the renderer actually issues.

  python head_ratio57.py --dump results/head_cross_57/opdump_0000.npz
"""
import argparse
import json
import os
import sys

import numpy as np

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
LIGHT = r"D:/projPaperNew/results/head_capacity_55/lights/A.pt"
TABLE = r"D:/projPaperNew/results/head_cross_57/table57.npz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import yaml
    from pathlib import Path
    sys.path.insert(0, r"D:/projPaperNew/tools")
    sys.path.insert(0, r"D:/projPaperNew/experiments")
    sys.path.insert(0, r"D:/projPaperNew/Head_5_7")
    import head_gs_bounded_shell_eval  # noqa: F401
    from nerfstudio.utils.eval_utils import eval_setup
    import cross57_lib as L
    from emitters.vMF import VonMisesFisherEmitter

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(CFG).parent / "nerfstudio_models"
    cfg.pipeline.gs_env_checkpoint = Path(LIGHT)
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    env = scene.environment()
    rot = pipeline.rotater

    t = dict(np.load(TABLE))
    el = dict(cen=t["ell_cen"], u=t["ell_u"], f1=t["ell_f1"], f2=t["ell_f2"],
              a=float(t["ell_ab"][0]), b=float(t["ell_ab"][1]))
    z = np.load(args.dump)
    o_c = z["o"].astype(np.float64); v_c = z["v"].astype(np.float64)
    ci = int(z["ci"])
    N = z["rgb"].astype(np.float64)
    rot.apply_sdf_scene(scene, ci)
    T = env.world_transform()
    o_w = np.asarray(T.transform_affine(mi.Point3f(*[mi.Float(o_c[:, i].astype(np.float32))
                                                     for i in range(3)])), np.float64).reshape(-1, 3)
    v_w = np.asarray(T.transform_affine(mi.Vector3f(*[mi.Float(v_c[:, i].astype(np.float32))
                                                       for i in range(3)])), np.float64).reshape(-1, 3)
    v_w /= np.maximum(np.linalg.norm(v_w, axis=1, keepdims=True), 1e-12)
    # the ellipse/table live in the canonical GL frame, not world
    inv = env.world_transform().inverse()
    pc = inv.transform_affine(mi.Point3f(*[mi.Float(o_w[:, i].astype(np.float32))
                                           for i in range(3)]))
    dc = inv.transform_affine(mi.Vector3f(*[mi.Float(v_w[:, i].astype(np.float32))
                                            for i in range(3)]))
    s_env = env.gs_scale
    P = np.stack([(np.asarray(pc.z) * 2 - 1) * s_env, (np.asarray(pc.x) * 2 - 1) * s_env,
                  (np.asarray(pc.y) * 2 - 1) * s_env], 1).astype(np.float64)
    D = np.stack([np.asarray(dc.z), np.asarray(dc.x), np.asarray(dc.y)], 1).astype(np.float64)
    ins = L.inside(P, D, el)[0]
    m = ins
    si = mi.SurfaceInteraction3f()
    si.p = mi.Point3f(*[mi.Float(o_w[m, i].astype(np.float32)) for i in range(3)])
    si.wi = mi.Vector3f(*[mi.Float((-v_w[m, i]).astype(np.float32)) for i in range(3)])
    A = np.asarray(VonMisesFisherEmitter.eval(env, si, True), np.float64).reshape(-1, 3)
    Nn = N[m]
    rep = {"dump": os.path.basename(args.dump), "camera_idx": ci, "rows": int(len(o_c)),
           "inside": int(m.sum()), "step": int(step),
           "A_mean": A.mean(0).tolist(), "N_mean": Nn.mean(0).tolist(),
           "ratio_mean": (Nn.mean(0) / np.maximum(A.mean(0), 1e-30)).tolist(),
           "ratio_median": (np.median(Nn, 0) / np.maximum(np.median(A, 0), 1e-30)).tolist(),
           "N_over_A_lum_weighted": float((Nn @ [0.2126, 0.7152, 0.0722]).sum()
                                          / max((A @ [0.2126, 0.7152, 0.0722]).sum(), 1e-30)),
           "A_zero_frac": float((A.max(1) <= 1e-9).mean()),
           "N_zero_frac": float((Nn.max(1) <= 1e-9).mean())}
    # split by source kind: o rows are virtual origins along the ray; no valid
    # flag is stored, so report the inside subset as a whole.
    out = args.out or os.path.splitext(args.dump)[0] + "_ratio57.json"
    json.dump(rep, open(out, "w"), indent=1)
    print(json.dumps(rep, indent=1))
    print("WROTE", out)


if __name__ == "__main__":
    main()
