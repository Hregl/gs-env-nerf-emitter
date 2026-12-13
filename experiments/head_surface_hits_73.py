"""§4.73: surface hits from the renderer's own SDF, in the canonical frame.

For each of the 16 views the pipeline supplies the camera; rays are marched
through the integrator's Grid3d (`eval`), so the hit surface is exactly the
one the renderer uses.  Each hit is mapped to the canonical frame by
inv(R(g)) where R(g) is the group rotation the renderer applied.  Output per
view: pixel coordinates, world hits, canonical hits.
"""
import json, os
import numpy as np
from pathlib import Path
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
OUT = r"D:/projPaperNew/results/head_prior_73"
FRAMES = ["0004", "0016", "0028", "0041", "0054", "0066", "0078", "0091",
          "0104", "0116", "0128", "0141", "0154", "0166", "0178", "0191"]
STRIDE = 4
N = 512
F = 256.0
T_MAX = 2.0
STEPS = 500


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    integ = scene.integrator()
    sdf = integ.sdf
    dm = pipeline.datamanager
    rot = pipeline.rotater
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    uu, vv = np.meshgrid(np.arange(0, N, STRIDE), np.arange(0, N, STRIDE))
    uu = uu.ravel().astype(np.float64); vv = vv.ravel().astype(np.float64)
    ts = np.linspace(0.02, T_MAX, STEPS)
    out = {"step": int(step), "stride": STRIDE, "frames": {}}
    for st in FRAMES:
        j = next(j for j in range(len(files)) if files[j][:-4] == st)
        sensor = dm.mi_train_sensor_generator(j)
        batch = dm.cached_train[j]
        idx = int(batch.get("image_idx", j))
        ridx = int(rot.map_rotation_ids(idx))
        Tg = np.array(rot.get_mi_transform(ridx).matrix, dtype=np.float64).reshape(4, 4)
        rot.apply_mi_sensor(sensor, idx)
        c2w = np.array(mi.traverse(sensor)["to_world"].matrix, dtype=np.float64).reshape(4, 4)
        # march in the canonical frame: the renderer rotates the scene by R(g),
        # so the canonical camera is inv(R(g)) @ c2w and sdf.eval is canonical.
        Tgi = np.linalg.inv(Tg)
        c2w_c = Tgi @ c2w
        R = c2w_c[:3, :3]; o = c2w_c[:3, 3]
        dc = np.stack([(uu - 256.0) / F, -(vv - 256.0) / F, np.ones_like(uu)], 1)
        dc /= np.linalg.norm(dc, axis=1, keepdims=True)
        dw = dc @ R.T
        # march all rays together; keep first + -> - crossing
        hit = np.full(len(uu), -1)
        prev = None
        for k, t in enumerate(ts):
            P = o[None, :] + t * dw
            s = np.asarray(sdf.eval(mi.Point3f(P[:, 0].astype(np.float32),
                                               P[:, 1].astype(np.float32),
                                               P[:, 2].astype(np.float32))), dtype=np.float64).ravel()
            if prev is not None:
                new = (prev > 0) & (s <= 0) & (hit < 0)
                hit[new] = k
            prev = s
        # bisection refine (all hit rays together)
        p_hit = np.full((len(uu), 3), np.nan)
        m = hit >= 0
        if m.any():
            d_m = dw[m]
            t0 = ts[hit[m] - 1].copy(); t1 = ts[hit[m]].copy()
            for _ in range(14):
                tm = 0.5 * (t0 + t1)
                P = o[None, :] + tm[:, None] * d_m
                s = np.asarray(sdf.eval(mi.Point3f(P[:, 0].astype(np.float32),
                                                   P[:, 1].astype(np.float32),
                                                   P[:, 2].astype(np.float32))), dtype=np.float64).ravel()
                pos = s > 0
                t0 = np.where(pos, tm, t0); t1 = np.where(pos, tm, t1)
            p_hit[m] = o[None, :] + (0.5 * (t0 + t1))[:, None] * d_m
        valid = np.isfinite(p_hit[:, 0])
        pc = p_hit
        pw = pc @ Tg[:3, :3].T + Tg[:3, 3]
        out["frames"][st] = {"group": float(rot.unique_rotations[ridx]),
                             "n_rays": int(len(uu)), "n_hit": int(valid.sum())}
        np.savez_compressed(os.path.join(OUT, f"hits_{st}.npz"),
                            u=uu[valid], v=vv[valid], pw=p_hit[valid].astype(np.float32),
                            pc=pc[valid].astype(np.float32))
        print(st, "group", out["frames"][st]["group"], "hits", int(valid.sum()),
              "/", len(uu), flush=True)
    json.dump(out, open(os.path.join(OUT, "hits_73.json"), "w"), indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
