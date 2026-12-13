"""§5.6 0128 lamp/ring attribution.

Casts the actual camera rays for the selected pixels through the verified
full-candidate reference compositor (gs_env.nearfield_50, §5.0) for lights A
and F, and reports first/second hit ids, their emission, transmittance and
whether the ray is outside the §4.49 ellipse.
"""
import argparse
import json
import os
import sys

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import cv2
import numpy as np
import torch
import yaml
from pathlib import Path

Y = np.array([0.2126, 0.7152, 0.0722])
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
DATA = REPO + "/data/instant-ngp/head_in_staircase_v2_rotated"
OUT = r"D:/projPaperNew/results/head_attribution_56"
POSITIONS = [4, 15, 26, 37]


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", default="0128")
    ap.add_argument("--light", default="D:/projPaperNew/results/head_capacity_55/lights/A.pt")
    ap.add_argument("--topn", type=int, default=300)
    args = ap.parse_args()
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    sys.path.insert(0, r"D:/projPaperNew/tools")
    sys.path.insert(0, r"D:/projPaperNew/experiments")
    import head_gs_bounded_shell_eval  # noqa: F401
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator
    from gs_env import nearfield_50 as nf

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(CFG).parent / "nerfstudio_models"
    cfg.pipeline.gs_env_checkpoint = Path(args.light)
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    dm = pipeline.datamanager
    rot = pipeline.rotater
    env = scene.environment()
    box_gen = MitsubaSensorGenerator(dm.mi_train_dataset.cameras.to(pipeline.device),
                                     dm.train_dataparser_outputs.dataparser_scale,
                                     dm.train_camera_optimizer, filter_type="box")
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    rots = [float(rot.unique_rotations[int(rot.map_rotation_ids(j))]) for j in range(len(files))]
    stem2j = {f[:-4]: j for j, f in enumerate(files)}
    stem = args.frame
    j = stem2j[stem]
    sensor = box_gen(j)
    idx = int(dm.cached_train[j].get("image_idx", j))
    rot.apply_sdf_scene(scene, idx); rot.apply_mi_sensor(sensor, idx)

    A = np.load(os.path.join(OUT, "eval", "gs_A_lin.npz"))[f"{stem}_1_raw"].astype(np.float64)
    F = np.load(os.path.join(OUT, "eval", "gs_F_lin.npz"))[f"{stem}_1_raw"].astype(np.float64)
    img = cv2.imread(os.path.join(DATA, "images", stem + ".exr"), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float64)
    fg = cv2.imread(os.path.join(DATA, "masks", stem + ".png"), cv2.IMREAD_GRAYSCALE) > 127
    H, W = fg.shape
    obs = img @ Y
    lumA, lumF = A @ Y, F @ Y
    L20 = (~fg) & (obs > 20)
    S20 = (~fg) & ((srgb(img) * 255) @ Y > 20)
    ring = {k: (cv2.dilate(S20.astype(np.uint8), np.ones((k, k), np.uint8)) > 0) & ~S20 & ~fg
            for k in (5, 15)}
    dif = np.abs(lumF - lumA)
    d = np.abs(F - A).max(-1)
    # candidate pixel sets
    pix = set()
    for yy, xx in zip(*np.nonzero(L20)):
        pix.add((int(yy), int(xx)))
    flat = np.argsort(d.ravel())[::-1][: args.topn * 4]
    for f in flat:
        yy, xx = divmod(int(f), W)
        if ring[15][yy, xx]:
            pix.add((yy, xx))
        if len([p for p in pix if ring[15][p[0], p[1]]]) >= args.topn:
            break
    pix = sorted(pix)
    print(f"{stem}: {len(pix)} pixels ({int(L20.sum())} L20, top S20-ring15)")
    pos = np.array([[(x + 0.5) / W, (y + 0.5) / H] for y, x in pix], np.float32)

    def to_pd(pos):
        sampled = sensor.sample_ray(0.0, 0.5, mi.Point2f(pos[:, 0], pos[:, 1]),
                                    mi.Point2f(np.full(len(pos), 0.5, np.float32)), True)
        ray = sampled[0] if isinstance(sampled, tuple) else sampled
        o = np.asarray(ray.o, np.float64).reshape(-1, 3)
        dd = np.asarray(ray.d, np.float64).reshape(-1, 3)
        inv = env.world_transform().inverse()
        pc = inv.transform_affine(mi.Point3f(*[o[:, i].astype(np.float32) for i in range(3)]))
        dc = inv.transform_affine(mi.Vector3f(*[dd[:, i].astype(np.float32) for i in range(3)]))
        s = env.gs_scale
        P = np.stack([(np.asarray(pc.z) * 2 - 1) * s, (np.asarray(pc.x) * 2 - 1) * s,
                      (np.asarray(pc.y) * 2 - 1) * s], 1)
        D = np.stack([np.asarray(dc.z), np.asarray(dc.x), np.asarray(dc.y)], 1)
        D /= np.linalg.norm(D, axis=1, keepdims=True)
        return P, D

    lightA = nf.load_light(args.light)
    lightF = nf.load_light(os.path.join(r"D:/projPaperNew/results/head_capacity_55/lights", "F.pt"))
    # Mitsuba film convention: position_sample (0,0) is the top-left pixel, so
    # the unflipped mapping is the expected one; verify on the real render.
    conv = {}
    for name, p2 in (("unflipped", pos), ("yflip", np.stack([pos[:, 0], 1.0 - pos[:, 1]], 1))):
        P, D = to_pd(p2.astype(np.float32))
        Lc = nf.composite(P, D, lightA, K=2, boundary=True)
        lc = Lc @ Y
        ref = lumA[[p[0] for p in pix], [p[1] for p in pix]]
        conv[name] = {"corr": float(np.corrcoef(lc, ref)[0, 1]),
                      "mean_ratio": float(lc.mean() / max(ref.mean(), 1e-30)),
                      "P": P, "D": D, "lc": lc}
    use = max(conv, key=lambda k: conv[k]["corr"])
    P, D, _lc = conv[use]["P"], conv[use]["D"], conv[use]["lc"]
    LA, auxA = nf.composite(P, D, lightA, K=2, boundary=True, want_aux=True)
    LF, auxF = nf.composite(P, D, lightF, K=2, boundary=True, want_aux=True)
    out = {"frame": stem, "n_pixels": len(pix), "n_L20": int(L20.sum()),
           "ray_convention": {k: {"corr": v["corr"], "mean_ratio": v["mean_ratio"]} for k, v in conv.items()},
           "ray_convention_used": use,
           "camera_ray_check": {
               "corr_A": float(np.corrcoef(LA @ Y, lumA[[p[0] for p in pix], [p[1] for p in pix]])[0, 1]),
               "mean_ratio_A": float((LA @ Y).mean() / max(lumA[[p[0] for p in pix], [p[1] for p in pix]].mean(), 1e-30))},
           "pixels": []}
    idA = auxA["first_id"]; idF = auxF["first_id"]
    for i, (yy, xx) in enumerate(pix):
        out["pixels"].append({
            "y": yy, "x": xx, "in_L20": bool(L20[yy, xx]), "in_S20ring15": bool(ring[15][yy, xx]),
            "A": float(lumA[yy, xx]), "F": float(lumF[yy, xx]), "obs": float(obs[yy, xx]),
            "compA": float((LA[i] @ Y)), "compF": float((LF[i] @ Y)),
            "idA": [int(v) for v in np.atleast_1d(idA)[:2]],
            "idF": [int(v) for v in np.atleast_1d(idF)[:2]],
            "eA": [float(v) for v in np.atleast_1d(auxA["first_e"])[:2]],
            "eF": [float(v) for v in np.atleast_1d(auxF["first_e"])[:2]],
            "betaA": float(auxA["beta"][i]), "betaF": float(auxF["beta"][i]),
            "depthA": int(auxA["depth"][i]), "depthF": int(auxF["depth"][i])})
    near_mask = np.array([p["idA"] and p["idA"][0] >= 4605 for p in out["pixels"]])
    out["summary"] = {
        "frac_first_near_A": float(near_mask.mean()),
        "first_ids_A": {str(k): int(v) for k, v in zip(*np.unique([p["idA"][0] for p in out["pixels"]], return_counts=True))},
        "first_ids_F": {str(k): int(v) for k, v in zip(*np.unique([p["idF"][0] for p in out["pixels"]], return_counts=True))},
        "ring_delta_by_near": {
            "near": float(np.mean([p["F"] - p["A"] for p, nm in zip(out["pixels"], near_mask) if nm and p["in_S20ring15"]] or [0])),
            "shell": float(np.mean([p["F"] - p["A"] for p, nm in zip(out["pixels"], near_mask) if not nm and p["in_S20ring15"]] or [0]))}}
    json.dump(out, open(os.path.join(OUT, f"attr56_{stem}.json"), "w"), indent=1)
    print(json.dumps(out["camera_ray_check"], indent=1))
    print(json.dumps(out["summary"], indent=1))
    print("WROTE", f"attr56_{stem}.json")


if __name__ == "__main__":
    main()
