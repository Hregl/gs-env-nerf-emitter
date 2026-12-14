"""§5.7 fix #2: 0128 sub-pixel path attribution.

Fixes the §5.6 writer bug (it stored the first two entries of the whole
batch's first_id/first_e for every pixel) via ``cross57.row_hits`` semantics,
and records the actual 4x64-spp wavefronts at the fixed 0128 pixels.

For every dumped emitter sample we classify
  * camera-direct environment (strategy 4 / valid_ray 0) vs object-hit,
  * inside vs outside the §4.49 ellipse (same test as the mixed light),
  * first/second compositing hit, near row (>=4605) vs shell,
and accumulate the actual T*alpha*e RGB contributions.  The per-pixel sum
over the 256 samples must reproduce the native raw render.  Positions of the
sub-pixel samples are saved for replay.
"""
import argparse
import json
import os
import sys
import glob

import numpy as np

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
LIGHTS = r"D:/projPaperNew/results/head_capacity_55/lights"
OUT = r"D:/projPaperNew/results/head_cross_57/attr57"
R56 = r"D:/projPaperNew/results/head_attribution_56"
START = 4605
W_LUM = np.array([0.2126, 0.7152, 0.0722])
SPP = 64
CALLS = 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--light", required=True, choices=["A", "F"])
    ap.add_argument("--frame", default="0128")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import drjit as dr
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    import yaml
    from pathlib import Path
    sys.path.insert(0, r"D:/projPaperNew/tools")
    sys.path.insert(0, r"D:/projPaperNew/experiments")
    import head_gs_bounded_shell_eval  # noqa: F401  (section 5.3 backend)
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator
    from gs_env import nearfield_50 as nf
    import head_mixed_light_64 as m64

    # target pixels from the archived (pre-fix) selection, fixed in advance
    old = json.load(open(os.path.join(R56, f"attr56_{args.frame}.json")))["pixels"]
    ring = [p for p in old if p["in_S20ring15"]]
    top9 = sorted(ring, key=lambda p: -p["F"])[:9]
    l20 = [p for p in old if p["in_L20"]]
    coords = {}
    for name, ps in (("top9", top9), ("ring15", ring), ("L20", l20)):
        coords[name] = [[int(p["x"]), int(p["y"])] for p in ps]
    allp = sorted({(p["x"], p["y"]) for p in ring + l20})
    tgt = np.array([[x, y] for x, y in allp], np.int64)
    np.save(os.path.join(OUT, f"pixels_{args.frame}.npy"), tgt)
    print(f"targets: {len(allp)} (top9 {len(top9)}, ring15 {len(ring)}, L20 {len(l20)})", flush=True)

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(CFG).parent / "nerfstudio_models"
    cfg.pipeline.gs_env_checkpoint = Path(os.path.join(LIGHTS, args.light + ".pt"))
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    dm = pipeline.datamanager
    rot = pipeline.rotater
    env = scene.environment()
    _ENV["env"] = env
    light = nf.load_light(os.path.join(LIGHTS, args.light + ".pt"))
    box_gen = MitsubaSensorGenerator(dm.mi_train_dataset.cameras.to(pipeline.device),
                                     dm.train_dataparser_outputs.dataparser_scale,
                                     dm.train_camera_optimizer, filter_type="box")
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    stem2j = {f[:-4]: j for j, f in enumerate(files)}
    j = stem2j[args.frame]
    batch = dm.cached_train[j]
    idx = int(batch.get("image_idx", j))
    obs = batch["image"].float().numpy()
    H, W = obs.shape[:2]

    abc = nf.ellipse_params(light) if hasattr(nf, "ellipse_params") else None
    cen, u, a, b, f1, f2 = ellipse_params(light)

    out = {"frame": args.frame, "light": args.light, "spp_per_call": SPP,
           "calls": CALLS, "targets": coords, "campaigns": {}}
    for camp, seeds in (("c1", [1, 2, 3, 4]), ("c1001", [1001, 1002, 1003, 1004])):
        sensor = box_gen(j)
        rot.apply_sdf_scene(scene, idx)
        rot.apply_mi_sensor(sensor, idx)
        prefix = os.path.join(OUT, f"dump_{args.frame}_{args.light}_{camp}")
        for f in glob.glob(prefix + "_*.npz"):
            os.remove(f)
        os.environ["HL_DUMP"] = prefix
        os.environ["HL_DUMP_PIXELS"] = os.path.join(OUT, f"pixels_{args.frame}.npy")
        raw_sum = np.zeros((H, W, 3), np.float64)
        for k, s in enumerate(seeds):
            img = render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=SPP,
                                   power_of_two=False, seed=s, params=pipeline.params)
            torch_sync()
            raw_sum += np.asarray(img, dtype=np.float64)[..., :3]
            print(f"[{camp}] call {k} seed {s} done", flush=True)
        raw = (raw_sum / len(seeds)).astype(np.float32)
        np.savez_compressed(os.path.join(OUT, f"raw_{args.frame}_{args.light}_{camp}.npz"),
                            raw=raw, obs=obs[..., :3])
        rec = decompose(prefix, tgt, light, cen, u, a, b, f1, f2, W, H)
        rec["raw_pixels"] = {f"{x},{y}": raw[y, x].tolist() for x, y in allp}
        rec["obs_pixels"] = {f"{x},{y}": obs[y, x, :3].tolist() for x, y in allp}
        out["campaigns"][camp] = rec
        os.environ.pop("HL_DUMP", None)
        os.environ.pop("HL_DUMP_PIXELS", None)
    json.dump(out, open(os.path.join(OUT, f"attr57_{args.frame}_{args.light}.json"), "w"), indent=1)
    print("WROTE", os.path.join(OUT, f"attr57_{args.frame}_{args.light}.json"))


def torch_sync():
    import torch
    torch.cuda.synchronize()


def ellipse_params(light):
    m = light["meta"]
    cen = np.asarray(m["boundary_center"], np.float64)
    u = np.asarray(m["boundary_u"], np.float64); u = u / np.linalg.norm(u)
    a, b, phi = float(m["a"]), float(m["b"]), float(m["phi"])
    tmp = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, tmp); e1 /= np.linalg.norm(e1); e2 = np.cross(u, e1)
    f1 = np.cos(phi) * e1 + np.sin(phi) * e2
    f2 = -np.sin(phi) * e1 + np.cos(phi) * e2
    return cen, u, a, b, f1, f2


def inside_np(P, D, cen, u, a, b, f1, f2):
    du = D @ u
    den = np.where(np.abs(du) > 1e-9, du, 1e-9)
    t = ((cen[None, :] - P) @ u) / den
    X = P + t[:, None] * D - cen[None, :]
    U = X @ f1; V = X @ f2
    return (du > 1e-6) & (t > 0) & ((U / a) ** 2 + (V / b) ** 2 <= 1.0)


def composite_detail(o, d, light, K=2):
    """float64 copy of gs_env.nearfield_50.composite returning per-hit terms."""
    from gs_env import nearfield_50 as nf
    d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    c, s, R = light["centers"], light["scales"], light["rot"]
    op, e, is_local = light["opacities"], light["e"], light["local_mask"]
    M, N = len(o), len(c)
    o_l = np.einsum("mnj,nji->mni", o[:, None, :] - c[None], R) / s
    d_l = np.einsum("mnj,nji->mni", d[:, None, :], R) / s
    t_hit, valid = nf._support_hit_sigma3(o_l, d_l)
    t_hit = np.where(valid, t_hit, np.inf)
    aa = (d_l * d_l).sum(-1); bb = (o_l * d_l).sum(-1)
    tp = -bb / np.clip(aa, 1e-30, None)
    pl = o_l + tp[..., None] * d_l
    dens = np.exp(-0.5 * (pl * pl).sum(-1))
    al = np.clip(op[None, :] * dens, None, 0.9999)
    al = np.where(valid, al, 0.0)
    order = np.argsort(t_hit, axis=1, kind="stable")[:, :K]
    _, outside = nf.inside_ellipse(light, o, d)
    Mout = len(o)
    hits = [[] for _ in range(Mout)]
    acc = np.zeros((Mout, 3)); bta = np.ones(Mout); nv = valid.sum(1); dep = np.zeros(Mout, int)
    for kk in range(K):
        idx = order[:, kk]
        sa = (nv > kk)
        ak = al[np.arange(Mout), idx]
        w = np.where(sa, bta * ak, 0.0)
        w = np.where(is_local[idx] & outside, 0.0, w)
        acc += w[:, None] * e[idx]
        for i in range(Mout):
            if sa[i]:
                hits[i].append((int(idx[i]), float(w[i]), bool(is_local[idx[i]]),
                                bool(outside[i]), e[idx[i]].tolist()))
        bta = np.where(sa, bta * (1.0 - ak), bta)
        dep += sa.astype(int)
    return acc, hits, bta, dep, outside


def decompose(prefix, tgt, light, cen, u, a, b, f1, f2, W, H):
    key2idx = {(int(x), int(y)): i for i, (x, y) in enumerate(tgt)}
    files = sorted(glob.glob(prefix + "_*.npz"))
    assert len(files) == CALLS, (prefix, files)
    n_all = 0
    per_pixel = {k: {"n": 0, "sum": np.zeros(3), "cats": {},
                     "id_pairs": {}, "per_id": {}} for k in key2idx}
    cats = {}
    max_abs_L = 0.0
    near_outside = 0
    valid_mismatch = 0
    for fp in files:
        z = np.load(fp)
        p, wi, w, Le = z["p"], z["wi"], z["w"], z["Le"]
        px, py = z["px"], z["py"]
        strat = z["strategy"] if "strategy" in z.files else np.full(len(p), -1)
        valid = z["valid"] if "valid" in z.files else (strat != 4).astype(np.float32)
        n_all += len(p)
        # canonical GL
        inv = None
        P, D = None, None
        for k in range(len(p)):
            x, y = int(px[k]), int(py[k])
            if (x, y) not in key2idx:
                continue
            key = (x, y)
            Pk = np.asarray(p[k], np.float64)[None, :]
            Dk = -np.asarray(wi[k], np.float64)[None, :]
            Pk, Dk = world_to_gl(Pk, Dk)
            ins = inside_np(Pk, Dk, cen, u, a, b, f1, f2)[0]
            acc, hits, bta, dep, outside = composite_detail(Pk, Dk, light, K=2)
            v = float(Le[k] @ W_LUM)
            a_l = float(acc[0] @ W_LUM)
            max_abs_L = max(max_abs_L, abs(v - a_l))
            if (strat[k] == 4) != (valid[k] < 0.5):
                valid_mismatch += 1
            camino = int(strat[k] == 4)
            sh = hits[0] if hits else []
            if (not ins) and any(h[2] and h[3] and h[1] > 1e-12 for h in sh):
                near_outside += 1
            first = sh[0] if len(sh) > 0 else (-1, 0.0, False, False, [0, 0, 0])
            second = sh[1] if len(sh) > 1 else (-1, 0.0, False, False, [0, 0, 0])
            cls = ("camdirect" if camino else "object",
                   "in" if ins else "out",
                   "near" if first[0] >= START else ("shell" if first[0] >= 0 else "none"),
                   "near" if second[0] >= START else ("shell" if second[0] >= 0 else "none"))
            cval = w[k] * Le[k]
            per_pixel[key]["n"] += 1
            per_pixel[key]["sum"] += cval
            pair = f"{first[0]}-{second[0]}"
            per_pixel[key]["id_pairs"][pair] = float(
                per_pixel[key]["id_pairs"].get(pair, 0.0)) + float(cval @ W_LUM)
            for h in sh:
                hid, hw = h[0], h[1]
                if hid < 0:
                    continue
                per_pixel[key]["per_id"][str(hid)] = float(
                    per_pixel[key]["per_id"].get(str(hid), 0.0)) + float(hw * np.asarray(h[4]) @ W_LUM)
            d = per_pixel[key]["cats"]
            d[cls] = (np.asarray(d.get(cls, np.zeros(3)), np.float64) + cval).tolist()
            cats[cls] = np.asarray(cats.get(cls, np.zeros(3)), np.float64) + cval
    rec = {"n_samples": n_all, "max_abs_Le_minus_composite_lum": float(max_abs_L),
           "near_outside_emitting_terms": int(near_outside),
           "strategy_valid_mismatch": int(valid_mismatch),
           "global_categories": {str(k): v.tolist() for k, v in cats.items()},
           "pixels": {}}
    # per-pixel reconstruction
    recon = {}
    for key, d in per_pixel.items():
        s = d["sum"] / max(d["n"], 1)
        recon[f"{key[0]},{key[1]}"] = {"n": d["n"], "recon": s.tolist(),
                                       "categories": {str(k): (np.asarray(v) / max(d["n"], 1)).tolist()
                                                      for k, v in d["cats"].items()},
                                       "id_pairs": {k: v / max(d["n"], 1) for k, v in d["id_pairs"].items()},
                                       "per_id": {k: v / max(d["n"], 1) for k, v in d["per_id"].items()}}
    rec["pixels"] = recon
    return rec


_ENV = {}


def world_to_gl(p_w, d_w):
    # filled lazily from the pipeline environment
    env = _ENV["env"]
    import mitsuba as mi
    inv = env.world_transform().inverse()
    pc = inv.transform_affine(mi.Point3f(mi.Float(p_w[:, 0].astype(np.float32)),
                                         mi.Float(p_w[:, 1].astype(np.float32)),
                                         mi.Float(p_w[:, 2].astype(np.float32))))
    dc = inv.transform_affine(mi.Vector3f(mi.Float(d_w[:, 0].astype(np.float32)),
                                          mi.Float(d_w[:, 1].astype(np.float32)),
                                          mi.Float(d_w[:, 2].astype(np.float32))))
    s = env.gs_scale
    P = np.stack([(np.asarray(pc.z) * 2 - 1) * s, (np.asarray(pc.x) * 2 - 1) * s,
                  (np.asarray(pc.y) * 2 - 1) * s], 1).astype(np.float64)
    D = np.stack([np.asarray(dc.z), np.asarray(dc.x), np.asarray(dc.y)], 1).astype(np.float64)
    return P, D


if __name__ == "__main__":
    main()
