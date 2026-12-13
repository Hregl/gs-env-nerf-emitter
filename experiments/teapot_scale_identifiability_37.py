"""§4.37: can training observations alone split base colour and capture light?

Direction under test: base colour x exp(t), capture light x exp(-t) (t>0 is
the §4.14 D direction: brighter base, darker light).  Everything is otherwise
frozen at u320, formal query depth 2, fixed exposure and sampling.

Part 1: class-resolved training residual (official relative_max_l1) at t
around 0 for ordinary foreground, highlight, visible lamp region and ordinary
background, plus a seed-noise estimate.
Part 2: cross-pose consistency: estimate t on three rotation groups, test on
the fourth (6 frames per group, 2 lamp frames per group), over a coarse grid.
"""
import json, os, math
os.environ["GS_MAX_DEPTH"] = "2"
os.environ["GS_CANDIDATE_K"] = "64"
os.environ["GS_QUERY_CHUNK"] = "8192"
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2, numpy as np, yaml, torch
from pathlib import Path
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = (REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320"
       "/sdf-nerfacto/v1/eval_config.yml")
LIGHT = r"D:/projPaperNew/results/teapot_light_estimate_s16/snap_2000.pt"
OUT = r"D:/projPaperNew/results/teapot_scale_identifiability"
KEY = "principled-bsdf.base_color.volume.data"
C0 = 0.28209479177387814
SPP = 32
T_SENS = [-0.05, -0.02, -0.01, 0.0, 0.01, 0.02, 0.05]
FRAMES16 = [0, 10, 45, 55, 90, 100, 135, 145, 30, 40, 75, 85, 120, 130, 165, 175]
GROUPS = {0: [0, 10, 18, 27, 36, 44], 1: [46, 55, 64, 73, 82, 88],
          2: [90, 99, 108, 117, 126, 134], 3: [135, 143, 152, 161, 170, 178]}
T_GRID = [-0.10, -0.05, 0.0, 0.05, 0.10]


def lum(x):
    return x[..., 0] * 0.2126 + x[..., 1] * 0.7152 + x[..., 2] * 0.0722


def main():
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.datamanager.dataparser.load_mask = False
    cfg.pipeline.model.eval_use_mask = False
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; env = scene.environment(); dm = pipeline.datamanager; rot = pipeline.rotater
    sc = float(pipeline.scene_scale)
    ck = torch.load(LIGHT, map_location="cpu", weights_only=False)
    sh0 = ck["sh"].double(); e0 = torch.clamp(0.5 + C0 * sh0, min=0.0)
    base0 = np.asarray(mi.TensorXf(pipeline.params[KEY])).astype(np.float32)
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataset._dataparser_outputs.image_filenames]
    ix = None; qcfg = None

    def set_state(t):
        nonlocal ix, qcfg
        sh = ((e0 * math.exp(-t)) - 0.5) / C0
        g = GaussianEnv(ck["centers"].double().to("cuda"), ck["scales"].double().to("cuda"),
                        ck["quats"].double().to("cuda"), ck["opacities"].double().to("cuda"), sh.to("cuda"))
        if ix is None:
            ix = AngularIndex(g, (0.0, 0.0, 0.0), 1.5, 0.6, support="sigma3")
            qcfg = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                               candidate_k=min(ix.k_bin, max(64, ix.k_req)))
        env.set_gs(g, qcfg, sc, ix)
        pipeline.params[KEY] = mi.TensorXf(np.clip(base0 * math.exp(t), 1e-5, 1.0)); pipeline.params.update()

    def render(j, seed=0):
        sensor = dm.mi_train_sensor_generator(j)
        if rot is not None:
            rot.apply_sdf_scene(scene, j); rot.apply_mi_sensor(sensor, j)
        return np.asarray(render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=256, seed=seed)[..., :3]).astype(np.float32)

    def classes(j):
        gt = cv2.imread(os.path.join(DATA, "images", files[j]), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
        m = cv2.imread(os.path.join(DATA, "masks", files[j].replace(".exr", ".png")),
                       cv2.IMREAD_UNCHANGED)[:, :, 0] > 128
        y = lum(gt); hi = m & (y >= np.quantile(y[m], 0.9))
        lamp = (~m) & (y > 20.0); bg = (~m) & (~lamp)
        return gt, {"fg": m, "hi": hi, "lamp": lamp, "bg": bg}

    def losses(pred, gt, masks):
        out = {}
        den = 1.0 / (1e-3 + np.maximum(pred, gt))
        err = np.abs(pred - gt) * den
        for k, m in masks.items():
            out[k] = float(err[m].mean()) if m.any() else None
            out[k + "_n"] = int(m.sum())
        return out

    # ---- part 1: class-resolved sensitivity near t=0 (16 stratified frames)
    rep = {"direction": "base * exp(t), light * exp(-t); t>0 = brighter base / darker light",
           "spp": SPP, "t_sens": T_SENS, "frames16": FRAMES16,
           "part1": {"t": {}, "frame0_seed_noise": {}}}
    for t in T_SENS:
        set_state(t)
        acc = {}
        for j in FRAMES16:
            gt, cm = classes(j)
            pred = render(j)
            ls = losses(pred, gt, cm)
            for k in ("fg", "hi", "lamp", "bg"):
                acc.setdefault(k, []).append(ls[k]) if ls[k] is not None else None
        rep["part1"]["t"][str(t)] = {k: {"mean_loss": float(np.mean(v)), "n_frames": len(v)}
                                     for k, v in acc.items()}
        print("t", t, {k: round(v["mean_loss"], 6) for k, v in rep["part1"]["t"][str(t)].items()}, flush=True)
    set_state(0.0)
    seed0 = {k: [] for k in ("fg", "hi", "lamp", "bg")}
    seed1 = {k: [] for k in ("fg", "hi", "lamp", "bg")}
    for j in FRAMES16:
        gt, cm = classes(j)
        l0 = losses(render(j, seed=0), gt, cm)
        l1 = losses(render(j, seed=1), gt, cm)
        for k in ("fg", "hi", "lamp", "bg"):
            if l0[k] is not None:
                seed0[k].append(l0[k]); seed1[k].append(l1[k])
    rep["part1"]["seed_noise"] = {k: {"mean_abs_diff": float(np.mean(np.abs(np.array(seed0[k]) - np.array(seed1[k])))),
                                      "n_frames": len(seed0[k])} for k in seed0}
    # slopes from the central finite differences
    slopes = {}
    for k in ("fg", "hi", "lamp", "bg"):
        def val(t):
            e = rep["part1"]["t"].get(str(t), {}).get(k)
            return e["mean_loss"] if e else None
        slopes[k] = {}
        for eps in (0.01, 0.02):
            a, b = val(-eps), val(eps)
            if a is not None and b is not None:
                slopes[k][f"dLdt_eps{eps}"] = (b - a) / (2 * eps)
    rep["part1"]["slopes"] = slopes
    # ---- part 2: cross-pose consistency
    rep["part2"] = {"t_grid": T_GRID, "groups": GROUPS, "folds": {}}
    for hold in GROUPS:
        est_frames = [j for g in GROUPS if g != hold for j in GROUPS[g]]
        test_frames = GROUPS[hold]
        res = {}
        for t in T_GRID:
            set_state(t)
            e_fg = []
            for j in est_frames:
                gt, cm = classes(j); ls = losses(render(j), gt, cm); e_fg.append(ls["fg"])
            h_fg = []
            for j in test_frames:
                gt, cm = classes(j); ls = losses(render(j), gt, cm); h_fg.append(ls["fg"])
            res[str(t)] = {"est_fg": float(np.mean(e_fg)), "held_fg": float(np.mean(h_fg))}
            print("fold", hold, "t", t, "est", round(res[str(t)]["est_fg"], 6),
                  "held", round(res[str(t)]["held_fg"], 6), flush=True)
        ts = max(T_GRID, key=lambda t: -res[str(t)]["est_fg"])
        th = max(T_GRID, key=lambda t: -res[str(t)]["held_fg"])
        rep["part2"]["folds"][str(hold)] = {"selected_on_estimate": ts, "selected_on_heldout": th,
                                            "estimate_at_selected": res[str(ts)]["est_fg"],
                                            "heldout_at_selected": res[str(ts)]["held_fg"],
                                            "heldout_at_zero": res["0.0"]["held_fg"],
                                            "delta_held_selected_vs_zero": res[str(ts)]["held_fg"] - res["0.0"]["held_fg"],
                                            "curve": res}
    set_state(0.0)
    json.dump(rep, open(os.path.join(OUT, "summary.json"), "w"), indent=2)
    print(json.dumps({"slopes": slopes, "seed_noise": rep["part1"]["seed_noise"],
                      "folds": {k: {kk: vv for kk, vv in v.items() if kk != "curve"}
                                for k, v in rep["part2"]["folds"].items()}}, indent=1), flush=True)


if __name__ == "__main__":
    main()
