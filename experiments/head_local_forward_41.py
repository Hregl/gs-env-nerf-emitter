"""§4.41: forward evaluation of the local-lamp light on the frozen Head object.

Same frozen endpoint and protocol as §4.40/§4.41.  Reports foreground,
background lamp core, outer ring and ordinary background means/PSNR on the 16
analysis frames, plus foreground on 8 additional training frames held out
from the 16-frame analysis.  Also times a fixed query batch for the old and
new lights.
"""
import json, os, time
import cv2, numpy as np, torch, yaml
from pathlib import Path
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/head_in_staircase_v2_rotated"
CFG = REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml"
OLD = r"D:/projPaperNew/results/head_rule_light_40/head_rule_light.pt"
NEW = r"D:/projPaperNew/results/head_local_lamp_41/head_local_light.pt"
OUT = r"D:/projPaperNew/results/head_local_lamp_41"
FRAMES = [0, 10, 18, 27, 36, 44, 55, 64, 73, 82, 90, 99, 108, 117, 135, 152]
EXTRA = [4, 22, 40, 58, 76, 94, 112, 130]
SPP = 64


def srgb(x):
    lim = 0.0031308
    return np.clip(np.where(x > lim, 1.055 * np.maximum(x, 0) ** (1 / 2.4) - 0.055, 12.92 * x), 0, 1)


def psnr(a, b, m):
    se = ((a[m] - b[m]) ** 2).mean()
    return float(10 * np.log10(1 / max(se, 1e-12)))


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    from gs_env.query import query_indexed
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; env = scene.environment(); dm = pipeline.datamanager; rot = pipeline.rotater
    s = float(pipeline.scene_scale)
    files = [os.path.basename(str(x)) for x in dm.train_dataset._dataparser_outputs.image_filenames]

    def load_light(path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        gs = GaussianEnv(*(ck[k].double().to("cuda") for k in
                           ("centers", "scales", "quats", "opacities", "sh")))
        ix = AngularIndex(gs, (0., 0., 0.), 1.5, 0.6, support="sigma3")
        qc = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                         candidate_k=min(ix.k_bin, max(64, ix.k_req)))
        return gs, ix, qc

    gs_old, ix_old, qc_old = load_light(OLD)
    gs_new, ix_new, qc_new = load_light(NEW)

    def timed_query(gs, ix, qc):
        torch.manual_seed(0)
        o = torch.randn(65536, 3, dtype=torch.float64, device="cuda") * 0.2
        d = torch.randn(65536, 3, dtype=torch.float64, device="cuda"); d /= d.norm(dim=1, keepdim=True)
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(5):
            with torch.no_grad():
                query_indexed(gs, o, d, ix, cfg=qc)
        torch.cuda.synchronize()
        return float((time.time() - t0) / 5 / 65536 * 1e6)  # us/query

    timing = {"old_us_per_query": timed_query(gs_old, ix_old, qc_old),
              "new_us_per_query": timed_query(gs_new, ix_new, qc_new),
              "old_n": int(gs_old.centers.shape[0]), "new_n": int(gs_new.centers.shape[0])}

    rep = {"frames": FRAMES, "extra": EXTRA, "spp": SPP, "timing": timing, "per_frame": [], "extra_rows": []}
    for fr_list, key in ((FRAMES, "per_frame"), (EXTRA, "extra_rows")):
        for j in fr_list:
            img = cv2.imread(os.path.join(DATA, "images", files[j]), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
            m = cv2.imread(os.path.join(DATA, "masks", files[j].replace(".exr", ".png")),
                           cv2.IMREAD_UNCHANGED)[:, :, 0] > 128
            yobs = img.mean(-1); core = (~m) & (yobs > 20.0)
            ring = (cv2.dilate(core.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0) & (~core) & (~m)
            bg = (~m) & (~core) & (~ring)
            sensor = dm.mi_train_sensor_generator(j)
            if rot is not None:
                rot.apply_sdf_scene(scene, j); rot.apply_mi_sensor(sensor, j)
            env.set_gs(gs_new, qc_new, s, ix_new)
            pred = np.asarray(render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=256, seed=0)[..., :3]).astype(np.float32)
            a, b = srgb(pred), srgb(img)
            row = {"j": j, "fg_psnr": psnr(a, b, m), "bg_psnr": psnr(a, b, ~m),
                   "obs": {k: (float(img[c].mean()) if c.any() else None) for k, c in
                           (("fg", m), ("core", core), ("ring", ring), ("bg", bg))},
                   "pred": {k: (float(pred[c].mean()) if c.any() else None) for k, c in
                            (("fg", m), ("core", core), ("ring", ring), ("bg", bg))},
                   "fg_mae": float(np.abs(pred[m] - img[m]).mean()),
                   "pred_lamp_area": int((pred.mean(-1) > 20.0)[~m].sum()),
                   "obs_lamp_area": int(core.sum())}
            rep[key].append(row)
    for key in ("per_frame", "extra_rows"):
        rows = rep[key]
        rep[key + "_means"] = {k: float(np.mean([r["pred"][k] for r in rows if r["pred"][k] is not None]))
                               for k in ("fg", "core", "ring", "bg")}
        rep[key + "_obs"] = {k: float(np.mean([r["obs"][k] for r in rows if r["obs"][k] is not None]))
                             for k in ("fg", "core", "ring", "bg")}
        rep[key + "_fg_psych"] = float(np.mean([r["fg_psnr"] for r in rows]))
        rep[key + "_bg_psych"] = float(np.mean([r["bg_psnr"] for r in rows]))
        rep[key + "_fg_mae"] = float(np.mean([r["fg_mae"] for r in rows]))
    env.set_gs(None, None, s, None)
    json.dump(rep, open(os.path.join(OUT, "forward.json"), "w"), indent=2)
    print(json.dumps({k: rep[k] for k in ("timing", "per_frame_means", "per_frame_obs",
                                          "per_frame_fg_psych", "per_frame_bg_psych",
                                          "extra_rows_means", "extra_rows_obs",
                                          "extra_rows_fg_psych", "extra_rows_bg_psych")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
