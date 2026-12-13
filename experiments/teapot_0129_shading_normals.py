"""§4.4 diagnostic: read the true shading normals the SDF shape uses.

Renders 0129 at 1 spp with HL_AOV_NORMAL=1, which puts si.n in the dumped
si_wi slots, restricted to the lobe/control pixels.  Compares those normals
with (a) the offline SDF-grid gradient normals and (b) the GT mesh normals
from results/teapot_0129_normals/normals.npz.

Outputs: results/teapot_0129_normals/shading_normals.{npz,json}
"""
import json
import os

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = (REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320"
       "/sdf-nerfacto/v1/eval_config.yml")
OUT = r"D:/projPaperNew/results/teapot_0129_normals"
PIX = r"D:/projPaperNew/results/teapot_0129_paths/pixels.npy"
FRAME = "0129"


def angles(a, b):
    c = np.clip((a * b).sum(1), -1, 1)
    return np.degrees(np.arccos(c))


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.pipeline.datamanager.dataparser.eval_mode = "fraction"
    cfg.pipeline.denoise = False
    cfg.pipeline.spp = 1
    cfg.pipeline.primal_spp_mult = 1
    cfg.pipeline.spp_per_batch = 512
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    dm = pipeline.datamanager
    names = [os.path.splitext(os.path.basename(str(x)))[0]
             for x in dm.eval_dataset._dataparser_outputs.image_filenames]
    idx = names.index(FRAME)
    for f in os.listdir(OUT):
        if f.startswith("ndump_") and f.endswith(".npz"):
            os.remove(os.path.join(OUT, f))
    os.environ["HL_AOV_NORMAL"] = "1"
    os.environ["HL_DUMP_PIXELS"] = PIX
    os.environ["HL_DUMP"] = os.path.join(OUT, "ndump_")
    os.environ["PAIR_EVAL_SEED"] = "0"
    pipeline.render_camera_outputs(dm.eval_dataset.cameras, idx)
    os.environ.pop("HL_DUMP", None)
    os.environ.pop("HL_DUMP_PIXELS", None)

    P, Nn, PX, PY = [], [], [], []
    for f in sorted(os.listdir(OUT)):
        if f.startswith("ndump_") and f.endswith(".npz"):
            with np.load(os.path.join(OUT, f)) as z:
                P.append(z["p"]); Nn.append(z["wi"]); PX.append(z["px"]); PY.append(z["py"])
    P = np.concatenate(P); Nn = np.concatenate(Nn); PX = np.concatenate(PX); PY = np.concatenate(PY)
    nn = Nn / np.maximum(np.linalg.norm(Nn, axis=1, keepdims=True), 1e-12)

    z = np.load(os.path.join(OUT, "normals.npz"))
    # match shading-normal records to the earlier path records by pixel
    key_a = PY.astype(np.int64) * 100000 + PX.astype(np.int64)
    key_b = z["py"].astype(np.int64) * 100000 + z["px"].astype(np.int64)
    lobe = np.isin(key_a, np.unique(key_b[z["lobe"]]))
    ctrl = np.isin(key_a, np.unique(key_b[z["control"]]))

    # offline normals at the same points: nearest by key (mean over duplicates)
    idx_by_key = {}
    for i, k in enumerate(key_b):
        idx_by_key.setdefault(int(k), []).append(i)
    gs, gt = np.zeros_like(nn), np.zeros_like(nn)
    for i, k in enumerate(key_a):
        js = idx_by_key.get(int(k))
        if js is None:
            gs[i] = np.nan; gt[i] = np.nan
        else:
            gs[i] = z["n_gs"][js].mean(0); gt[i] = z["n_gt"][js].mean(0)
    gs /= np.maximum(np.linalg.norm(gs, axis=1, keepdims=True), 1e-12)
    gt /= np.maximum(np.linalg.norm(gt, axis=1, keepdims=True), 1e-12)

    rep = {"frame": FRAME, "n": int(len(nn))}
    for m, tag in ((lobe, "lobe"), (ctrl, "control")):
        sel = (m & np.isfinite(gs).all(1) & np.isfinite(gt).all(1)
               & np.isfinite(nn).all(1) & (np.linalg.norm(nn, axis=1) > 0.5))
        a_gs = angles(nn[sel], gs[sel]); a_gt = angles(nn[sel], gt[sel])
        rep[tag] = {
            "n": int(sel.sum()),
            "shade_vs_offline_median": float(np.median(a_gs)),
            "shade_vs_offline_p90": float(np.percentile(a_gs, 90)),
            "shade_vs_gt_median": float(np.median(a_gt)),
            "shade_vs_gt_p90": float(np.percentile(a_gt, 90)),
        }
    print(json.dumps(rep, indent=1))
    json.dump(rep, open(os.path.join(OUT, "shading_normals.json"), "w"), indent=2)
    np.savez_compressed(os.path.join(OUT, "shading_normals.npz"),
                        n_shade=nn, n_offline=gs, n_gt=gt, lobe=lobe, control=ctrl,
                        px=PX, py=PY, p=P)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
