"""§4.3 check: which paths produce the extra highlight on frame 0129?

Under the original capture light (GS environment), dump the emitter samples for
two neighbouring pixel sets on the teapot:

  * "lobe"    - the bright shoulder region where GS and GT disagree most
  * "control" - object pixels in the same window with low error

For every dumped path we already have p, wi, w, Le (the GS environment value
at that direction), px, py and strategy.  The script reports, per set:
mean/sum of w*Le (the outgoing radiance estimate), mean Le, mean w, strategy
histogram, the angular concentration of wi, and the same split for surface
paths (p inside the unit box) versus background/miss paths.

Outputs: results/teapot_0129_paths/{paths.npz, summary.json, pixels.png}
"""
import json
import os

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = (REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320"
       "/sdf-nerfacto/v1/eval_config.yml")
GS_DIR = (REPO + "/results/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320"
          "/sdf-nerfacto/v1/novel256")
OUT = r"D:/projPaperNew/results/teapot_0129_paths"
FRAME = "0129"
WIN = 60          # half window around the error peak
SPP = 64


def srgb(x):
    limit = 0.0031308
    y = np.where(x > limit, 1.055 * np.maximum(x, 0.0) ** (1 / 2.4) - 0.055, 12.92 * x)
    return np.clip(y, 0, 1)


def load_exr(path):
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(path)
    return im[..., :3][..., ::-1].astype(np.float32)


def main():
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from pathlib import Path

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.pipeline.datamanager.dataparser.load_mask = True
    cfg.pipeline.datamanager.dataparser.eval_mode = "fraction"
    cfg.pipeline.model.eval_use_mask = True
    cfg.pipeline.denoise = False
    cfg.pipeline.spp = SPP
    cfg.pipeline.primal_spp_mult = 1
    cfg.pipeline.spp_per_batch = 512
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    dm = pipeline.datamanager
    names = [os.path.splitext(os.path.basename(str(x)))[0]
             for x in dm.eval_dataset._dataparser_outputs.image_filenames]
    idx = names.index(FRAME)
    cams = dm.eval_dataset.cameras

    # error map from the scored 256 spp EXR (same frame, same protocol)
    gt = srgb(load_exr(os.path.join(DATA, "images", FRAME + ".exr")))
    m = cv2.imread(os.path.join(DATA, "masks", FRAME + ".png"), cv2.IMREAD_UNCHANGED)[..., 0] > 128
    gs = srgb(load_exr(os.path.join(GS_DIR, FRAME + ".exr")))
    err = np.abs(gs - gt).mean(-1) * m
    ys, xs = np.nonzero(m)
    k = int(np.argmax(err[ys, xs]))
    cy, cx = int(ys[k]), int(xs[k])
    y0, y1 = max(0, cy - WIN), min(m.shape[0], cy + WIN)
    x0, x1 = max(0, cx - WIN), min(m.shape[1], cx + WIN)
    win = np.zeros_like(m); win[y0:y1, x0:x1] = True
    obj = m & win
    v = err[obj]
    lobe = obj & (err >= np.percentile(v, 80))
    ctrl = obj & (err <= np.percentile(v, 40))
    print(f"peak ({cx},{cy}) window x[{x0}:{x1}] y[{y0}:{y1}]; "
          f"lobe {int(lobe.sum())} px, control {int(ctrl.sum())} px", flush=True)
    pix = np.stack([np.nonzero(lobe | ctrl)[1], np.nonzero(lobe | ctrl)[0]], 1)
    pix_path = os.path.join(OUT, "pixels.npy")
    np.save(pix_path, pix)
    cv2.imwrite(os.path.join(OUT, "pixels.png"),
                np.stack([lobe.astype(np.uint8) * 255, ctrl.astype(np.uint8) * 160,
                          m.astype(np.uint8) * 80], -1))

    # dump the emitter samples for those pixels
    os.environ["HL_DUMP_PIXELS"] = pix_path
    os.environ["HL_DUMP"] = os.path.join(OUT, "dump_")
    os.environ["PAIR_EVAL_SEED"] = "0"
    out = pipeline.render_camera_outputs(cams, idx)
    os.environ.pop("HL_DUMP", None)
    os.environ.pop("HL_DUMP_PIXELS", None)

    fs = sorted(f for f in os.listdir(OUT) if f.startswith("dump_") and f.endswith(".npz"))
    P, W, WT, LE, PX, PY, ST = [], [], [], [], [], [], []
    for f in fs:
        with np.load(os.path.join(OUT, f)) as z:
            P.append(z["p"]); W.append(z["wi"]); WT.append(z["w"]); LE.append(z["Le"])
            PX.append(z["px"]); PY.append(z["py"]); ST.append(z["strategy"])
    P = np.concatenate(P, 0).astype(np.float64)
    W = np.concatenate(W, 0).astype(np.float64)
    WT = np.concatenate(WT, 0).astype(np.float64)
    LE = np.concatenate(LE, 0).astype(np.float64)
    PX = np.concatenate(PX, 0)
    PY = np.concatenate(PY, 0)
    ST = np.concatenate(ST, 0)
    print("paths", len(P), "strategies", np.unique(ST, return_counts=True), flush=True)

    def stat(sel, tag):
        n_pix = max(int(lobe.sum() if tag == "lobe" else ctrl.sum()), 1)
        rsum = (WT[sel] * LE[sel]).sum(0)
        out = {"paths": int(sel.sum()), "n_pixels": n_pix,
               "radiance_sum": rsum.tolist(),
               "radiance_per_pixel": (rsum / n_pix).tolist(),
               "Le_mean": LE[sel].mean(0).tolist() if sel.sum() else [0, 0, 0],
               "w_mean": float(WT[sel].mean()) if sel.sum() else 0.0,
               "strategy": {int(k): int(v) for k, v in zip(*np.unique(ST[sel], return_counts=True))}}
        v = W[sel]
        if len(v) > 1:
            vn = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
            out["dir_resultant"] = float(np.linalg.norm(vn.mean(0)))
            out["dir_mean"] = vn.mean(0).tolist()
        return out

    inside = ((P >= 0) & (P <= 1)).all(1)
    L = (PY * 100000 + PX)  # keys
    lobe_keys = set((np.nonzero(lobe)[0] * 100000 + np.nonzero(lobe)[1]).tolist())
    ctrl_keys = set((np.nonzero(ctrl)[0] * 100000 + np.nonzero(ctrl)[1]).tolist())
    key = PY.astype(np.int64) * 100000 + PX.astype(np.int64)
    is_lobe = np.isin(key, list(lobe_keys))
    is_ctrl = np.isin(key, list(ctrl_keys))
    summary = {
        "frame": FRAME, "spp": SPP, "window": [int(x0), int(x1), int(y0), int(y1)],
        "peak": [cx, cy],
        "n_pixels": {"lobe": int(lobe.sum()), "control": int(ctrl.sum())},
        "sets": {
            "lobe_all": stat(is_lobe, "lobe"),
            "control_all": stat(is_ctrl, "control"),
            "lobe_surface": stat(is_lobe & inside, "lobe"),
            "control_surface": stat(is_ctrl & inside, "control"),
            "lobe_background": stat(is_lobe & ~inside, "lobe"),
            "control_background": stat(is_ctrl & ~inside, "control"),
        },
    }
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=2)
    np.savez_compressed(os.path.join(OUT, "paths.npz"), p=P, wi=W, w=WT, Le=LE,
                        px=PX, py=PY, strategy=ST, lobe=is_lobe, control=is_ctrl,
                        inside=inside)
    print(json.dumps({k: (v if not isinstance(v, dict) else
                          {kk: vv for kk, vv in v.items() if kk in
                           ("paths", "Le_mean", "w_mean", "strategy", "dir_resultant")})
                      for k, v in summary["sets"].items()}, indent=1), flush=True)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
