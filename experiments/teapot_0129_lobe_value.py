"""§4.5 check 1: how many dB is the 0129 lobe worth?

Uses the archived 256 spp + denoise EXRs.  Replaces only the 1,191 lobe pixels
of frame 0129 with the GT linear values and recomputes the official per-frame
PSNR (same metric function, mask and clamping).  The gain on the 20-frame mean
is frame gain / 20 - an upper bound on the benefit of perfectly fixing the
lobe.

Outputs: results/teapot_0129_value/summary.json
"""
import json
import os

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np
import torch
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = (REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320"
       "/sdf-nerfacto/v1/eval_config.yml")
EXR = (REPO + "/results/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320"
       "/sdf-nerfacto/v1/novel256")
OUT = r"D:/projPaperNew/results/teapot_0129_value"
PATHS = r"D:/projPaperNew/results/teapot_0129_paths/paths.npz"
FRAME = "0129"


def load_exr(path):
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    return im[..., :3][..., ::-1].astype(np.float32)


def main():
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.pipeline.datamanager.dataparser.eval_mode = "fraction"
    cfg.pipeline.datamanager.dataparser.load_mask = True
    cfg.pipeline.model.eval_use_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    dm = pipeline.datamanager
    names = [os.path.splitext(os.path.basename(str(x)))[0]
             for x in dm.eval_dataset._dataparser_outputs.image_filenames]
    idx = names.index(FRAME)
    batch = None
    for _, b in dm.fixed_indices_eval_dataloader:
        if int(b["image_idx"]) == idx:
            batch = b
            break

    z = np.load(PATHS)
    lobe = np.zeros((512, 512), bool)
    lobe[z["py"][z["lobe"]], z["px"][z["lobe"]]] = True
    pred = load_exr(os.path.join(EXR, FRAME + ".exr"))
    gt = load_exr(os.path.join(DATA, "images", FRAME + ".exr"))

    def psnr(img):
        out = {"rgb": torch.as_tensor(img, device=pipeline.device)}
        m, _ = pipeline.model.get_image_metrics_and_images(out, batch)
        return float(m["psnr"])

    p_orig = psnr(pred)
    pred2 = pred.copy(); pred2[lobe] = gt[lobe]
    p_lobe_gt = psnr(pred2)
    p_all_gt = psnr(gt)
    off = json.load(open(os.path.join(EXR, "official.json")))
    frames = [os.path.splitext(r["file"])[0] for r in off["per_frame"]]
    per = [r["psnr"] for r in off["per_frame"]]
    k = frames.index(FRAME)
    mean_orig = float(np.mean(per))
    per2 = list(per); per2[k] = p_lobe_gt
    mean_fix = float(np.mean(per2))
    rep = {"frame": FRAME, "n_lobe_pixels": int(lobe.sum()),
           "frame_psnr_original_256spp_denoise": p_orig,
           "frame_psnr_lobe_replaced_by_gt": p_lobe_gt,
           "frame_psnr_whole_frame_gt": p_all_gt,
           "frame_gain": p_lobe_gt - p_orig,
           "mean20_original": mean_orig,
           "mean20_with_lobe_fixed": mean_fix,
           "mean20_gain": mean_fix - mean_orig}
    print(json.dumps(rep, indent=1))
    json.dump(rep, open(os.path.join(OUT, "summary.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
