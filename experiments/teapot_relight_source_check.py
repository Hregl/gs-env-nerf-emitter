"""§4.3 check: source of the relight radiance and origin of the granular highlight.

Run one arm per process (the pipeline cannot be built twice in one process):

  python experiments/teapot_relight_source_check.py render base   <out.npz>
  python experiments/teapot_relight_source_check.py render r2000  <out.npz>
  python experiments/teapot_relight_source_check.py render gsnull <out.npz>
  python experiments/teapot_relight_source_check.py combine      <dir>

Protocol per render: ballroom relight test data, emitter XML
`scenes/emitters/ballroom/scene.xml` (eval.py protocol), frame 0, effective
64 spp, no denoise, seeds 0..7 (gsnull: seed 0 only).

The combine step reports:
  - GS-null vs GS render PSNR: identifies whether the learned GS light
    supplies any relight radiance (the XML environment should);
  - seed-to-seed movement and 8-seed mean: whether the granular highlight is
    sampling variance;
  - roughness 0.3097 vs 0.2000 difference after averaging and Laplacian
    high-frequency energy in the strongest-difference crop.
"""
import json
import os
import sys

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
OUT = r"D:/projPaperNew/results/teapot_relight_provenance"
CFG = (REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320"
       "/sdf-nerfacto/v1/eval_config.yml")
CFG_R2000 = (REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320_r2000"
             "/sdf-nerfacto/v1/eval_config.yml")
TEST = "data/instant-ngp/relight_evaluate/teapot-unirough-0.2_in_ballroom"
EMITTER = "scenes/emitters/ballroom/scene.xml"
SPP = 16  # x primal 4 = 64 effective
FRAME = 0
N_SEEDS = 8


def render_arm(arm, out_path):
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import yaml
    from pathlib import Path
    from nerfstudio.utils.eval_utils import eval_setup
    cfg_path = CFG if arm in ("base", "gsnull") else CFG_R2000
    cfg = yaml.load(open(cfg_path, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.pipeline.emitter_xml_path = Path(EMITTER)
    cfg.pipeline.datamanager.dataparser.test_data = Path(TEST)
    cfg.pipeline.datamanager.mock_zero_rotation = True
    cfg.pipeline.datamanager.dataparser.eval_mode = "all"
    cfg.pipeline.datamanager.dataparser.load_mask = True
    cfg.pipeline.model.eval_use_mask = True
    cfg.pipeline.spp = SPP
    cfg.pipeline.denoise = False
    if arm == "gsnull":
        cfg.pipeline.gs_env_checkpoint = None
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    dm = pipeline.datamanager
    mask = None
    for _, batch in dm.fixed_indices_eval_dataloader:
        if int(batch["image_idx"]) == FRAME:
            m = batch["mask"].cpu().numpy()
            while m.ndim > 2:
                m = m[0]
            mask = m > 0.5
            break
    if mask is None:
        raise RuntimeError("frame mask not found")
    seeds = range(N_SEEDS) if arm != "gsnull" else [0]
    imgs = []
    for s in seeds:
        os.environ["PAIR_EVAL_SEED"] = str(s)
        out = pipeline.render_camera_outputs(dm.eval_dataset.cameras, FRAME)
        imgs.append(out["rgb"].detach().cpu().numpy().astype(np.float32))
        print(f"{arm} seed {s} done", flush=True)
    np.savez_compressed(out_path, imgs=np.stack(imgs), mask=mask,
                        guiding_type=str(cfg.pipeline.guiding_type))


def hf_energy(img, mask, box):
    y0, y1, x0, x1 = box
    g = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    m = mask[y0:y1, x0:x1]
    return float(lap[m].std()) if m.any() else float("nan")


def combine(in_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    base = np.load(os.path.join(in_dir, "base.npz"))["imgs"]
    r2k = np.load(os.path.join(in_dir, "r2000.npz"))["imgs"]
    gsn = np.load(os.path.join(in_dir, "gsnull.npz"))["imgs"][0]
    mask = cv2.imread(REPO + "/data/instant-ngp/relight_evaluate/"
                      "teapot-unirough-0.2_in_ballroom/masks/0000.png",
                      cv2.IMREAD_UNCHANGED)[..., 0] > 128
    guiding = str(np.load(os.path.join(in_dir, "base.npz"))["guiding_type"])
    mean_a, mean_b = base.mean(0), r2k.mean(0)
    diff_null = np.abs(gsn - base[0])
    psnr_null = float(10 * np.log10(1.0 / max((diff_null ** 2).mean(), 1e-20)))
    d_ab = np.abs(mean_a - mean_b).mean(-1)
    ys, xs = np.nonzero(mask)
    k = int(np.argmax(d_ab[ys, xs]))
    cy, cx = int(ys[k]), int(xs[k]); half = 72
    box = (max(0, cy - half), min(mask.shape[0], cy + half),
           max(0, cx - half), min(mask.shape[1], cx + half))
    summary = {
        "protocol": {"spp_effective": SPP * 4, "n_seeds": N_SEEDS, "frame": FRAME,
                     "emitter_xml": EMITTER, "test_data": TEST,
                     "guiding_type": guiding},
        "gs_null_vs_gs_psnr": psnr_null,
        "gs_null_vs_gs_max_abs": float(diff_null.max()),
        "gs_null_vs_gs_mean_abs": float(diff_null[mask].mean()),
        "seed_noise_mean_abs": {
            "base_64spp": float(np.abs(base[0] - base[1])[mask].mean()),
            "r2000_64spp": float(np.abs(r2k[0] - r2k[1])[mask].mean()),
        },
        "roughness_effect_mean_abs": float(d_ab[mask].mean()),
        "crop_box": list(map(int, box)),
        "highfreq_laplacian_std": {
            "base_64spp": hf_energy(base[0], mask, box),
            "base_512spp": hf_energy(mean_a, mask, box),
            "r2000_64spp": hf_energy(r2k[0], mask, box),
            "r2000_512spp": hf_energy(mean_b, mask, box),
        },
    }
    print(json.dumps(summary, indent=1), flush=True)
    json.dump(summary, open(os.path.join(in_dir, "summary.json"), "w"), indent=2)
    y0, y1, x0, x1 = box
    fig, axes = plt.subplots(1, 5, figsize=(18, 4), constrained_layout=True)
    panels = [("0.3097 s0", base[0]), ("0.3097 8-seed mean", mean_a),
              ("0.2000 s0", r2k[0]), ("0.2000 8-seed mean", mean_b)]
    for ax, (t, im) in zip(axes[:4], panels):
        ax.imshow(np.clip(im[y0:y1, x0:x1], 0, 1)); ax.set_title(t, fontsize=10)
    im = d_ab[y0:y1, x0:x1] * mask[y0:y1, x0:x1]
    pcm = axes[4].imshow(np.ma.masked_where(~mask[y0:y1, x0:x1], im), cmap="inferno",
                         vmin=0, vmax=max(0.02, float(np.percentile(im[mask[y0:y1, x0:x1]], 99))))
    axes[4].set_facecolor("0.85"); axes[4].set_title("|0.3097 - 0.2000| mean", fontsize=10)
    for a in axes:
        a.set_xticks([]); a.set_yticks([])
    fig.colorbar(pcm, ax=axes[4], shrink=0.8, label="linear RGB abs diff")
    fig.suptitle("Ballroom relight frame 0: roughness arms, seed noise and 8-seed means", fontsize=11)
    fig.savefig(os.path.join(in_dir, "crops.png"), dpi=150)
    print("wrote", in_dir)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "render":
        render_arm(sys.argv[2], sys.argv[3])
    elif mode == "combine":
        combine(sys.argv[2])
    else:
        raise SystemExit("mode must be render or combine")
