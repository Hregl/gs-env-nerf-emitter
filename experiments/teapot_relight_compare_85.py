"""Teapot same-view relight comparison: GT vs the formal GS endpoint.

Renders the GS u320 endpoint (step-2319, own materials) at the four
diagnostic lythwood cameras, 256 spp, the §4.81 protocol, and composes a
figure: row 1 GT, row 2 GS render, row 3 absolute sRGB difference
(contrast-stretched), with the per-camera foreground PSNR.

The complete Teapot NeRF endpoint no longer exists on disk (§4.84), so no
NeRF arm is drawn; the Head figure carries the GS-vs-NeRF comparison.
"""
import os, json
import cv2
import numpy as np
import yaml
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320/sdf-nerfacto/v1/eval_config.yml"
XML = "scenes/emitters/lythwood/scene.xml"
DATA = "data/instant-ngp/relight_evaluate/teapot-unirough-0.2_in_lythwood"
OUT = r"D:/projPaperNew/results/phd_figs"
CAMERAS = [0, 6, 12, 18]
SPP = 256
SEED = 0
TILE = 384


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def label(img, text, h=34):
    band = np.full((h, img.shape[1], 3), 255, np.uint8)
    cv2.putText(band, text, (10, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                (25, 25, 25), 1, cv2.LINE_AA)
    return np.vstack([band, img])


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.emitter_xml_path = Path(XML).resolve()
    cfg.pipeline.gs_env_checkpoint = None
    cfg.pipeline.env_map_path = None
    cfg.pipeline.datamanager.dataparser.test_data = Path(REPO) / DATA
    cfg.pipeline.datamanager.dataparser.load_mask = True
    cfg.pipeline.datamanager.mock_zero_rotation = True
    cfg.pipeline.datamanager.dataparser.eval_mode = "all"
    cfg.pipeline.model.eval_use_mask = True
    _, pipeline, _, step = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    cams = pipeline.datamanager.eval_dataset.cameras
    gts, renders, diffs, psnrs = [], [], [], []
    for ci in CAMERAS:
        sensor = pipeline.get_mi_sensor(cams, ci, filter_type="box")
        m = cv2.imread(os.path.join(REPO, DATA, "masks", f"{ci:04d}.png"), cv2.IMREAD_GRAYSCALE) > 127
        exr = cv2.imread(os.path.join(REPO, DATA, "images", f"{ci:04d}.exr"),
                         cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float64)
        img = render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=128,
                               power_of_two=False, seed=SEED, params=pipeline.params)
        prgb = np.asarray(img, dtype=np.float32)[..., :3]
        if prgb.shape[:2] != m.shape[:2]:
            prgb = cv2.resize(prgb, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_AREA)
        g, r = srgb(exr), srgb(prgb)
        d = np.abs(g - r).mean(-1)
        d = d / max(float(np.percentile(d, 99.5)), 1e-6)  # contrast stretch
        d = np.clip(d, 0, 1)
        dd = (d * 255).astype(np.uint8)
        dd = cv2.applyColorMap(dd, cv2.COLORMAP_VIRIDIS)[..., ::-1]
        mse = float(np.mean(((g - r) * m[..., None]) ** 2))
        psnrs.append(10 * np.log10(1.0 / max(mse, 1e-12)))
        gts.append((g * 255).astype(np.uint8))
        renders.append((r * 255).astype(np.uint8))
        diffs.append(dd)
        print(f"cam {ci:04d} fg psnr {psnrs[-1]:.2f}", flush=True)
    # compose: three rows x four camera columns.
    # Per-column header: camera id (+ PSNR on the GS row). Row names go in a
    # narrow left band so each row is identified once, not per tile.
    def col_header(text):
        band = np.full((34, TILE, 3), 255, np.uint8)
        cv2.putText(band, text, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                    (25, 25, 25), 1, cv2.LINE_AA)
        return band

    def name_band(text):
        band = np.full((TILE + 34, 96, 3), 255, np.uint8)
        cv2.putText(band, text, (8, TILE // 2 + 17), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (25, 25, 25), 1, cv2.LINE_AA)
        return band

    ROWS = (("GT", gts, ""), ("GS", renders, "psnr"),
            ("|diff|", diffs, ""))
    out_rows = []
    for rname, tiles, mode in ROWS:
        cells = [name_band(rname)]
        for k, t in enumerate(tiles):
            t = cv2.resize(t, (TILE, TILE), interpolation=cv2.INTER_AREA)
            head = f"cam {CAMERAS[k]:04d}"
            if mode == "psnr":
                head += f"   {psnrs[k]:.2f} dB"
            cells.append(np.vstack([col_header(head), t]))
        out_rows.append(np.hstack(cells))
    fig = np.vstack(out_rows)
    cv2.imwrite(os.path.join(OUT, "fig_teapot_relight.png"),
                cv2.cvtColor(fig, cv2.COLOR_RGB2BGR))
    json.dump({"cameras": CAMERAS, "psnr": psnrs, "spp": SPP, "seed": SEED, "step": int(step)},
              open(os.path.join(OUT, "fig_teapot_relight.json"), "w"), indent=2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
