"""§5.13 diagnostic: preview the shared u0 checkpoint on two internal frames.

This is not an official arm result: it only documents why the new N arm's
native-emitter training starts from a weak checkpoint under the locked u0
protocol.  It renders 0016 and 0004 seed 1 with the same official 256 spp
protocol and writes a small JSON under results/head_paired_513/.
"""
from __future__ import annotations
import json, os, time
from pathlib import Path

ROOT = Path("D:/projPaperNew")
REPO = ROOT / "third_party/nerf-emitter-main"
RES = ROOT / "results/head_paired_513"
OUT_ROOT = REPO / "outputs/synthetic/head_paired_513"


def main():
    os.chdir(str(REPO))
    import sys
    for p in [str(ROOT), str(REPO),
              str(REPO / "differentiable-sdf-rendering/python"),
              str(ROOT / "tools"), str(ROOT / "experiments"),
              str(ROOT / "Head_5_9/Head_5_9"), str(ROOT / "Head_5_10"),
              str(ROOT / "Head_5_11"), str(ROOT / "Head_5_12"),
              str(ROOT / "Head_5_13")]:
        if p not in sys.path:
            sys.path.insert(0, p)
    import head_eval513 as E
    import mitsuba as mi
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator
    E.HT.register_boundary()
    E.HT.install_sealed_guard()
    E.install_nerf_counter()
    cfg, _, _ = E.load_new_cfg("N", OUT_ROOT)
    u0dir = OUT_ROOT / "u0" / "sdf-nerfacto" / "v1" / "nerfstudio_models"
    cfg.load_dir = u0dir
    cfg.load_step = 1999
    config, pipeline, ckpt_path, step = eval_setup(None, _config=cfg, test_mode="test")
    assert int(step) == 1999
    witness = RES / "logs" / "diag_u0_witness.json"
    E.HT.install_and_check_light(pipeline, "N", witness)
    dm = pipeline.datamanager
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    stem2j = {f[:-4]: j for j, f in enumerate(files)}
    scale = float(dm.train_dataparser_outputs.dataparser_scale)
    box_gen = MitsubaSensorGenerator(
        dm.mi_train_dataset.cameras.to(pipeline.device), scale,
        dm.train_camera_optimizer, filter_type="box")
    ctx = {"arm": "N_u0_diagnostic", "pipeline": pipeline,
           "scene": pipeline.sdf_scene, "dm": dm, "rot": pipeline.rotater,
           "box_gen": box_gen, "light_label": "u0"}
    rec = {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint": str(ckpt_path), "step": int(step),
        "checkpoint_sha256": E.sha256_file(Path(ckpt_path)),
        "protocol": "same render_once as head_eval513: 512^2, 256 spp, 4x64, seed 1, box, plain OptiX",
        "frames": {},
    }
    for stem in ("0016", "0004"):
        r = E.render_once(ctx, stem2j[stem], stem, 1, capture_metrics=True,
                          save_arrays=False)
        m = r["met"]
        rec["frames"][stem] = {k: float(m[k]) for k in (
            "psnr", "ssim", "lpips", "fg_srgb_psnr", "fg_srgb_mae",
            "fg_srgb_psnr_raw", "image_mean_raw", "nerf_queries")}
        print("diag u0", stem, rec["frames"][stem], flush=True)
    out = RES / "diag_u0_preview513.json"
    out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print("wrote", out, flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
