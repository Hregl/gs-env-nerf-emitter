"""§5.8 prefix consistency: the low-spp sequence is a prefix of the high-spp run.

The renderer uses spp_per_batch=64 and seed + batch index.  This script renders
each 64-spp batch separately for 0004 (seed 1, gs host, plain A), averages the
first 4 and first 16 batches in float64, and compares with the renderer's
A256/A1024 raw images.  It also re-renders batch 0 to check determinism.
"""
import json
import os
import sys

import numpy as np
import torch

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
ROOT = r"D:/projPaperNew"
REPO = ROOT + "/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
OUT = ROOT + "/results/head_sampling_58"


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import yaml
    from pathlib import Path
    from nerfstudio.utils.eval_utils import eval_setup
    sys.path.insert(0, ROOT + "/tools")
    import head_gs_bounded_shell_eval  # noqa: F401
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator
    c = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    c.vis = "none"
    c.load_dir = Path(CFG).parent / "nerfstudio_models"
    c.pipeline.model.eval_use_mask = True
    c.pipeline.datamanager.dataparser.load_mask = True
    c.pipeline.gs_env_checkpoint = Path(ROOT + "/results/head_capacity_55/lights/A.pt")
    _, pipeline, _, step = eval_setup(None, _config=c, test_mode="test")
    scene = pipeline.sdf_scene
    dm = pipeline.datamanager
    rot = pipeline.rotater
    gen = MitsubaSensorGenerator(dm.mi_train_dataset.cameras.to(pipeline.device),
                                 dm.train_dataparser_outputs.dataparser_scale,
                                 dm.train_camera_optimizer, filter_type="box")
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    j = [k for k, f in enumerate(files) if f[:-4] == "0004"][0]
    idx = int(dm.cached_train[j].get("image_idx", j))
    batch = dm.cached_train[j]
    H, W = batch["image"].shape[:2]
    out = {"host": "gs", "frame": "0004", "seed": 1, "spp_per_batch": 64}
    imgs = {}
    for rep in (0, 1):
        sensor = gen(j)
        rot.apply_sdf_scene(scene, idx)
        rot.apply_mi_sensor(sensor, idx)
        for i in range(16):
            raw = mi.render(scene, sensor=sensor, spp=64, spp_grad=64,
                            seed=1 + i, seed_grad=17 + i, params=pipeline.params)
            torch.cuda.synchronize()
            imgs[(rep, i)] = np.asarray(raw, np.float32)[..., :3].astype(np.float64)
        print("pass", rep, "done", flush=True)
    out["determinism_maxabs"] = float(np.abs(imgs[(0, 0)] - imgs[(1, 0)]).max())
    out["determinism_rel_l1"] = float(
        np.abs(imgs[(0, 0)] - imgs[(1, 0)]).sum() / np.abs(imgs[(1, 0)]).sum())
    mean4 = np.mean([imgs[(0, i)] for i in range(4)], 0)
    mean16 = np.mean([imgs[(0, i)] for i in range(16)], 0)
    for tag, prefix, n in (("A256", mean4, 4), ("A1024", mean16, 16)):
        z = np.load(f"{OUT}/eval/gs_{tag}_lin.npz")
        ref = z["0004_1_raw"].astype(np.float64)
        if ref.shape[:2] != (H, W):
            import cv2
            ref = cv2.resize(ref, (W, H), interpolation=cv2.INTER_AREA).astype(np.float64)
        out[tag] = {"rel_l1": float(np.abs(prefix - ref).sum() / np.abs(ref).sum()),
                    "maxabs": float(np.abs(prefix - ref).max()),
                    "n_batches": n}
        print(tag, out[tag], flush=True)
    json.dump(out, open(f"{OUT}/prefix58.json", "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
