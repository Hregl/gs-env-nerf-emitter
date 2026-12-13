"""§4.73: export primary-ray first hits for all 16 views (official entry)."""
import json, os
import numpy as np
from pathlib import Path
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CFG = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
OUT = r"D:/projPaperNew/results/head_prior_73"
FRAMES = ["0004", "0016", "0028", "0041", "0054", "0066", "0078", "0091",
          "0104", "0116", "0128", "0141", "0154", "0166", "0178", "0191"]
N = 512


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene
    sdf = pipeline.sdf_object
    dm = pipeline.datamanager
    rot = pipeline.rotater
    files = [os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
    xs, ys = np.meshgrid(np.arange(N), np.arange(N))
    pos = np.stack([(xs.ravel() + 0.5) / N, (ys.ravel() + 0.5) / N], -1).astype(np.float32)
    meta = {}
    for st in FRAMES:
        j = next(j for j in range(len(files)) if files[j][:-4] == st)
        sensor = dm.mi_train_sensor_generator(j)
        batch = dm.cached_train[j]
        idx = int(batch.get("image_idx", j))
        ridx = int(rot.map_rotation_ids(idx))
        Tg = np.array(rot.get_mi_transform(ridx).matrix, dtype=np.float64).reshape(4, 4)
        rot.apply_sdf_scene(scene, idx)
        rot.apply_mi_sensor(sensor, idx)
        ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5),
                                   mi.Point2f(pos[:, 0], pos[:, 1]),
                                   mi.Point2f(0.5, 0.5), mi.Bool(True))
        pi = sdf.ray_intersect_preliminary(ray, active=mi.Bool(True))
        tt = np.asarray(pi.t).reshape(-1).astype(np.float64)
        si = sdf.compute_surface_interaction(ray, pi.t)
        p = np.asarray(si.p).reshape(-1, 3).astype(np.float64)
        n = np.asarray(si.n).reshape(-1, 3).astype(np.float64)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        o = np.asarray(ray.o).reshape(-1, 3).astype(np.float64)
        d = np.asarray(ray.d).reshape(-1, 3).astype(np.float64)
        hit = np.isfinite(tt) & (tt > 0)
        c2w = np.array(mi.traverse(sensor)["to_world"].matrix, dtype=np.float64).reshape(4, 4)
        np.savez_compressed(os.path.join(OUT, f"rayhits_{st}.npz"),
                            pos=pos.astype(np.float32), o=o.astype(np.float32),
                            d=d.astype(np.float32), t=tt.astype(np.float32),
                            p=p.astype(np.float32), n=n.astype(np.float32),
                            hit=hit.reshape(N, N), Tg=Tg, c2w=c2w,
                            group=float(rot.unique_rotations[ridx]))
        meta[st] = {"group": float(rot.unique_rotations[ridx]), "hits": int(hit.sum())}
        print(st, meta[st], flush=True)
    json.dump(meta, open(os.path.join(OUT, "rayhits_all_73.json"), "w"), indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
