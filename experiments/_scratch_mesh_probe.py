import os, numpy as np, torch, trimesh
from skimage import measure
import mitsuba as mi
mi.set_variant("cuda_ad_rgb")
import yaml
from pathlib import Path
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
CK = {"gs": REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/nerfstudio_models/step-000002319.ckpt",
      "nerf": REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/nerfstudio_models/step-000002319.ckpt"}
OUT = r"D:/projPaperNew/results/head_surface_roughness_52"
os.makedirs(OUT, exist_ok=True)
N = 256


def extract(arm):
    ck = torch.load(CK[arm], map_location="cpu", weights_only=False)["pipeline"]
    sdf = np.asarray(ck["SamplingIntegrator.sdf.data"], dtype=np.float32)[..., 0]
    v, f, _, _ = measure.marching_cubes(np.ascontiguousarray(sdf), level=0.0,
                                        spacing=(1.0 / N, 1.0 / N, 1.0 / N))
    # marching-cubes index order (i=z, j=y, k=x) -> world (x,y,z)
    verts = np.stack([v[:, 2] + 0.5 / N, v[:, 1] + 0.5 / N, v[:, 0] + 0.5 / N], 1)
    m = trimesh.Trimesh(vertices=verts, faces=f, process=False)
    m.fix_normals()
    p = os.path.join(OUT, f"{arm}_mesh.ply")
    m.export(p)
    print(arm, "verts", len(m.vertices), "faces", len(m.faces), "bbox", m.bounds.tolist())
    return p


def main():
    import yaml
    from nerfstudio.utils.eval_utils import eval_setup
    CFG = REPO + "/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml"
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.emitter_xml_path = Path("scenes/emitters/lythwood/scene.xml").resolve()
    cfg.pipeline.gs_env_checkpoint = None; cfg.pipeline.env_map_path = None
    cfg.pipeline.datamanager.dataparser.test_data = Path("data/instant-ngp/relight_evaluate/head_in_lythwood").resolve()
    cfg.pipeline.datamanager.dataparser.load_mask = True
    cfg.pipeline.datamanager.mock_zero_rotation = True
    cfg.pipeline.datamanager.dataparser.eval_mode = "all"
    cfg.pipeline.model.eval_use_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    cams = pipeline.datamanager.eval_dataset.cameras
    for arm in ("gs", "nerf"):
        p = extract(arm)
        mesh = mi.load_dict({"type": "ply", "filename": p,
                             "bsdf": {"type": "diffuse",
                                      "reflectance": {"type": "rgb", "value": 0.5}}})
        scene = mi.load_dict({"type": "scene", "shape": mesh,
                              "emitter": {"type": "constant", "radiance": {"type": "rgb", "value": 0.2}},
                              "integrator": {"type": "path", "max_depth": 3}})
        sensor = pipeline.get_mi_sensor(cams, 6, filter_type="box")
        img = mi.render(scene, sensor=sensor, spp=8)
        arr = np.asarray(img)
        print(arm, "render", arr.shape, float(arr[..., :3].mean()), float(arr[..., 3].mean()))
        import cv2
        cv2.imwrite(os.path.join(OUT, f"{arm}_mesh_uniform_cam6.png"),
                    cv2.cvtColor((np.clip(arr[..., :3], 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        # hit mask and IoU against the GT mask
        N2 = 512
        yy, xx = np.mgrid[0:N2, 0:N2]
        pos = np.stack([((xx.ravel() + .5) / N2), ((yy.ravel() + .5) / N2)], -1).astype(np.float32)
        ray, _ = sensor.sample_ray(mi.Float(0.0), mi.Float(0.5), mi.Point2f(pos[:, 0], pos[:, 1]),
                                   mi.Point2f(0.5, 0.5), mi.Bool(True))
        si = scene.ray_intersect(ray)
        hit = np.asarray(si.is_valid()).reshape(N2, N2)
        gtm = cv2.imread(f"data/instant-ngp/relight_evaluate/head_in_lythwood/masks/0006.png", cv2.IMREAD_UNCHANGED)
        if gtm.ndim == 3: gtm = gtm[..., 0]
        gtm = gtm > 127
        inter = (hit & gtm).sum(); uni = (hit | gtm).sum()
        print(arm, "hit frac", float(hit.mean()), "IoU vs GT", float(inter / max(uni, 1)))
        cv2.imwrite(os.path.join(OUT, f"{arm}_mesh_hit_cam6.png"),
                    (hit * 255).astype(np.uint8))


if __name__ == "__main__":
    main()
