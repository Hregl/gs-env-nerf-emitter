"""§4.29: render extra up-looking training views and the locked new position."""
import os, json, math, sys
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np, cv2
OUT = r"D:/projPaperNew/results/lightval"
CENTER = np.array([0., 0., 1.2])
NEWPOS = np.array([0.35, -0.35, 1.2])
def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    sys.path.insert(0, r"D:/projPaperNew/experiments")
    import sensors.spherical_sensor  # noqa
    from lightval_scene import scene_dict, look_at
    os.makedirs(os.path.join(OUT, "images_extra"), exist_ok=True)
    poses = []
    target = CENTER + np.array([0, 0, 0.9])
    for k in range(6):
        az = 2 * math.pi * k / 6
        r = 0.62
        o = CENTER + np.array([r * math.cos(az), r * math.sin(az), 0.0])
        poses.append(o)
        sc = mi.load_dict(scene_dict(look_at(o, target)))
        img = np.asarray(mi.render(sc, spp=64)[..., :3], dtype=np.float32)
        cv2.imwrite(os.path.join(OUT, "images_extra", f"{k:04d}.exr"), img[..., ::-1])
    json.dump({"poses": [p.tolist() for p in poses], "target": target.tolist()},
              open(os.path.join(OUT, "extra_views.json"), "w"), indent=2)
    # locked new position GT incident map
    sph = {"type": "spherical", "to_world": mi.ScalarTransform4f.translate(NEWPOS.tolist()),
           "film": {"type": "hdrfilm", "width": 256, "height": 128, "pixel_format": "rgb", "rfilter": {"type": "box"}},
           "sampler": {"type": "independent", "sample_count": 256}}
    sc = mi.load_dict(scene_dict(None, spherical=sph))
    img = np.asarray(mi.render(sc, spp=256)[..., :3], dtype=np.float32)
    cv2.imwrite(os.path.join(OUT, "incident", "posN.exr"), img[..., ::-1])
    print("floor/ceiling pixels done; new position mean", float(img.mean()), flush=True)
if __name__ == "__main__":
    main()
