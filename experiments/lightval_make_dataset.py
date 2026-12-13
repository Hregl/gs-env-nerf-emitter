"""§4.26: build an instant-ngp dataset from the synthetic room renders for the NeRF light."""
import os, json, shutil, math, sys
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np, cv2
OUT = r"D:/projPaperNew/results/lightval"
DS = os.path.join(OUT, "dataset")
CENTER = np.array([0., 0., 1.2])
def main():
    import mitsuba as mi; mi.set_variant("cuda_ad_rgb")
    sys.path.insert(0, r"D:/projPaperNew/experiments")
    from lightval_scene import look_at
    cams = np.array(json.load(open(os.path.join(OUT, "cameras.json")))["centers"])
    os.makedirs(os.path.join(DS, "images"), exist_ok=True)
    os.makedirs(os.path.join(DS, "masks"), exist_ok=True)
    frames = []
    for i in range(200):
        src = os.path.join(OUT, "images", f"{i:04d}.exr")
        dst = os.path.join(DS, "images", f"{i:04d}.exr")
        if not os.path.exists(dst):
            shutil.copyfile(src, dst)
        mp = os.path.join(DS, "masks", f"{i:04d}.png")
        if not os.path.exists(mp):
            cv2.imwrite(mp, np.full((512, 512), 255, np.uint8))
        M = np.array(look_at(cams[i], CENTER).matrix).tolist()
        frames.append({"file_path": f"images/{i:04d}.exr", "transform_matrix": M,
                       "rotation": 0, "mask_path": f"masks/{i:04d}.png"})
    meta = {"x_fov": 55.0, "w": 512, "h": 512, "aabb_scale": 1.0, "frames": frames}
    json.dump(meta, open(os.path.join(DS, "transforms.json"), "w"), indent=1)
    print("dataset", DS, len(frames))
if __name__ == "__main__":
    main()
