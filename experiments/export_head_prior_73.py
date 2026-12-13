"""§4.73: export the 16 internal Head frames as sRGB PNGs for the prior.

The diffusion prior expects photographed images; the Head observations are
linear EXRs, so each frame is converted with the standard sRGB transfer
function and clipped.  Layout: one folder per frame with `frame000.png`, so
the video model is run as a single-frame clip per view, matching DiffReg's
per-view G-buffer prediction.
"""
import json, os
import cv2
import numpy as np

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = os.path.join(REPO, "data/instant-ngp/head_in_staircase_v2_rotated")
OUT = r"D:/projPaperNew/results/head_prior_73"
FRAMES = ["0004", "0016", "0028", "0041", "0054", "0066", "0078", "0091",
          "0104", "0116", "0128", "0141", "0154", "0166", "0178", "0191"]
GROUP = {st: g for st, g in zip(FRAMES, [0, 0, 0, 0, 90, 90, 90, 90,
                                         180, 180, 180, 180, 270, 270, 270, 270])}


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.clip(np.where(x <= 0.0031308, 12.92 * x,
                            1.055 * np.power(x, 1 / 2.4) - 0.055), 0, 1)


def main():
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    inp = os.path.join(OUT, "input")
    os.makedirs(inp, exist_ok=True)
    meta = {"frames": {}, "note": "sRGB-encoded PNG from linear EXR; one frame per clip"}
    for st in FRAMES:
        exr = cv2.imread(os.path.join(DATA, "images", st + ".exr"), cv2.IMREAD_UNCHANGED)
        rgb = exr[..., :3][..., ::-1].astype(np.float64)  # BGR -> RGB
        png = (srgb(rgb) * 255 + 0.5).astype(np.uint8)
        d = os.path.join(inp, f"view_{st}")
        os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, "frame000.png"), png[..., ::-1])
        m = cv2.imread(os.path.join(DATA, "masks", st + ".png"), cv2.IMREAD_GRAYSCALE)
        os.makedirs(os.path.join(OUT, "masks"), exist_ok=True)
        cv2.imwrite(os.path.join(OUT, "masks", st + ".png"), m)
        meta["frames"][st] = {"group": GROUP[st], "dir": f"view_{st}"}
        print(st, "group", GROUP[st], "mean sRGB", round(float(png.mean()), 2))
    json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
