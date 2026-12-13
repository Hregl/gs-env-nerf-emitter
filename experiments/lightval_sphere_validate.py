"""§4.30: independent Mitsuba check of the glossy-sphere evaluator."""
import os, json, math, sys
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np, cv2
OUT = r"D:/projPaperNew/results/lightval"
V = np.array([0.0, 0.0, 1.0])
NCHK = np.array([math.sqrt(3) / 2, 0.0, 0.5])
MIR = 2 * (NCHK @ V) * NCHK - V  # (sqrt3/2, 0, -1/2)


def save_env(path, W=256, H=128, spot=None):
    yy, xx = np.mgrid[0:H, 0:W]
    phi = 2 * np.pi * (xx + 0.5) / W
    th = np.pi * (yy + 0.5) / H
    d = np.stack([np.sin(phi) * np.sin(th), np.cos(th), -np.cos(phi) * np.sin(th)], -1)
    img = np.ones((H, W, 3), np.float32) * 0.5
    if spot is not None:
        m = (d @ spot) > math.cos(math.radians(6))
        img[m] = 20.0
    cv2.imwrite(path, img[..., ::-1])


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    os.makedirs(os.path.join(OUT, "validate"), exist_ok=True)
    uni = os.path.join(OUT, "validate", "env_uniform.exr")
    spo = os.path.join(OUT, "validate", "env_spot.exr")
    save_env(uni)
    save_env(spo, spot=MIR)
    for tag, envp in (("uniform", uni), ("spot", spo)):
        scene = mi.load_dict({
            "type": "scene",
            "integrator": {"type": "path", "max_depth": 2},
            "sensor": {"type": "perspective", "fov": 45.0,
                       "to_world": mi.ScalarTransform4f.look_at(origin=[0, 0, 3], target=[0, 0, 0], up=[0, 1, 0]),
                       "film": {"type": "hdrfilm", "width": 256, "height": 256, "pixel_format": "rgb",
                                "rfilter": {"type": "box"}},
                       "sampler": {"type": "independent", "sample_count": 256}},
            "env": {"type": "envmap", "filename": envp, "scale": 1.0},
            "sphere": {"type": "sphere", "center": [0, 0, 0], "radius": 0.5,
                       "bsdf": {"type": "principled", "base_color": {"type": "rgb", "value": [0.5, 0.5, 0.5]},
                                "roughness": 0.3}},
        })
        img = np.asarray(mi.render(scene, spp=256)[..., :3])
        # pixel of the surface point with the checked normal
        # camera at (0,0,3) looking -z (Mitsuba look_at); point p = n*0.5
        p = NCHK * 0.5
        # project with fov 45: focal = 128 / tan(22.5)
        fx = 128 / math.tan(math.radians(22.5))
        u = int(128 - fx * p[0] / (3 - p[2]))
        v = int(128 + fx * p[1] / (3 - p[2]))
        # analytic integration over the same env map
        n = NCHK
        ctx = mi.BSDFContext()
        bs = mi.load_dict({"type": "principled", "base_color": {"type": "rgb", "value": [0.5, 0.5, 0.5]},
                           "roughness": 0.3})
        W, H = 256, 128
        yy, xx = np.mgrid[0:H, 0:W]
        phi = 2 * np.pi * (xx + 0.5) / W
        th = np.pi * (yy + 0.5) / H
        d = np.stack([np.sin(phi) * np.sin(th), np.cos(th), -np.cos(phi) * np.sin(th)], -1).reshape(-1, 3)
        env = cv2.imread(envp, cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
        L = env.reshape(-1, 3)
        w = (np.sin(th).reshape(-1) * (4 * np.pi) / (W * H))
        si = mi.SurfaceInteraction3f()
        si.p = mi.Point3f(0, 0, 0)
        si.n = mi.Vector3f(*[float(c) for c in n])
        si.sh_frame = mi.Frame3f(si.n)
        si.wi = mi.Vector3f(*[float(c) for c in V])
        f = np.asarray(bs.eval(ctx, si, mi.Vector3f(*[d[:, c] for c in range(3)]))).reshape(-1, 3)
        ana = (f * L * w[:, None]).sum(0)
        # direct BSDF value at the exact mirror direction
        f_mir = np.asarray(bs.eval(ctx, si, mi.Vector3f(*[float(c) for c in MIR])))
        rep = {"env": tag, "pixel": [u, v], "render_rgb": img[v, u].tolist(),
               "analytic_rgb": ana.tolist(), "bsdf_at_mirror": f_mir.tolist(),
               "n_dot_mir": float(n @ MIR), "render_max": float(img.max())}
        print(rep, flush=True)
        json.dump(rep, open(os.path.join(OUT, "validate", f"check_{tag}.json"), "w"), indent=2)
    print("wrote", os.path.join(OUT, "validate"))


if __name__ == "__main__":
    main()
