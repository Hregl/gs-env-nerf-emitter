"""§4.16 (new light-validation line): synthetic room with GT incident light.

Builds a Mitsuba room (diffuse walls, ceiling area lamp, two blocks), renders
200 orbit views (train 0..179, test 180..199) and GT incident-radiance maps at
three held-out positions (object centre and +/-0.5 m), then fits a GS shell
from the training backgrounds and compares it with the GT maps.

Step 1 (this script): scene + renders.
Outputs: results/lightval/{images/, incident/, cameras.json, scene.xml}
"""
import os, json, math
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np, cv2
OUT = r"D:/projPaperNew/results/lightval"
CENTER = np.array([0.0, 0.0, 1.2])
POSITIONS = {"pos0": CENTER, "posL": CENTER + np.array([-0.5, 0, 0]), "posR": CENTER + np.array([0.5, 0, 0])}
N_VIEWS = 200
RES = 512
SPP = 64
def scene_dict(cam_to_world, spp=SPP, res=RES, spherical=None):
    d = {
        "type": "scene",
        "integrator": {"type": "path", "max_depth": 6},
        "sensor": {"type": "perspective", "fov": 55.0,
                   "to_world": cam_to_world,
                   "film": {"type": "hdrfilm", "width": res, "height": res, "pixel_format": "rgb",
                            "rfilter": {"type": "box"}},
                   "sampler": {"type": "independent", "sample_count": spp}},
        "floor": {"type": "rectangle", "to_world": mi_transform("floor"), "bsdf": {"type": "diffuse", "reflectance": 0.55}},
        "ceil": {"type": "rectangle", "to_world": mi_transform("ceil"), "bsdf": {"type": "diffuse", "reflectance": 0.55}},
        "wxm": {"type": "rectangle", "to_world": mi_transform("wxm"), "bsdf": {"type": "diffuse", "reflectance": 0.45}},
        "wxp": {"type": "rectangle", "to_world": mi_transform("wxp"), "bsdf": {"type": "diffuse", "reflectance": 0.45}},
        "wym": {"type": "rectangle", "to_world": mi_transform("wym"), "bsdf": {"type": "diffuse", "reflectance": 0.45}},
        "wyp": {"type": "rectangle", "to_world": mi_transform("wyp"), "bsdf": {"type": "diffuse", "reflectance": 0.45}},
        "block1": {"type": "cube", "to_world": mi_transform("block1"), "bsdf": {"type": "diffuse", "reflectance": 0.5}},
        "block2": {"type": "cube", "to_world": mi_transform("block2"), "bsdf": {"type": "diffuse", "reflectance": 0.5}},
        "lamp": {"type": "rectangle", "to_world": mi_transform("lamp"),
                 "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [25.0, 23.0, 20.0]}}},
    }
    if spherical is not None:
        d["sensor"] = spherical
    return d
def mi_transform(name):
    import mitsuba as mi
    T = mi.ScalarTransform4f
    if name == "floor": return T.translate([0,0,0]) @ T.scale([2.0,2.0,1.0])
    if name == "ceil": return T.translate([0,0,2.8]) @ T.rotate([1,0,0],180) @ T.scale([2.0,2.0,1.0])
    if name == "wxm": return T.translate([-2,0,1.4]) @ T.rotate([0,1,0],90) @ T.scale([1.4,2.0,1.0])
    if name == "wxp": return T.translate([2,0,1.4]) @ T.rotate([0,1,0],-90) @ T.scale([1.4,2.0,1.0])
    if name == "wym": return T.translate([0,-2,1.4]) @ T.rotate([1,0,0],-90) @ T.scale([2.0,1.4,1.0])
    if name == "wyp": return T.translate([0,2,1.4]) @ T.rotate([1,0,0],90) @ T.scale([2.0,1.4,1.0])
    if name == "block1": return T.translate([1.25,0.85,0.65]) @ T.scale([0.22,0.5,0.65])
    if name == "block2": return T.translate([-1.25,-0.8,0.55]) @ T.scale([0.25,0.35,0.55])
    if name == "lamp": return T.translate([-1.98,0,1.3]) @ T.rotate([0,1,0],90) @ T.scale([0.5,0.5,1.0])
    raise KeyError(name)
def look_at(origin, target):
    import mitsuba as mi
    o = np.asarray(origin, float); t = np.asarray(target, float)
    f = t - o; f /= np.linalg.norm(f)
    up = np.array([0,0,1.0])
    r = np.cross(f, up); n = np.linalg.norm(r)
    if n < 1e-6:
        up = np.array([0,1.0,0]); r = np.cross(f, up); n = np.linalg.norm(r)
    r /= n; u = np.cross(f, r)
    M = np.eye(4); M[:3,0]=r; M[:3,1]=u; M[:3,2]=-f; M[:3,3]=o
    import mitsuba as mi
    return mi.ScalarTransform4f(M.tolist())
def main():
    global mi_transform
    import mitsuba as mi; mi.set_variant("cuda_ad_rgb")
    sys = __import__("sys"); sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python")
    import sensors.spherical_sensor  # noqa: registers 'spherical'
    os.makedirs(os.path.join(OUT,"images"), exist_ok=True)
    os.makedirs(os.path.join(OUT,"incident"), exist_ok=True)
    # camera orbit
    cams=[]
    for i in range(N_VIEWS):
        az = 2*math.pi*(i%20)/20 + 0.37*(i//20)
        el = math.radians(-16 + 28*(i//20)/9.0)
        r = 0.62
        o = CENTER + r*np.array([math.cos(el)*math.cos(az), math.cos(el)*math.sin(az), math.sin(el)])
        cams.append(o)
    json.dump({"centers": [c.tolist() for c in cams], "target": CENTER.tolist(), "positions": {k: v.tolist() for k,v in POSITIONS.items()}}, open(os.path.join(OUT,"cameras.json"),"w"), indent=2)
    base = scene_dict(mi.ScalarTransform4f.translate([0,0,1.0]) @ mi.ScalarTransform4f.scale([1,1,1]))
    scene = mi.load_dict(base)
    params = mi.traverse(scene)
    for i,o in enumerate(cams):
        params["sensor.to_world"] = look_at(o, CENTER)
        params.update()
        img = mi.render(scene, spp=SPP)
        a = np.asarray(img[...,:3], dtype=np.float32)
        cv2.imwrite(os.path.join(OUT,"images",f"{i:04d}.exr"), a[...,::-1])
    print("views rendered", flush=True)
    # GT incident maps at positions (spherical sensor)
    for name,p in POSITIONS.items():
        sph = {"type": "spherical",
               "to_world": mi.ScalarTransform4f.translate(p.tolist()),
               "film": {"type": "hdrfilm", "width": 256, "height": 128, "pixel_format": "rgb",
                        "rfilter": {"type": "box"}},
               "sampler": {"type": "independent", "sample_count": 256}}
        sc = mi.load_dict(scene_dict(None, spherical=sph))
        img = mi.render(sc, spp=256)
        a = np.asarray(img[...,:3], dtype=np.float32)
        cv2.imwrite(os.path.join(OUT,"incident",name+".exr"), a[...,::-1])
        print("incident", name, float(a.mean()), flush=True)
    print("wrote", OUT)
if __name__ == "__main__":
    main()
