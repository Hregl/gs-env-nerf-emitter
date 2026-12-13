"""§4.54 lamp support and boundary geometry from the build views.

Reproduces the seven strict lamp points, then for every build view projects
them into the observed bright lamp mask and records the blob area, centroid,
radiance and offset.  The physical lamp radius is estimated as
angular_radius x camera distance (median over views); the lamp plane faces the
room centre.  Outputs the lamp geometry for the bounded candidate light.
"""
import json, os, time
import cv2
import numpy as np
import torch
import yaml
from pathlib import Path
from scipy import ndimage

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = (REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320/"
       "sdf-nerfacto/v1/eval_config.yml")
DEPTH = r"D:/projPaperNew/results/background_depth/depth_check.json"
OUT = r"D:/projPaperNew/results/teapot_lamp_geo_54"
POSITIONS = [4, 15, 26, 37]


def strict_points():
    points = json.load(open(DEPTH))["depth_check"]["groups"]
    emitters = []
    for g, info in points.items():
        for r in info["accepted"]:
            emitters.append((np.array(r["center"], float), r["support"],
                             r["median_reproj_px"], float(g)))
    merged = []
    emitters.sort(key=lambda t: -t[1])
    for P, s, e, g in emitters:
        for m in merged:
            if np.linalg.norm(m["P"] - P) < 0.05:
                m["members"].append((P, s, e, g))
                m["P"] = np.mean([x[0] for x in m["members"]], 0)
                m["support"] = max(m["support"], s)
                m["err"] = min(m["err"], e)
                m["groups"].add(g)
                break
        else:
            merged.append({"P": P, "members": [(P, s, e, g)], "support": s,
                           "err": e, "groups": {g}})
    return [m for m in merged if m["support"] >= 8 and m["err"] <= 8 and len(m["groups"]) >= 2]


def main():
    os.makedirs(OUT, exist_ok=True)
    strict = strict_points()
    P = np.stack([m["P"] for m in strict])
    print("strict lamps", len(strict), np.round(P, 4), flush=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    dm = pipeline.datamanager
    cams = dm.mi_train_dataset.cameras
    c2w = cams.camera_to_worlds.numpy()
    files = [os.path.basename(str(x)) for x in dm.train_dataset._dataparser_outputs.image_filenames]
    rots = [float(pipeline.rotater.unique_rotations[int(pipeline.rotater.map_rotation_ids(j))])
            for j in range(len(files))]
    build = []
    for g in sorted(set(rots)):
        js = [j for j in range(len(files)) if rots[j] == g]
        js.sort(key=lambda j: files[j])
        val = {js[p] for p in POSITIONS}
        build += [j for j in js if j not in val]
    print("build views", len(build), flush=True)
    # fov per camera (x_fov in degrees -> radians)
    fov = float(np.mean(cams.fov_x)) if hasattr(cams, "fov_x") else 60.0
    print("fov_x mean", fov, flush=True)
    rec = [{"P": P[i].tolist(), "support": [], "areas": [], "offsets": [], "rad": [],
            "radius_room": [], "views": []} for i in range(len(P))]
    for j in build:
        name = files[j]
        im = cv2.imread(os.path.join(DATA, "images", name), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
        m = cv2.imread(os.path.join(DATA, "masks", name.replace(".exr", ".png")),
                       cv2.IMREAD_UNCHANGED)
        if m.ndim == 3:
            m = m[..., 0]
        mask = m > 128
        lamp = (~mask) & (im.mean(-1) > 20.0)
        lab, ncomp = ndimage.label(lamp)
        R, C = c2w[j, :3, :3], c2w[j, :3, 3]
        pc = (P - C) @ R
        front = pc[:, 2] < -1e-9
        u = 256.0 * pc[:, 0] / np.where(front, -pc[:, 2], 1.0) + 256.0
        v = -256.0 * pc[:, 1] / np.where(front, -pc[:, 2], 1.0) + 256.0
        inimg = front & (u >= 0) & (u < 512) & (v >= 0) & (v < 512)
        for i in range(len(P)):
            if not inimg[i]:
                continue
            ui, vi = int(round(u[i])), int(round(v[i]))
            # nearest labelled lamp pixel within 3 px
            patch = lab[max(0, vi - 3):vi + 4, max(0, ui - 3):ui + 4]
            vals = patch[patch > 0]
            if len(vals) == 0:
                continue
            lid = np.bincount(vals).argmax()
            comp = lab == lid
            area = int(comp.sum())
            ys, xs = np.where(comp)
            cy, cx = ys.mean(), xs.mean()
            r_px = np.sqrt(area / np.pi)
            dist = float(np.linalg.norm(P[i] - C))
            ang = r_px * (np.deg2rad(fov) / 512.0)
            rec[i]["support"].append(name)
            rec[i]["areas"].append(area)
            rec[i]["offsets"].append(float(np.hypot(cx - u[i], cy - v[i])))
            rec[i]["rad"].append(float(im.mean(-1)[comp].mean()))
            rec[i]["radius_room"].append(float(ang * dist))
            rec[i]["views"].append({"file": name, "area": area, "offset": float(np.hypot(cx - u[i], cy - v[i])),
                                    "rad": float(im.mean(-1)[comp].mean()), "r_room": float(ang * dist)})
    out = {"fov_x": fov, "lamps": []}
    for i in range(len(P)):
        r = rec[i]
        if not r["support"]:
            print("lamp", i, "no support", flush=True)
            continue
        n = P[i] - 0.5
        n /= np.linalg.norm(n)
        lamp = {"P": P[i].tolist(), "normal_toward_centre": n.tolist(),
                "n_support": len(r["support"]),
                "support_frac": len(r["support"]) / len(build),
                "area_median": float(np.median(r["areas"])),
                "offset_median": float(np.median(r["offsets"])),
                "offset_p90": float(np.percentile(r["offsets"], 90)),
                "radiance_median": float(np.median(r["rad"])),
                "radius_room_median": float(np.median(r["radius_room"])),
                "views": r["views"]}
        out["lamps"].append(lamp)
        print("lamp", i, "support", len(r["support"]), "area", lamp["area_median"],
              "offset med/p90", round(lamp["offset_median"], 2), round(lamp["offset_p90"], 2),
              "rad", round(lamp["radiance_median"], 2),
              "r_room", round(lamp["radius_room_median"], 4), flush=True)
    json.dump(out, open(os.path.join(OUT, "lamps.json"), "w"), indent=2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
