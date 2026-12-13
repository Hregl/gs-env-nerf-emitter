"""§2.72: Teapot acceptance row (glossy material + geometry + light source).

For one arm (NeRF baseline or a GS arm) this prints:
  * relight PSNR/SSIM/LPIPS per env + mean (metric.json)
  * novel-view PSNR/SSIM/LPIPS (novel_metric.json, official eval.py)
  * Chamfer to the released GT mesh (gt_face.ply, bidirectional nearest
    vertex, mean absolute and mean squared)
  * the recovered roughness scalar (the unirough-0.2 scene optimises one
    global roughness; GT = 0.2)
  * the base-colour statistics in the SDF surface band (|sdf| < 0.02)
  * the light source recorded in the arm's config (gs_env_checkpoint)

Usage: python experiments/teapot_acceptance.py <arm>
  arm keywords: nerf, gs_frozen, gs_gain
"""
import json
import os
import sys

import numpy as np
import torch
from scipy.spatial import cKDTree

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
ENVS = ("lythwood", "ballroom", "cathedral_prerotate")
GT_MESH = r"D:/_tmp/shape_data/shape_data/teapot-unirough-0.2/gt_face.ply"
ARMS = {
    "nerf": "teapot-unirough-0.2_bedroom_v2",
    "gs_frozen": "teapot-unirough-0.2_bedroom_v2_gs_frozen",
    "gs_gain": "teapot-unirough-0.2_bedroom_v2_gs_gain",
    "s16est_u24": "teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43",
    "s16est_u64": "teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_cont64",
    "s16est_u160": "teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u160",
    "s16est_u320": "teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320",
}


def read_ply_vertices(path):
    with open(path, "rb") as f:
        hdr = b""
        while True:
            line = f.readline()
            hdr += line
            if line.strip() == b"end_header":
                break
        h = hdr.decode("ascii", errors="ignore")
        nv = int([l for l in h.splitlines() if l.startswith("element vertex")][0].split()[-1])
        props = []
        for l in h.splitlines():
            if l.startswith("element face"):
                break
            if l.startswith("property"):
                p = l.split()
                props.append((p[-2], p[-1]))
        dt = {"float": "f4", "double": "f8", "uchar": "u1", "int": "i4", "uint": "u4"}
        sizes = [np.dtype(dt[t]).itemsize for t, _ in props]
        stride = sum(sizes)
        buf = np.frombuffer(f.read(nv * stride), dtype=np.uint8).reshape(nv, stride)
        out = np.zeros((nv, 3), np.float64)
        names = [n for _, n in props]
        for j, n in enumerate(("x", "y", "z")):
            k = names.index(n)
            off = sum(sizes[:k])
            out[:, j] = buf[:, off:off + sizes[k]].copy().view(dt[props[k][0]]).ravel()
        return out


def main():
    arm = sys.argv[1] if len(sys.argv) > 1 else "nerf"
    exp = ARMS[arm]
    res = os.path.join(REPO, "results/synthetic", exp, "sdf-nerfacto/v1")
    out = os.path.join(REPO, "outputs/synthetic", exp, "sdf-nerfacto/v1")
    lines = [f"=== arm: {arm} ({exp})"]
    cfg = open(os.path.join(out, "config.yml"), encoding="utf-8", errors="ignore").read()
    light = "none (released GT env.exr loaded by the Mitsuba/NeRF emitter)"
    for l in cfg.splitlines():
        if "gs_env_checkpoint" in l:
            light = l.split(":", 1)[1].strip() or "none"
            break
    lines.append(f"light source (config): {light}")
    # relight
    ps = []
    for e in ENVS:
        p = os.path.join(res, e, "metric.json")
        if not os.path.exists(p):
            lines.append(f"relight {e}: missing")
            continue
        d = json.load(open(p))["results"]
        ps.append(d["psnr"])
        lines.append(f"relight {e:20s} psnr {d['psnr']:.3f}  ssim {d['ssim']:.4f}  "
                     f"lpips {d['lpips']:.4f}  mape {d['mape']:.4f}")
    if len(ps) == 3:
        lines.append(f"relight MEAN          psnr {np.mean(ps):.3f}")
    # novel
    p = os.path.join(res, "novel_metric.json")
    if not os.path.exists(p):
        p = os.path.join(res, "novel_metric64.json")
    if os.path.exists(p):
        d = json.load(open(p))["results"]
        lines.append(f"novel_view            psnr {d['psnr']:.3f} +- {d['psnr_std']:.3f}  "
                     f"ssim {d['ssim']:.4f}  lpips {d['lpips']:.4f}")
    else:
        lines.append("novel_view: missing (eval.py not run yet)")
    # chamfer
    mesh = os.path.join(res, "sdf_marching_cubes_mesh.ply")
    if os.path.exists(mesh):
        A = read_ply_vertices(mesh)
        G = read_ply_vertices(GT_MESH)
        da, _ = cKDTree(G).query(A)
        db, _ = cKDTree(A).query(G)
        lines.append(f"chamfer (gt_face)     mean_abs {0.5*(da.mean()+db.mean()):.3e}  "
                     f"mean_sq {0.5*((da**2).mean()+(db**2).mean()):.3e}  "
                     f"(ours->gt {da.mean():.3e}, gt->ours {db.mean():.3e})")
    else:
        lines.append("chamfer: mesh missing")
    # material
    ck = os.path.join(out, "nerfstudio_models/step-000002319.ckpt")
    if os.path.exists(ck):
        d = torch.load(ck, map_location="cpu", weights_only=False)["pipeline"]
        sdf = d["SamplingIntegrator.sdf.data"].numpy()[..., 0]
        alb = d["principled-bsdf.base_color.volume.data"].numpy()
        rough = d["principled-bsdf.roughness.volume.data"].numpy()
        band = np.abs(sdf) < 0.02
        a = alb[band]
        lines.append(f"roughness             {float(rough.reshape(-1)[0]):.4f} (GT 0.2)")
        lines.append(f"albedo band           mean {np.round(a.mean(0), 3)}  "
                     f"std {np.round(a.std(0), 3)}  n={int(band.sum())}")
    else:
        lines.append("material: checkpoint missing")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
