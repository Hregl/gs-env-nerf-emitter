"""§4.5 check 2: which incident directions carry the lobe's extra radiance?

Reuses the §4.3 path dump (frame 0129, GS light).  Bins paths by the dumped
incident direction (si.wi) into 24 x 48 equal-angle bins and accumulates
luminance of w*Le per bin, separately for the lobe and control pixel sets,
normalised by the number of pixels in each set (lobe 1,191, control 2,381).

Reports:
  - validation: per-bin sums reproduce the per-pixel radiance of each region
    and match the archived 256 spp render;
  - the bins with the largest positive (lobe - control) contribution, their
    direction vectors and shares of the total positive difference;
  - surface and background/miss paths separately.

Outputs: results/teapot_0129_directions/{bins.npz, summary.json}
"""
import json
import os

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np

OUT = r"D:/projPaperNew/results/teapot_0129_directions"
PATHS = r"D:/projPaperNew/results/teapot_0129_paths/paths.npz"
EXR = (r"D:/projPaperNew/third_party/nerf-emitter-main/results/synthetic/"
       "teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320/sdf-nerfacto/v1/novel256")
DATA = (r"D:/projPaperNew/third_party/nerf-emitter-main/data/instant-ngp/"
        "teapot-unirough-0.2_in_bedroom_v2_rotated")
NTH, NPH = 24, 48


def lum(x):
    return x[..., 0] * 0.2126 + x[..., 1] * 0.7152 + x[..., 2] * 0.0722


def load_exr(p):
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    return im[..., :3][..., ::-1].astype(np.float32)


def main():
    os.makedirs(OUT, exist_ok=True)
    z = np.load(PATHS)
    P, W, WT, LE = z["p"], z["wi"], z["w"], z["Le"]
    px, py = z["px"], z["py"]
    lobe, ctrl, inside = z["lobe"], z["control"], z["inside"]
    v = W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)
    theta = np.arccos(np.clip(v[:, 2], -1, 1))          # 0..pi
    phi = np.arctan2(v[:, 1], v[:, 0])                  # -pi..pi
    ti = np.clip((theta / np.pi * NTH).astype(int), 0, NTH - 1)
    pi_ = np.clip(((phi + np.pi) / (2 * np.pi) * NPH).astype(int), 0, NPH - 1)
    bin_id = ti * NPH + pi_
    contrib = lum(WT * LE)                              # per-path luminance
    n_lobe, n_ctrl = int(lobe.sum()), int(ctrl.sum())

    def accum(mask):
        out = np.zeros(NTH * NPH, np.float64)
        np.add.at(out, bin_id[mask], contrib[mask])
        return out

    sets = {}
    for tag, m in (("lobe", lobe), ("control", ctrl),
                   ("lobe_surface", lobe & inside), ("control_surface", ctrl & inside),
                   ("lobe_background", lobe & ~inside), ("control_background", ctrl & ~inside)):
        sets[tag] = accum(m)
    lobe_pc = sets["lobe"] / n_lobe
    ctrl_pc = sets["control"] / n_ctrl
    diff = lobe_pc - ctrl_pc

    # validation against the archived 256 spp render (linear luminance)
    pred = load_exr(os.path.join(EXR, "0129.exr"))
    y = lum(pred)
    m_lobe = np.zeros((512, 512), bool); m_lobe[py[lobe], px[lobe]] = True
    m_ctrl = np.zeros((512, 512), bool); m_ctrl[py[ctrl], px[ctrl]] = True
    val = {"dump_lobe_perpix": float(lobe_pc.sum()),
           "dump_control_perpix": float(ctrl_pc.sum()),
           "render256_lobe_mean": float(y[m_lobe].mean()),
           "render256_control_mean": float(y[m_ctrl].mean())}

    pos = np.clip(diff, 0, None)
    total_pos = float(pos.sum())
    order = np.argsort(-diff)
    rows = []
    for b in order[:15]:
        t = (b // NPH + 0.5) / NTH * np.pi
        p = (b % NPH + 0.5) / NPH * 2 * np.pi - np.pi
        d = np.array([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)])
        rows.append({"bin": int(b), "theta_deg": float(np.degrees(t)),
                     "phi_deg": float(np.degrees(p)), "dir": d.tolist(),
                     "lobe_perpix": float(lobe_pc[b]), "control_perpix": float(ctrl_pc[b]),
                     "diff": float(diff[b]),
                     "share_of_positive": float(diff[b] / total_pos) if total_pos > 0 else 0.0})
    cum = np.cumsum([max(r["diff"], 0) for r in rows]) / total_pos if total_pos > 0 else []
    rep = {"n_paths": int(len(P)), "n_pixels": {"lobe": n_lobe, "control": n_ctrl},
           "validation": val, "total_diff_perpix": float(diff.sum()),
           "total_positive_diff": total_pos,
           "background": {"lobe_perpix": float((sets["lobe_background"] / n_lobe).sum()),
                          "control_perpix": float((sets["control_background"] / n_ctrl).sum())},
           "top_bins": rows,
           "cumulative_share_top1_5_10_15": [float(cum[0]), float(cum[4]), float(cum[9]), float(cum[14])]
           if len(cum) == 15 else None}
    print(json.dumps(rep, indent=1))
    json.dump(rep, open(os.path.join(OUT, "summary.json"), "w"), indent=2)
    np.savez_compressed(os.path.join(OUT, "bins.npz"), diff=diff, lobe_pc=lobe_pc,
                        ctrl_pc=ctrl_pc, n_theta=NTH, n_phi=NPH)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
