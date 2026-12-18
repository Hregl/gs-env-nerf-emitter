"""Formal (16 frames x 2 seeds x 256 spp) deposited-image row statistics per
diagnostic mode, computed from native formal raw renders relative to J.

Definitions:
  D[p] = raw_mode[p] - raw_J[p]  (linear RGB, same host/frame/seed, paired)
  deposited pixel = pixel with any nonzero channel in D (and >1e-6 sensitivity)
  signedY = sum_p (D[p] @ Y); absY = sum_p |D[p] @ Y|
  Y_absrgb = sum_p (|D[p]| @ Y); sumsq_rgb = sum_p,c D^2; sumsq_Y = sum_p (D@Y)^2
Actual rows / selected rows / label partition come from the native formal
diagnostic counters in eval/{host}_{CT,CZ,UC,UO}256.json.
"""
import json, os
import numpy as np

ROOT = r"D:/projPaperNew"
OUT = ROOT + "/results/head_shared_512"
EVAL = OUT + "/eval"
HOSTS = ["gs", "nerf"]
FRAMES = ("0004 0016 0028 0041 0054 0066 0078 0091 0104 0116 0128 "
          "0141 0154 0166 0178 0191").split()
SEEDS = [1, 1001]
MODES = ["CT", "CZ", "UC", "UO"]
Y = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
LABELS = ["I_obj", "I_cam", "B", "R_shell", "R_other",
          "C_blocked", "C_shell", "C_other"]


def load_raw(host, tag, f, seed):
    z = np.load(os.path.join(EVAL, f"{host}_{tag}256_lin.npz"), allow_pickle=False)
    return np.asarray(z[f"{f}_{seed}_raw"], dtype=np.float64)


def main():
    out = {"round": "5.12", "definition": __doc__, "hosts": {}}
    for h in HOSTS:
        rec = {"partition511_total": {k: 0 for k in LABELS}, "modes": {}}
        for tag in MODES:
            js = json.load(open(os.path.join(EVAL, f"{h}_{tag}256.json"),
                                encoding="utf-8"))
            for k in LABELS:
                rec["partition511_total"][k] += int(
                    js["frames"][FRAMES[0]]["seeds"][str(SEEDS[0])]["stats"]
                    ["partition511"][k]) * 0  # filled from CT only below
            mode = {"n_images": len(FRAMES) * len(SEEDS),
                    "selected_rows": 0, "C_rows": 0,
                    "selected_rows_by_label": {k: 0 for k in LABELS},
                    "C_blocked_detail": {"near_to_shell": 0, "two_near": 0,
                                         "cutoff": 0, "zero_transport": 0,
                                         "other": 0, "total": 0},
                    "deposited": {
                        "n_pixels_any_nonzero": 0, "n_pixels_gt_1e-6": 0,
                        "signed_rgb_sum": [0.0, 0.0, 0.0],
                        "abs_rgb_sum": [0.0, 0.0, 0.0],
                        "signed_Y": 0.0, "abs_Y": 0.0, "Y_absrgb": 0.0,
                        "sumsq_rgb": 0.0, "sumsq_Y": 0.0, "max_abs_rgb": 0.0},
                    "per_frame_seed": {}}
            for f in FRAMES:
                for seed in SEEDS:
                    st = js["frames"][f]["seeds"][str(seed)]["stats"]
                    dg = st.get("diag") or {}
                    mode["selected_rows"] += int(st.get("selected_rows", 0))
                    for k in LABELS:
                        mode["selected_rows_by_label"][k] += int(
                            (st.get("selected_by_label") or {}).get(k, 0))
                    if tag in ("CT", "CZ"):
                        mode["C_rows"] += int(dg.get("C_rows", 0))
                        for k, v in (dg.get("C_blocked_detail") or {}).items():
                            if k in mode["C_blocked_detail"]:
                                mode["C_blocked_detail"][k] += int(v)
                    d = load_raw(h, tag, f, seed) - load_raw(h, "J", f, seed)
                    y = d @ Y
                    nz = (d != 0).any(axis=-1)
                    gt = (np.abs(d).max(axis=-1) > 1e-6)
                    dep = mode["deposited"]
                    dep["n_pixels_any_nonzero"] += int(nz.sum())
                    dep["n_pixels_gt_1e-6"] += int(gt.sum())
                    dep["signed_rgb_sum"] = [
                        dep["signed_rgb_sum"][c] + float(d[..., c].sum())
                        for c in range(3)]
                    dep["abs_rgb_sum"] = [
                        dep["abs_rgb_sum"][c] + float(np.abs(d[..., c]).sum())
                        for c in range(3)]
                    dep["signed_Y"] += float(y.sum())
                    dep["abs_Y"] += float(np.abs(y).sum())
                    dep["Y_absrgb"] += float((np.abs(d) @ Y).sum())
                    dep["sumsq_rgb"] += float((d * d).sum())
                    dep["sumsq_Y"] += float((y * y).sum())
                    dep["max_abs_rgb"] = max(dep["max_abs_rgb"],
                                             float(np.abs(d).max()))
                    mode["per_frame_seed"][f"{f}_{seed}"] = {
                        "selected_rows": int(st.get("selected_rows", 0)),
                        "deposited_pixels_nonzero": int(nz.sum()),
                        "deposited_pixels_gt_1e-6": int(gt.sum()),
                        "signed_Y": float(y.sum()),
                        "abs_Y": float(np.abs(y).sum()),
                        "sumsq_rgb": float((d * d).sum()),
                        "sumsq_Y": float((y * y).sum()),
                        "selected_by_label": dict(st.get("selected_by_label") or {}),
                    }
            rec["modes"][tag] = mode
        # partition511 total over all 32 images from CT JSON
        js = json.load(open(os.path.join(EVAL, f"{h}_CT256.json"), encoding="utf-8"))
        for k in LABELS:
            rec["partition511_total"][k] = int(sum(
                js["frames"][f]["seeds"][str(s)]["stats"]["partition511"][k]
                for f in FRAMES for s in SEEDS))
        out["hosts"][h] = rec
        print(f"[rowstats] {h} done", flush=True)
    p = OUT + "/formal_rowstats512.json"
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("[rowstats] wrote", p, flush=True)


if __name__ == "__main__":
    main()
