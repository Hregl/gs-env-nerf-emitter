"""§5.12 native-image closure on rendered formal raw/denoised pairs.

Verifies J+JC = CT+CZ and J+SU = UC+UO on independently rendered native
images using regions512.closure on full and foreground masks, both hosts,
all 16 internal frames and both seeds.  Also reports denoised (nonlinear)
closure as diagnostic only and verifies mask count consistency.
"""
import argparse, json, os, sys
import cv2
import numpy as np

ROOT = r"D:/projPaperNew"
for _p in (ROOT + "/Head_5_12", ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import regions512 as R512
from audit512 import FRAMES, HOSTS, SEEDS

DATA = ROOT + "/third_party/nerf-emitter-main/data/instant-ngp/head_in_staircase_v2_rotated"
TAGS = ["J256", "JC256", "CT256", "CZ256", "UC256", "UO256", "SU256"]


def load_npz(evaldir, host, tag):
    return np.load(os.path.join(evaldir, f"{host}_{tag}_lin.npz"))


def get_pair(npz, stem, seed):
    return (np.asarray(npz[f"{stem}_{seed}_raw"], np.float64),
            np.asarray(npz[f"{stem}_{seed}_den"], np.float64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default=ROOT + "/results/head_shared_512/eval")
    ap.add_argument("--masks-dir", default=ROOT + "/results/head_shared_512/masks")
    ap.add_argument("--frames", default=",".join(FRAMES))
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--hosts", default=",".join(HOSTS))
    ap.add_argument("--out", default=ROOT + "/results/head_shared_512/pairclosure512.json")
    args = ap.parse_args()
    frames = [x.strip() for x in args.frames.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    hosts = [x.strip() for x in args.hosts.split(",") if x.strip()]
    out = {"eval_dir": args.eval_dir, "masks_dir": args.masks_dir,
           "frames": frames, "seeds": seeds, "hosts": hosts,
           "records": {}, "checks": {}}
    full = np.ones((512, 512), bool)
    all_ok = True
    for host in hosts:
        npzs = {t: load_npz(args.eval_dir, host, t) for t in TAGS}
        for stem in frames:
            fg = cv2.imread(os.path.join(DATA, "masks", stem + ".png"),
                            cv2.IMREAD_GRAYSCALE)
            if fg.shape[:2] != (512, 512):
                fg = cv2.resize(fg, (512, 512), interpolation=cv2.INTER_AREA)
            fg = fg > 127
            for seed in seeds:
                mp = os.path.join(args.masks_dir, f"{host}_{stem}_{seed}_masks.npz")
                mrec = {}
                if os.path.exists(mp):
                    mz = np.load(mp)
                    co = mz["cnt_obj"].astype(np.int64)
                    cc = mz["cnt_cam"].astype(np.int64)
                    ca = mz["cnt_all"].astype(np.int64)
                    regs = R512.masks(fg, co, cc)
                    mrec = {
                        "counts_present": True,
                        "cnt_all_equals_sum": bool(np.array_equal(ca, co + cc)),
                        "cnt_obj_minmax": [int(co.min()), int(co.max())],
                        "cnt_cam_minmax": [int(cc.min()), int(cc.max())],
                        "cnt_all_minmax": [int(ca.min()), int(ca.max())],
                        "n_pixel_counts_ne_256": int((ca != 256).sum()),
                        "region_pixels": {k: int(v.sum()) for k, v in regs.items()},
                        "mask_sha_ok": bool(
                            str(mz["mixed_mask_sha16"].item()) ==
                            __import__("hashlib").sha256(
                                ((co > 0) & (cc > 0)).reshape(-1).tobytes()
                            ).hexdigest()[:16]),
                    }
                else:
                    mrec = {"counts_present": False}
                raw = {}; den = {}
                for t in TAGS:
                    raw[t], den[t] = get_pair(npzs[t], stem, seed)
                rec = {"mask": mrec, "identities": {}}
                for name, full_tag, p_tag, q_tag in (
                        ("J_JC_eq_CT_CZ", "JC256", "CT256", "CZ256"),
                        ("J_SU_eq_UC_UO", "SU256", "UC256", "UO256")):
                    cr = {}
                    for mk, mask in (("full", full), ("fg", fg)):
                        c_raw = R512.closure(raw["J256"], raw[full_tag],
                                             raw[p_tag], raw[q_tag], mask)
                        c_den = R512.closure(den["J256"], den[full_tag],
                                             den[p_tag], den[q_tag], mask)
                        cr[mk] = {"raw": c_raw, "den_diagnostic": c_den,
                                  "denom_j_l1": float(np.abs(
                                      raw["J256"][mask].astype(np.float64)).sum()),
                                  "denom_j_l1_den": float(np.abs(
                                      den["J256"][mask].astype(np.float64)).sum())}
                    rec["identities"][name] = cr
                ok = bool(
                    mrec.get("counts_present", False) and
                    mrec.get("cnt_all_equals_sum", False) and
                    all(rec["identities"][id_][mk]["raw"]["base_rel"] <= 1e-4
                        for id_ in rec["identities"] for mk in ("full", "fg")))
                rec["ok"] = ok
                out["records"][f"{host}_{stem}_{seed}"] = rec
                all_ok = all_ok and ok
                v1 = rec["identities"]["J_JC_eq_CT_CZ"]["full"]["raw"]
                v2 = rec["identities"]["J_SU_eq_UC_UO"]["full"]["raw"]
                print(f"[pairclose512 {host} {stem} {seed}] "
                      f"J+JC={v1['base_rel']:.2e} J+SU={v2['base_rel']:.2e} "
                      f"max={max(v1['max_abs'],v2['max_abs']):.2e} ok={ok}",
                      flush=True)
        for t in TAGS:
            npzs[t].close()
    out["all_ok"] = bool(all_ok)
    # aggregate worst
    w = {"raw_base_rel": 0.0, "raw_fg_base_rel": 0.0, "raw_max_abs": 0.0}
    for rec in out["records"].values():
        for id_ in rec["identities"].values():
            for mk in ("full", "fg"):
                v = id_[mk]["raw"]
                w["raw_base_rel"] = max(w["raw_base_rel"], float(v["base_rel"]))
                if mk == "fg":
                    w["raw_fg_base_rel"] = max(w["raw_fg_base_rel"], float(v["base_rel"]))
                w["raw_max_abs"] = max(w["raw_max_abs"], float(v["max_abs"]))
    out["worst"] = w
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("[pairclosure512] all_ok", all_ok, "worst", w, args.out, flush=True)


if __name__ == "__main__":
    main()
