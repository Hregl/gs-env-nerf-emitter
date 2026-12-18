"""Independent GT training mask vs native object-sample classification overlap.

Renders the 32 training frames on frozen GS host at 16 spp with film capture
(no ledger/pathstats) and compares per-pixel native object sample counts with
the GT mask (>127).  Also verifies both response seeds selected identical
pixels/groups in blocks and reports zero-response selection counts.
"""
import argparse, json, os, sys, time
import cv2
import numpy as np

ROOT = r"D:/projPaperNew"
for _p in (ROOT + "/experiments", ROOT + "/Head_5_9/Head_5_9",
           ROOT + "/Head_5_10", ROOT + "/Head_5_11",
           ROOT + "/Head_5_12", ROOT + "/tools"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
DATA = ROOT + "/third_party/nerf-emitter-main/data/instant-ngp/head_in_staircase_v2_rotated"
OUT = ROOT + "/results/head_shared_512"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spp", type=int, default=16)
    ap.add_argument("--out", default=OUT + "/validation/maskcheck512.json")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    t0 = time.time()
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import torch
    import head_light59 as HL
    import head_mix512 as M
    from gs_env.shell_cuda import get_shell
    from gs_env import fast_query as fq
    from nerfstudio.utils.mi_util import render_aggregate
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator
    d = HL.setup_host("gs", HL.LIGHT, attach_nerf=False)
    pipeline, scene, dm, rot, env = d["pipeline"], d["scene"], d["dm"], d["rot"], d["env"]
    if int(d["step"]) != 2319:
        raise SystemExit("host step")
    qc = get_shell(env.gs_env, fq.BOUNDARY)
    qc.clear_direction()
    M.install(env, HL.TABLE)
    stem2j, files = HL.frame_index_map(dm)
    box_gen = MitsubaSensorGenerator(
        dm.mi_train_dataset.cameras.to(pipeline.device),
        dm.train_dataparser_outputs.dataparser_scale,
        dm.train_camera_optimizer, filter_type="box")
    TRAIN = "0002 0008 0014 0021 0027 0034 0040 0046 0052 0058 0064 0071 0077 0084 0090 0096 0102 0108 0114 0121 0127 0134 0140 0146 0152 0158 0164 0171 0177 0184 0190 0196".split()
    out = {"spp": args.spp, "frames": {}, "totals": {}, "response_seed_pixels": {},
           "checks": {}}
    tot = {"gt_fg": 0, "native_obj": 0, "inter": 0, "union": 0,
           "gt_only": 0, "native_only": 0, "mixed": 0, "native_cam": 0}
    for frame in TRAIN:
        j = stem2j[frame]
        idx_img = int(dm.cached_train[j].get("image_idx", j))
        sensor = box_gen(j)
        rot.apply_sdf_scene(scene, idx_img)
        rot.apply_mi_sensor(sensor, idx_img)
        m = cv2.imread(os.path.join(DATA, "masks", frame + ".png"),
                       cv2.IMREAD_GRAYSCALE)
        if m.shape[:2] != (512, 512):
            m = cv2.resize(m, (512, 512), interpolation=cv2.INTER_AREA)
        fg = m > 127
        M.begin_unit("gs", frame, 1, cache=None)
        M.set_tag("A", expected_dir_key=None, dir_kind=None,
                  capture_fp=False, capture_film=True, ledger=False,
                  nocache=True, path_stats_paths=())
        raw = render_aggregate(scene, sensor=sensor, spp=args.spp,
                               spp_per_batch=args.spp, power_of_two=False,
                               seed=1, denoise_no_gbuffer=False,
                               params=pipeline.params)
        torch.cuda.synchronize()
        mo = M.take_render_outputs()
        co = mo["cnt_obj"].astype(np.int64)
        cc = mo["cnt_cam"].astype(np.int64)
        ca = mo["cnt_all"].astype(np.int64)
        native = co > 0
        if not np.array_equal(ca, co + cc):
            raise RuntimeError("cnt_all != cnt_obj+cnt_cam")
        inter = int((fg & native).sum())
        union = int((fg | native).sum())
        rec = {
            "gt_fg": int(fg.sum()), "native_obj": int(native.sum()),
            "inter": inter, "union": union,
            "iou": float(inter / max(union, 1)),
            "gt_only": int((fg & ~native).sum()),
            "native_only": int((~fg & native).sum()),
            "mixed_pixels": int(mo["mixed_pixels"]),
            "gt_fg_with_zero_obj": int((fg & (co == 0)).sum()),
            "gt_fg_majority_obj": int((fg & (2 * co > ca)).sum()),
            "counts_minmax": [int(ca.min()), int(ca.max())],
            "counts_sum": int(ca.sum()),
            "counts_ne_spp": int((ca != args.spp).sum()),
        }
        out["frames"][frame] = rec
        for k in ("gt_fg", "native_obj", "inter", "union", "gt_only",
                  "native_only"):
            tot[k] += rec[k]
        tot["mixed"] += rec["mixed_pixels"]
        tot["native_cam"] += int((cc > 0).sum())
        print(f"[maskcheck] {frame} iou={rec['iou']:.5f} gt_only={rec['gt_only']} "
              f"native_only={rec['native_only']}", flush=True)
        del raw, mo
    # response seeds identical pixel/group selection
    zmeta = json.load(open(OUT + "/blocks512.json", encoding="utf-8"))
    out["response_seed_pixels"] = {}
    same = True
    layer_zero = {str(k): {"pixels": 0, "zero_rows": 0} for k in range(4)}
    for frame in TRAIN:
        paths = [os.path.join(OUT, "blocks", f"{frame}_{s}.npz") for s in (2001, 3001)]
        if not all(os.path.exists(p) for p in paths):
            same = False
            continue
        z1 = np.load(paths[0]); z2 = np.load(paths[1])
        ok = (np.array_equal(z1["pix"], z2["pix"]) and
              np.array_equal(z1["group"], z2["group"]) and
              np.array_equal(z1["gt"], z2["gt"]))
        same = same and bool(ok)
        if "dark_selected" not in out["response_seed_pixels"]:
            out["response_seed_pixels"]["dark_selected"] = {"gt_Y_lt_0p1": 0,
                                                            "gt_zero_rgb": 0,
                                                            "selected_rows": 0}
        gsel = z1["gt"]
        ly = gsel @ np.array([0.2126, 0.7152, 0.0722])
        ds = out["response_seed_pixels"]["dark_selected"]
        ds["gt_Y_lt_0p1"] += int((ly < 0.1).sum())
        ds["gt_zero_rgb"] += int((gsel == 0).any(1).sum())
        ds["selected_rows"] += int(len(gsel))
        z1.close(); z2.close()
    for frame, fr in zmeta["frames"].items():
        for seed, sr in fr["seeds"].items():
            for gl, lr in (sr.get("layer_zero_response") or {}).items():
                layer_zero[str(gl)]["pixels"] += int(lr["n_pixels"])
                layer_zero[str(gl)]["zero_rows"] += int(lr["zero_response_pixels"])
    out["response_seed_pixels"]["all_pix_group_gt_equal"] = bool(same)
    out["response_seed_pixels"]["layer_zero_response_totals_over_64_blocks"] = layer_zero
    out["totals"] = tot
    out["iou_pooled"] = float(tot["inter"] / max(tot["union"], 1))
    expect_sum = int(args.spp) * 512 * 512
    sums = [fr["counts_sum"] for fr in out["frames"].values()]
    out["counts_sum_expected"] = expect_sum
    out["counts_sum_range"] = [int(min(sums)), int(max(sums))]
    out["checks"] = {
        "all_counts_positive": all(fr["counts_minmax"][0] > 0 for fr in out["frames"].values()),
        "all_counts_total_within_1pct": bool(all(0.99 * expect_sum <= x <= 1.01 * expect_sum
                                                 for x in sums)),
        "native_and_gt_overlap_nonzero": bool(tot["inter"] > 0),
        "response_seed_pixels_equal": bool(same),
        "all_frames_present": bool(set(out["frames"]) == set(TRAIN)),
    }
    out["all_ok"] = bool(all(out["checks"].values()))
    out["elapsed_s"] = time.time() - t0
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("[maskcheck] DONE", out["checks"], "iou", out["iou_pooled"], args.out, flush=True)


if __name__ == "__main__":
    main()
