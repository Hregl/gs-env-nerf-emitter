"""§5.12 negative rejection tests for diagnostic route/transport guards.

Cases: misaligned/shuffled active index, lost rows, wrong host/camera binding,
stale J direction key, overlapping route mask (CT and UC), wrong pre-light T
reference; plus a clean control render.  Each case runs in a fresh process.
"""
import argparse, json, os, subprocess, sys, time
import numpy as np

ROOT = r"D:/projPaperNew"
for _p in (ROOT + "/experiments", ROOT + "/Head_5_9/Head_5_9",
           ROOT + "/Head_5_10", ROOT + "/Head_5_11",
           ROOT + "/Head_5_12", ROOT + "/tools"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
JKEY = "6b498afb5eaae0c8411f0a3b12bc5bad2449e9863ea86480a16dc44b82bc7887"
CASES = {
    "none": {"tag": "CT", "reject": None, "expect": None},
    "misaligned_shuffled_idx": {"tag": "CT", "reject": "shuffled_idx",
                                "expect": "desync"},
    "lost_rows": {"tag": "CT", "reject": "lost_rows", "expect": "lost row"},
    "wrong_host_camera": {"tag": "CT", "reject": "wrong_camera",
                          "expect": "host/camera binding"},
    "stale_J_key": {"tag": "CT", "reject": None, "expect": "direction key mismatch",
                    "expected_dir_key": "0" * 64},
    "overlap_mask_CT": {"tag": "CT", "reject": "overlap_mask",
                        "expect": "selection mismatch"},
    "overlap_mask_UC": {"tag": "UC", "reject": "overlap_mask",
                        "expect": "overlapping route mask"},
    "wrong_T_reference": {"tag": "CT", "reject": "wrong_T",
                          "expect": "pre-light T reference mismatch"},
}


def run_case(name):
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import torch
    import head_light59 as HL
    import head_dir59 as D59
    import head_mix512 as M
    from nerfstudio.utils.mi_util import render_aggregate
    from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator
    spec = CASES[name]
    lock = json.load(open(ROOT + "/results/head_shared_512/lights512.lock.json", encoding="utf-8"))
    e_su = np.load(lock["lights"]["SU"]["e_path"], allow_pickle=False)
    e_j = np.load(lock["lights"]["J"]["e_path"], allow_pickle=False)
    delta = np.zeros((len(e_j) + 13, 3), np.float64)
    delta[:len(e_su)] = e_su - e_j
    d = HL.setup_host("gs", HL.LIGHT, attach_nerf=True)
    pipeline, scene, dm, rot, env = (d["pipeline"], d["scene"], d["dm"],
                                     d["rot"], d["env"])
    M.install(env, HL.TABLE)
    M.set_su_delta(delta)
    Jpath = ROOT + "/results/head_direction_59/lights/J.npz"
    info = D59.install_dir(env, Jpath)
    if info["key"] != JKEY:
        raise SystemExit("direction binding failed")
    stem2j, files = HL.frame_index_map(dm)
    box_gen = MitsubaSensorGenerator(
        dm.mi_train_dataset.cameras.to(pipeline.device),
        dm.train_dataparser_outputs.dataparser_scale,
        dm.train_camera_optimizer, filter_type="box")
    stem = "0004"; seed = 1
    j = stem2j[stem]
    idx_img = int(dm.cached_train[j].get("image_idx", j))
    sensor = box_gen(j)
    rot.apply_sdf_scene(scene, idx_img)
    rot.apply_mi_sensor(sensor, idx_img)
    cache = {"entries": {}} if spec["reject"] not in ("wrong_T",) else None
    M.begin_unit("gs", stem, seed, cache=cache)
    sink = []
    key = spec.get("expected_dir_key", JKEY)
    M.set_tag(spec["tag"], expected_dir_key=key, dir_kind="J",
              capture_fp=False, capture_film=False, ledger=True,
              nocache=True, ledger_sink=sink.append, reject=spec["reject"])
    raw = render_aggregate(scene, sensor=sensor, spp=64,
                           spp_per_batch=64, power_of_two=False,
                           seed=seed, denoise_no_gbuffer=False,
                           params=pipeline.params)
    torch.cuda.synchronize()
    print("[reject512 child] completed cleanly",
          name, float(np.asarray(raw, np.float32)[..., :3].mean()), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="")
    ap.add_argument("--out", default=ROOT + "/results/head_shared_512/reject512.json")
    args = ap.parse_args()
    if args.case:
        run_case(args.case)
        return
    res = {}
    for name, spec in CASES.items():
        cmd = [sys.executable, os.path.abspath(__file__), "--case", name]
        t0 = time.time()
        p = subprocess.run(cmd, cwd=ROOT + "/third_party/nerf-emitter-main",
                           env=os.environ.copy(), capture_output=True, text=True)
        tail = (p.stderr or "")[-2000:]
        errline = [x for x in tail.splitlines() if x.strip()][-1] if tail.strip() else ""
        raised = p.returncode != 0
        if spec["expect"] is None:
            ok = not raised
        else:
            ok = bool(raised and spec["expect"].lower() in tail.lower())
        res[name] = {"raised": bool(raised), "returncode": int(p.returncode),
                     "expect": spec["expect"], "matched": bool(ok),
                     "error_tail": errline[-400:], "wall_s": time.time() - t0}
        print(f"[reject512] {name} raised={raised} ok={ok} err={errline[:120]}",
              flush=True)
    res["all_ok"] = bool(all(v["matched"] for k, v in res.items()
                             if isinstance(v, dict)))
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print("[reject512] all_ok", res["all_ok"], args.out, flush=True)


if __name__ == "__main__":
    main()
