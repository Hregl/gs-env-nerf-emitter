"""§5.12 checkpoint export, fresh-process binding verification and light lock.

Creates four A-copy checkpoints (SL/SB/SF/SU) changing only shell DC via
response512.encode_sh, verifies fixed tensors bitwise, then verifies each
checkpoint in a fresh process with setup_host(host, lightpath=copy,
attach_nerf=False) + head_dir59.install_dir(J) on both hosts.  Checks actual
kernel e_s, bf.e, direction key, shell/near indices, fallback composition and
checkpoint readback.  Also runs A/J/SU/J round-trip and negative rejections
(shell omitted, near tampered, wrong direction key).
"""
import argparse, hashlib, json, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
import torch

ROOT = r"D:/projPaperNew"
for _p in (ROOT, ROOT + "/Head_5_12", ROOT + "/experiments",
           ROOT + "/Head_5_9/Head_5_9", ROOT + "/tools"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUTF8", "1")
from audit512 import TRAIN, need, dump  # noqa: E402
import response512 as R512  # noqa: E402

NS, N = R512.NS, R512.N
OUT = ROOT + "/results/head_shared_512"
BLOCKS = OUT + "/blocks"
FIT = OUT + "/fit"
LIGHTDIR = OUT + "/lights"
LIGHT = ROOT + "/results/head_capacity_55/lights/A.pt"
A_SHA = "83de9c91d70ed1a4590ae1653ea216425f1b790ce7e10b8c7c7cc1b42d2c9163"
J_PATH = ROOT + "/results/head_direction_59/lights/J.npz"
JKEY = "6b498afb5eaae0c8411f0a3b12bc5bad2449e9863ea86480a16dc44b82bc7887"
ARMS = ["SL", "SB", "SF", "SU"]
HOSTS = ["gs", "nerf"]
REPO = ROOT + "/third_party/nerf-emitter-main"


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_arr(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def load_ck(p):
    return torch.load(p, map_location="cpu", weights_only=False)


def create_one(arm, e):
    Path(LIGHTDIR).mkdir(parents=True, exist_ok=True)
    ck = load_ck(LIGHT)
    need(sha_file(LIGHT) == A_SHA, "A SHA mismatch")
    sh = ck["sh"].cpu().numpy()
    need(sh.shape == (N, 1, 3), ("sh shape", sh.shape))
    new_sh = R512.encode_sh(sh, e)
    ck2 = dict(ck)
    ck2["sh"] = torch.from_numpy(np.ascontiguousarray(new_sh.astype(sh.dtype, copy=False)))
    pt = Path(LIGHTDIR) / f"{arm}.pt"
    torch.save(ck2, pt)
    np.save(Path(LIGHTDIR) / f"{arm}_e.npy", np.asarray(e, np.float64))
    # immediate reload checks
    back = load_ck(pt)
    fixed_ok = {}
    for k in ck.keys():
        if k == "sh":
            continue
        a, b = ck[k], back[k]
        if torch.is_tensor(a):
            fixed_ok[k] = bool(torch.equal(a.cpu(), b.cpu()))
        else:
            fixed_ok[k] = bool(a == b)
    need(all(fixed_ok.values()), ("fixed tensor mismatch", arm, fixed_ok))
    sh2 = back["sh"].cpu().numpy()
    need(sh2.dtype == sh.dtype and sh2.shape == sh.shape, "sh dtype/shape")
    need(np.array_equal(sh2[NS:], sh[NS:]), "near/higher sh changed")
    if sh.shape[1] > 1:
        need(np.array_equal(sh2[:NS, 1:], sh[:NS, 1:]), "higher SH changed")
    e_back = np.maximum(0.5 + R512.C0 * sh2[:NS, 0, :].astype(np.float64), 0.0)
    max_diff = float(np.abs(e_back - e).max())
    need(max_diff <= 2e-7 * max(1.0, float(np.abs(e).max())), ("encoded e mismatch", arm, max_diff))
    # roundtrip: encode_sh(sh2, e) == sh2 exactly?
    rt_sh = R512.encode_sh(sh2, e)
    rt_diff = int(np.count_nonzero(rt_sh != sh2))
    return {"path": str(pt), "sha256": sha_file(pt), "e_path": str(Path(LIGHTDIR) / f"{arm}_e.npy"),
            "e_sha256": sha_arr(e), "fixed_identical": fixed_ok,
            "sh_near_higher_identical": True, "e_reload_maxabs": max_diff,
            "encode_decode_roundtrip_diff_count": rt_diff,
            "sh_dtype": str(sh2.dtype), "sh_shape": list(sh2.shape),
            "e_min": float(e.min()), "e_max": float(e.max()),
            "e_mean": e.mean(0).tolist(), "e_zero_rows": int((e == 0).all(1).sum())}


def verify_direct(lightpath, expected_e):
    """Offline checkpoint integrity (no host)."""
    ck = load_ck(lightpath)
    ckA = load_ck(LIGHT)
    sh = ck["sh"].cpu().numpy()
    shA = ckA["sh"].cpu().numpy()
    fixed = {}
    for k in ckA.keys():
        if k == "sh":
            continue
        a, b = ckA[k], ck[k]
        fixed[k] = bool(torch.equal(a.cpu(), b.cpu())) if torch.is_tensor(a) else bool(a == b)
    near_ok = bool(np.array_equal(sh[NS:], shA[NS:]))
    e_back = np.maximum(0.5 + R512.C0 * sh[:NS, 0, :].astype(np.float64), 0.0)
    e_diff = float(np.abs(e_back - expected_e).max())
    return {"fixed_identical": fixed, "near_identical": near_ok,
            "e_maxabs_vs_expected": e_diff,
            "ok": bool(all(fixed.values()) and near_ok and e_diff <= 2e-6 * max(1.0, float(np.abs(expected_e).max())))}


def verify_child(host, arm, lightpath, expected_e_path, out_path, jpath=J_PATH):
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import torch as T
    import head_light59 as HL
    import head_dir59 as D59
    from gs_env.shell_cuda import get_shell
    from gs_env import fast_query as fq
    direct = verify_direct(lightpath, np.load(expected_e_path, allow_pickle=False))
    if not direct["ok"]:
        raise RuntimeError(("checkpoint integrity", direct))
    d = HL.setup_host(host, lightpath, attach_nerf=False)
    env = d["env"]
    qc = get_shell(env.gs_env, fq.BOUNDARY)
    info = D59.install_dir(env, jpath)
    if info["key"] != JKEY or info["kind"] != "J":
        raise RuntimeError(("direction key", info))
    expected_all, _ = HL.light_e0(lightpath)
    e_all = np.asarray(expected_all, np.float64)
    exp = np.asarray(np.load(expected_e_path, allow_pickle=False), np.float64)
    eA = np.asarray(HL.light_e0(LIGHT)[0], np.float64)
    need(e_all.shape == (N, 3) and exp.shape == (NS, 3), ("e_all", e_all.shape))
    shell_g = qc.shell_global.detach().cpu().numpy().astype(np.int64)
    near_g = qc.near_global.detach().cpu().numpy().astype(np.int64)
    require = np.array_equal(shell_g, np.arange(NS)) and np.array_equal(near_g, np.arange(NS, N))
    e_s = qc.e_s.detach().cpu().numpy().astype(np.float64)
    bfe = qc.bf.e.detach().cpu().numpy().astype(np.float64)
    # kernel tensors must equal the reload-decoded checkpoint (same sh values)
    e_s_max = float(np.abs(e_s - e_all[shell_g]).max())
    bfe_max = float(np.abs(bfe[:NS] - e_all[:NS]).max())
    near_ck_vs_A = float(np.abs(e_all[NS:] - eA[NS:]).max())
    near_exp_max = float(np.abs(e_all[:NS] - exp).max())
    e_tol = 2e-6 * max(1.0, float(np.abs(exp).max()))
    if not (require and e_s_max <= 1e-12 and bfe_max <= 1e-12
            and near_ck_vs_A <= 1e-12 and near_exp_max <= e_tol):
        raise RuntimeError(("tensor mismatch", require, e_s_max, bfe_max,
                            near_ck_vs_A, near_exp_max))
    dirinfo = qc._dir
    jc = np.load(jpath, allow_pickle=False)
    coef_ok = bool(dirinfo is not None and np.array_equal(
        dirinfo["coef"].detach().cpu().numpy().astype(np.float64), jc["C"].astype(np.float64)))
    axes_ok = bool(dirinfo is not None and np.array_equal(
        dirinfo["axes"].detach().cpu().numpy().astype(np.float64),
        np.concatenate([jc["f1"].astype(np.float64), jc["f2"].astype(np.float64)])))
    width_ok = bool(dirinfo is not None and float(dirinfo["width"]) == float(jc["width"]))
    if not (coef_ok and axes_ok and width_ok and qc.dir_key == JKEY):
        raise RuntimeError(("direction binding", coef_ok, axes_ok, width_ok, qc.dir_key))
    # fallback and non-fallback composition check on synthetic rays
    # ray 0 far origin -> fallback; rays 1..5 origin inside -> kernel.
    rng = np.random.default_rng(512)
    o = np.zeros((8, 3), np.float64)
    o[0] = [3.0, 0.0, 0.0]
    dvec = rng.normal(size=(8, 3))
    dvec /= np.linalg.norm(dvec, axis=1, keepdims=True)
    ot = T.tensor(o, dtype=T.float64, device="cuda")
    dt = T.tensor(dvec, dtype=T.float64, device="cuda")
    out, aux = qc.forward(ot, dt, env.gs_cfg)
    fb = aux["fb"].bool()
    ids = aux["ids"].long()
    valid = aux["valid"].bool()
    keep = aux["keep"].bool()
    is_local = aux["local"].bool()
    ref = qc._compose_dir(ot, dt, ids, valid, keep, is_local, env.gs_cfg)
    comp_max = float((out.double() - ref.double()).abs().max().item())
    # verify shell part uses bf.e, near uses direction coefs: compare with bf._compose
    # on a row with only shell hits if present; just record composition residual.
    res = {"host": host, "arm": arm, "step": int(d["step"]),
           "direct": direct, "direction_key": qc.dir_key,
           "direction_coef_ok": coef_ok, "axes_ok": axes_ok, "width_ok": width_ok,
           "layout_shell_identity": bool(np.array_equal(shell_g, np.arange(NS))),
           "layout_near_identity": bool(np.array_equal(near_g, np.arange(NS, N))),
           "e_s_maxabs_vs_reload": e_s_max, "bfe_shell_maxabs_vs_reload": bfe_max,
           "near_reload_vs_A_maxabs": near_ck_vs_A,
           "shell_reload_vs_fit_e_maxabs": near_exp_max,
           "e_s_sha256": sha_arr(e_s), "bf_e_sha256": sha_arr(bfe),
           "fallback_rays_synthetic": int(fb.sum().item()),
           "fallback_present_bf": bool(qc.bf is not None),
           "compose_dir_maxabs": comp_max,
           "ok": bool(comp_max <= 1e-12)}
    Path(out_path).write_text(json.dumps(res, indent=1), encoding="utf-8")


def run_child(host, arm, lightpath, expected_e_path, out_path, expect_fail=False, jpath=J_PATH):
    env = os.environ.copy()
    cmd = [sys.executable, str(Path(__file__).resolve()), "--verify-child",
           "--host", host, "--arm", arm, "--lightpath", str(lightpath),
           "--expected-e", str(expected_e_path), "--child-out", str(out_path),
           "--jpath", str(jpath)]
    p = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True)
    if expect_fail:
        return {"raised": p.returncode != 0, "returncode": p.returncode,
                "stderr_tail": (p.stderr or "")[-500:]}
    if p.returncode != 0:
        raise RuntimeError(f"verify child failed {host} {arm}: {p.stderr[-1500:]}")
    return json.load(open(out_path, encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", default=FIT)
    ap.add_argument("--out", default=OUT + "/lights512.lock.json")
    ap.add_argument("--skip-children", action="store_true")
    ap.add_argument("--verify-child", action="store_true")
    ap.add_argument("--host", default="gs")
    ap.add_argument("--arm", default="SU")
    ap.add_argument("--lightpath", default="")
    ap.add_argument("--expected-e", default="")
    ap.add_argument("--child-out", default="")
    ap.add_argument("--jpath", default=J_PATH)
    args = ap.parse_args()
    if args.verify_child:
        verify_child(args.host, args.arm, args.lightpath, args.expected_e,
                     args.child_out, jpath=args.jpath)
        return
    fitdir = Path(args.fit)
    need(fitdir.exists(), "fit directory missing")
    e0 = np.load(Path(BLOCKS) / "e0.npy", allow_pickle=False)
    need(e0.shape == (NS, 3) and e0.dtype == np.float64, "e0")
    fitmeta = json.load(open(fitdir / "fit512.json", encoding="utf-8"))
    lights = {"J": {"path": LIGHT, "sha256": sha_file(LIGHT), "e_path": str(Path(BLOCKS) / "e0.npy"),
                    "e_sha256": sha_arr(e0), "direction": J_PATH,
                    "direction_sha256": sha_file(J_PATH), "direction_key": JKEY}}
    for arm in ARMS:
        e = np.load(fitdir / f"{arm}.npy", allow_pickle=False)
        need(e.shape == (NS, 3) and e.dtype == np.float64 and np.isfinite(e).all() and (e >= 0).all(),
             ("fit e", arm))
        lights[arm] = create_one(arm, e)
        lights[arm]["fit_npy_sha256"] = sha_file(fitdir / f"{arm}.npy")
    # A/J/SU/J roundtrips
    ckA = load_ck(LIGHT)
    shA = ckA["sh"].cpu().numpy()
    rt0 = R512.encode_sh(shA, e0)
    rt0_diff = int(np.count_nonzero(rt0 != shA))
    ckSU = load_ck(lights["SU"]["path"])
    shSU = ckSU["sh"].cpu().numpy()
    eSU = np.load(Path(lights["SU"]["e_path"]), allow_pickle=False)
    # encode(shA,eSU) equals saved SU sh; decode SU -> encode back equals saved SU sh
    enc_from_A = R512.encode_sh(shA, eSU)
    eq_from_A = bool(np.array_equal(enc_from_A, shSU))
    rt_SU = R512.encode_sh(shSU, np.maximum(0.5 + R512.C0 * shSU[:NS, 0, :].astype(np.float64), 0.0))
    rt_SU_diff = int(np.count_nonzero(rt_SU != shSU))
    # J shell = A shell (direction table only adds near model)
    j_shell_diff = int(np.count_nonzero(e0 != np.maximum(0.5 + R512.C0 * shA[:NS, 0, :].astype(np.float64), 0.0)))
    roundtrip = {"A_e0_encode_diff_count": rt0_diff,
                 "A_to_SU_sh_equal": eq_from_A,
                 "SU_decode_encode_diff_count": rt_SU_diff,
                 "J_shell_equals_A_shell_diff_count": j_shell_diff,
                 "ok": bool(eq_from_A and rt_SU_diff == 0 and j_shell_diff == 0)}
    # verify each arm on both hosts in fresh process
    checks = {}
    if not args.skip_children:
        for h in HOSTS:
            for arm in ARMS:
                outp = str(Path(OUT) / "logs" / f"verify512_{h}_{arm}.json")
                res = run_child(h, arm, lights[arm]["path"], lights[arm]["e_path"], outp)
                checks[f"{h}_{arm}"] = res
                print(f"[lock512] verify {h} {arm} ok={res['ok']} fb={res['fallback_rays_synthetic']} "
                      f"comp={res['compose_dir_maxabs']:.2e}", flush=True)
    # J base on both hosts (A checkpoint + J direction)
    for h in HOSTS:
        outp = str(Path(OUT) / "logs" / f"verify512_{h}_J.json")
        res = run_child(h, "J", LIGHT, str(Path(BLOCKS) / "e0.npy"), outp)
        checks[f"{h}_J"] = res
        print(f"[lock512] verify {h} J ok={res['ok']}", flush=True)
    # negative rejections: shell omitted (A for SU expected), near tampered, wrong direction key
    neg = {}
    tmpdir = Path(OUT) / "lights" / "negatives"
    tmpdir.mkdir(parents=True, exist_ok=True)
    # shell omitted: expected SU e compared against A checkpoint
    neg["shell_omitted"] = run_child("gs", "SU_bad_shell", LIGHT,
                                     lights["SU"]["e_path"], str(tmpdir / "x.json"),
                                     expect_fail=True)
    # near tampered checkpoint
    ck = load_ck(LIGHT)
    bad = dict(ck)
    shb = ck["sh"].clone()
    shb[NS:, 0, 0] = shb[NS:, 0, 0] + 10.0
    bad["sh"] = shb
    badp = tmpdir / "tampered_near.pt"
    torch.save(bad, badp)
    neg["near_tampered"] = run_child("gs", "near_tampered", str(badp),
                                     str(Path(BLOCKS) / "e0.npy"), str(tmpdir / "x2.json"),
                                     expect_fail=True)
    # wrong direction key (D.npz kind D, not J)
    dp = ROOT + "/results/head_direction_59/lights/D.npz"
    neg["wrong_direction_key"] = run_child("gs", "wrong_dir", LIGHT,
                                           str(Path(BLOCKS) / "e0.npy"),
                                           str(tmpdir / "x3.json"), expect_fail=True,
                                           jpath=dp)
    neg["all_rejected"] = bool(all(neg[k].get("raised") for k in
                                   ("shell_omitted", "near_tampered", "wrong_direction_key")))
    # active columns union from training blocks (for touch-column diagnostics)
    active = {}
    for c in range(3):
        m = np.zeros(NS, bool)
        for f in TRAIN:
            for s in (2001, 3001):
                with np.load(Path(BLOCKS) / f"{f}_{s}.npz", allow_pickle=False) as z:
                    idx = z[f"indices{c}"].astype(np.int64)
                    m[idx] = True
        active[str(c)] = m
    act_any = active["0"] | active["1"] | active["2"]
    act_np = np.stack([active["0"], active["1"], active["2"]], 0)
    np.save(Path(BLOCKS) / "active_cols.npy", act_np)
    active_rec = {"per_channel_nonzero": [int(active[str(c)].sum()) for c in range(3)],
                  "any_nonzero": int(act_any.sum()), "never_touched": int((~act_any).sum()),
                  "never_touched_ids": np.flatnonzero(~act_any).tolist(),
                  "sha256": sha_arr(act_np)}
    lock = {
        "round": 5.12, "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_light": {"path": LIGHT, "sha256": sha_file(LIGHT)},
        "direction_table": {"path": J_PATH, "sha256": sha_file(J_PATH), "key": JKEY,
                            "near_global": [NS, N - 1], "shell_global": [0, NS - 1]},
        "hosts": HOSTS, "step": 2319, "train_frames": TRAIN,
        "response_seeds": [2001, 3001], "cols": NS,
        "fit512_json_sha256": sha_file(fitdir / "fit512.json"),
        "blocks_meta_sha256": sha_file(OUT + "/blocks512.json") if os.path.exists(OUT + "/blocks512.json") else None,
        "blocks_files": {f"{f}_{s}": sha_file(Path(BLOCKS) / f"{f}_{s}.npz")
                         for f in TRAIN for s in (2001, 3001)},
        "active_columns": active_rec,
        "lights": lights, "roundtrip": roundtrip, "host_verification": checks,
        "negative": neg,
        "all_host_checks_ok": bool(all(v.get("ok") for v in checks.values())
                                   if checks else False),
        "all_ok": bool(roundtrip["ok"] and neg["all_rejected"] and
                       (not checks or all(v.get("ok") for v in checks.values()))),
    }
    dump(args.out, lock)
    print("[lock512] all_ok", lock["all_ok"], "roundtrip", roundtrip["ok"],
          "neg", neg["all_rejected"], "hosts", lock["all_host_checks_ok"], args.out, flush=True)


if __name__ == "__main__":
    main()
