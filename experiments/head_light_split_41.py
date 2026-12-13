"""§4.41: split the Head rule-built light into near-lamp and shell emission.

Same frozen Head object and 16 training frames as §4.40.  Three renders with
the same sampling: full light, near-only (shell emission zeroed) and
shell-only (near emission zeroed).  Geometry, opacity, ordering and
transmittance are unchanged; only the decoded emission of the rows is zeroed.
Linear closure full = near + shell is verified, then the class means are
reported (foreground, background lamp core, outer ring, ordinary background).
"""
import json, os
import cv2, numpy as np, torch, yaml
from pathlib import Path
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/head_in_staircase_v2_rotated"
CFG = REPO + "/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml"
LIGHT = r"D:/projPaperNew/results/head_rule_light_40/head_rule_light.pt"
OUT = r"D:/projPaperNew/results/head_light_split_41"
FRAMES = [0, 10, 18, 27, 36, 44, 55, 64, 73, 82, 90, 99, 108, 117, 135, 152]
SPP = 64
C0 = 0.28209479177387814


def main():
    os.makedirs(OUT, exist_ok=True)
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"; cfg.load_dir = Path(os.path.dirname(CFG)) / "nerfstudio_models"
    cfg.pipeline.datamanager.dataparser.load_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene = pipeline.sdf_scene; env = scene.environment(); dm = pipeline.datamanager; rot = pipeline.rotater
    s = float(pipeline.scene_scale)
    files = [os.path.basename(str(x)) for x in dm.train_dataset._dataparser_outputs.image_filenames]
    ck = torch.load(LIGHT, map_location="cpu", weights_only=False)
    sh = ck["sh"].double().cuda()
    rad = ck["centers"].double().norm(dim=1).cpu().numpy()
    near = rad < 1.0
    print("near rows", int(near.sum()), "shell rows", int((~near).sum()), flush=True)
    e0 = torch.clamp(0.5 + C0 * sh, min=0.0)
    zero_sh = torch.full_like(sh, -0.5 / C0)
    sh_near = sh.clone(); sh_near[torch.from_numpy(~near).cuda()] = -0.5 / C0
    sh_shell = sh.clone(); sh_shell[torch.from_numpy(near).cuda()] = -0.5 / C0

    def build(shv):
        return GaussianEnv(ck["centers"].double().cuda(), ck["scales"].double().cuda(),
                           ck["quats"].double().cuda(), ck["opacities"].double().cuda(), shv)
    lights = {"full": build(sh), "near": build(sh_near), "shell": build(sh_shell)}
    ix = {k: AngularIndex(g, (0., 0., 0.), 1.5, 0.6, support="sigma3") for k, g in lights.items()}
    qcfg = {k: QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True,
                           candidate_k=min(i.k_bin, max(64, i.k_req))) for k, i in ix.items()}

    def render_set(light_name):
        env.set_gs(lights[light_name], qcfg[light_name], s, ix[light_name])
        rows = []
        for j in FRAMES:
            img = cv2.imread(os.path.join(DATA, "images", files[j]), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float32)
            m = cv2.imread(os.path.join(DATA, "masks", files[j].replace(".exr", ".png")),
                           cv2.IMREAD_UNCHANGED)[:, :, 0] > 128
            sensor = dm.mi_train_sensor_generator(j)
            if rot is not None:
                rot.apply_sdf_scene(scene, j); rot.apply_mi_sensor(sensor, j)
            pred = np.asarray(render_aggregate(scene, sensor=sensor, spp=SPP, spp_per_batch=256, seed=0)[..., :3]).astype(np.float32)
            rows.append((j, pred, img, m))
        return rows

    full = render_set("full"); near = render_set("near"); shell = render_set("shell")
    rep = {"frames": FRAMES, "spp": SPP, "near_rows": int(near_rows := int((rad < 1.0).sum())),
           "shell_rows": int(rad.shape[0] - near_rows), "per_frame": []}
    for (j, pf, img, m), (_, pn, _, _), (_, ps, _, _) in zip(full, near, shell):
        # closure on linear images
        clo = np.abs(pf - (pn + ps))
        y = img.mean(-1)
        core = (~m) & (y > 20.0)
        ring = (cv2.dilate(core.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0) & (~core) & (~m)
        bg = (~m) & (~core) & (~ring)
        cls = {"fg": m, "core": core, "ring": ring, "bg": bg}
        lums = {k: float(img[c].mean()) if c.any() else None for k, c in cls.items()}
        row = {"j": j, "closure_max": float(clo.max()), "closure_mean": float(clo.mean()),
               "obs": lums, "pred": {}}
        for tag, p in (("full", pf), ("near", pn), ("shell", ps)):
            row["pred"][tag] = {k: (float(p[c].mean()) if c.any() else None) for k, c in cls.items()}
        # near contribution on over-predicted foreground pixels
        yf = pf.mean(-1); yo = img.mean(-1)
        over = m & (yf > yo); under = m & (yf <= yo)
        row["near_on_over"] = float(pn.mean(-1)[over].mean()) if over.any() else None
        row["near_on_under"] = float(pn.mean(-1)[under].mean()) if under.any() else None
        row["over_px"] = int(over.sum()); row["under_px"] = int(under.sum())
        row["over_excess"] = float((yf - yo)[over].mean()) if over.any() else None
        rep["per_frame"].append(row)
    def mean_cls(tag, k):
        v = [r["pred"][tag][k] for r in rep["per_frame"] if r["pred"][tag][k] is not None]
        return float(np.mean(v)) if v else None
    rep["means"] = {tag: {k: mean_cls(tag, k) for k in ("fg", "core", "ring", "bg")}
                    for tag in ("full", "near", "shell")}
    rep["obs_means"] = {k: float(np.mean([r["obs"][k] for r in rep["per_frame"] if r["obs"][k] is not None]))
                        for k in ("fg", "core", "ring", "bg")}
    rep["closure_max"] = max(r["closure_max"] for r in rep["per_frame"])
    rep["closure_mean"] = float(np.mean([r["closure_mean"] for r in rep["per_frame"]]))
    fg_excess = rep["means"]["full"]["fg"] - rep["obs_means"]["fg"]
    rep["foreground_excess"] = fg_excess
    json.dump(rep, open(os.path.join(OUT, "split_partial.json"), "w"), indent=2)
    rep["shell_vs_obs"] = rep["means"]["shell"]["fg"] - rep["obs_means"]["fg"]
    rep["criterion_shell_over"] = bool(rep["means"]["shell"]["fg"] > rep["obs_means"]["fg"])
    # per-view near contribution vs excess
    rep["view_corr"] = float(np.corrcoef(
        [r["pred"]["near"]["fg"] for r in rep["per_frame"]],
        [r["pred"]["full"]["fg"] - r["obs"]["fg"] for r in rep["per_frame"]])[0, 1])
    json.dump(rep, open(os.path.join(OUT, "split.json"), "w"), indent=2)
    print(json.dumps({k: rep[k] for k in ("means", "obs_means", "closure_max", "closure_mean",
                                          "foreground_excess", "shell_vs_obs", "criterion_shell_over",
                                          "view_corr")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
