"""Q1 initial near-shell gain scan at the §2.88 sampling budget (effective 8 spp).

Reuses the fixed step-1999 object and initial near shell, renders five train
and twenty held-out frames at spp=8, seed 0.  Uses the exact dataloader GT and
mask.  Reports the scalar mean-RGB gain from §2.88, pooled RGB LS, the official
sRGB PSNR-selected gain, and evaluates all gains on train/test.
"""
import json
import os
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/sdf-nerfacto/v1/config.yml"
CKPTS = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/sdf-nerfacto/v1/nerfstudio_models"
SHELL = r"D:/projPaperNew/results/teapot_env_gs_near4k.pt"
OUT = r"D:/projPaperNew/results/teapot_q1_gain_sweep"
SPP, SEED = 8, 0
GRID = np.round(np.arange(0.10, 3.001, 0.01), 4)


def main():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils.mi_util import render_aggregate
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    os.makedirs(OUT, exist_ok=True)

    cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
    cfg.vis = "none"
    cfg.load_dir = Path(CKPTS); cfg.load_step = 1999
    cfg.pipeline.env_map_path = None; cfg.pipeline.gs_env_checkpoint = None
    cfg.pipeline.datamanager.dataparser.load_mask = True
    cfg.pipeline.model.eval_use_mask = True
    _, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
    scene, dm = pipeline.sdf_scene, pipeline.datamanager
    env = scene.environment(); env.set_guiding_weight(mi.Float(1.0))
    ck = torch.load(SHELL, map_location="cpu", weights_only=False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gs = GaussianEnv(*(ck[k].double().to(dev) for k in
                       ("centers", "scales", "quats", "opacities", "sh")))
    index = AngularIndex(gs, (0., 0., 0.), float(ck["meta"]["radius"]), .6, support="sigma3")
    k = min(index.k_bin, max(64, index.k_req))
    env.set_gs(gs, QueryConfig(max_depth=2, support="sigma3", chunk_size=8192,
                               fast_topk=True, candidate_k=k),
               float(pipeline.scene_scale), index)
    print(f"initial shell k={k}; spp={SPP}; seed={SEED}")

    train, test = [], []
    for split, cams, indices in (
        ("train", dm.mi_train_dataset.cameras, range(5)),
        ("test", dm.eval_dataset.cameras, range(20)),
    ):
        loader = dm.cached_train if split == "train" else None
        eval_batches = {}
        if split == "test":
            for _, b in dm.fixed_indices_eval_dataloader:
                eval_batches[int(b["image_idx"])] = b
        for pos in indices:
            if split == "train":
                batch = loader[pos]
                cam_idx = int(batch["image_idx"])
            else:
                batch = eval_batches[pos]
                cam_idx = int(batch["image_idx"])
            sensor = pipeline.get_mi_sensor(cams, cam_idx)
            pred = np.asarray(render_aggregate(scene, sensor=sensor, spp=SPP,
                                               spp_per_batch=SPP, seed=SEED))[..., :3].astype(np.float32)
            item = {"pred": pred,
                    "gt": batch["image"].detach().cpu().numpy().astype(np.float32),
                    "mask": batch["mask"][..., 0].detach().cpu().numpy() > .5,
                    "image_idx": cam_idx}
            (train if split == "train" else test).append(item)
            np.save(os.path.join(OUT, f"spp8_{split}{pos:02d}_pred.npy"), pred)
            print(f"{split} {pos:02d} image_idx={cam_idx} captured", flush=True)

    # §2.88 definition: pool the per-pixel mean RGB over the five train views
    n_gray = d_gray = n_rgb = d_rgb = 0.0
    for x in train:
        m=x["mask"]; p=x["pred"][m].astype(np.float64); g=x["gt"][m].astype(np.float64)
        py,gy=p.mean(1),g.mean(1)
        n_gray += float((py*gy).sum()); d_gray += float((py*py).sum())
        n_rgb += float((p*g).sum()); d_rgb += float((p*p).sum())
    g_q288=n_gray/max(d_gray,1e-12); g_rgb=n_rgb/max(d_rgb,1e-12)

    def metric(x,g):
        from nerfstudio.utils.colormaps import linear_to_srgb_torch
        p=torch.as_tensor(x["pred"]*np.float32(g),dtype=torch.float32,device=pipeline.device)
        gt=torch.as_tensor(x["gt"],dtype=torch.float32,device=pipeline.device)
        m=torch.as_tensor(x["mask"],dtype=torch.bool,device=pipeline.device)
        pp=linear_to_srgb_torch(p).clamp(0,1); gg=linear_to_srgb_torch(gt).clamp(0,1)
        e=((pp-gg)[m]**2).mean()
        return float((10*torch.log10(1/e)).item())
    def mean(data,g): return float(np.mean([metric(x,g) for x in data]))

    curve={split:[mean(data,float(g)) for g in GRID]
           for split,data in (("train",train),("test",test))}
    it=int(np.argmax(curve["train"])); ie=int(np.argmax(curve["test"]))
    g_train=float(GRID[it]); g_test=float(GRID[ie])
    gains=sorted(set((.2518,g_q288,g_rgb,1.,g_train,g_test)))
    per={}
    for split,data in (("train",train),("test",test)):
        per[split]=[{"position":i,"image_idx":x["image_idx"],
                     **{f"g={g:.6f}":metric(x,g) for g in gains}}
                    for i,x in enumerate(data)]
    rep={"spp":SPP,"seed":SEED,"g_q288_mean_rgb":g_q288,"g_pooled_rgb":g_rgb,
         "g_train_srgb":g_train,"train_psnr":curve["train"][it],
         "g_test_oracle":g_test,"test_psnr_oracle":curve["test"][ie],
         "at":{f"g={g:.6f}":{"train":mean(train,g),"test":mean(test,g)} for g in gains},
         "per_frame":per,
         "curve":{"gain":GRID.tolist(),"train_psnr":curve["train"],"test_psnr":curve["test"]}}
    print("g_q288 %.6f; pooled RGB LS %.6f; train sRGB g*=%.3f PSNR %.4f; test oracle g=%.3f PSNR %.4f"%
          (g_q288,g_rgb,g_train,curve['train'][it],g_test,curve['test'][ie]))
    print("at gains",json.dumps(rep["at"],sort_keys=True))
    json.dump(rep,open(os.path.join(OUT,"q1_gain_spp8_official.json"),"w"),indent=2)
    print("wrote",os.path.join(OUT,"q1_gain_spp8_official.json"))


if __name__=="__main__": main()
