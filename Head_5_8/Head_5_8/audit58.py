"""Independent Round 5.7 JSON audit, including error changes on paired frames.
Runs without Mitsuba or archived images. Ratios do not apportion PSNR."""
from pathlib import Path
import argparse
import json
import numpy as np

BASE = "f37a720c691addbfff79b95ad688249f13c32cb2"
FRAMES = "0004 0016 0028 0041 0054 0066 0078 0091 0104 0116 0128 0141 0154 0166 0178 0191".split()
HOSTS = ("gs", "nerf")
TAGS = "A M O W K AA NA AN NN".split()
METRICS = "psnr fg_srgb_psnr fg_srgb_psnr_raw fg_srgb_mae ssim lpips".split()
SEEDS = [1, 1001]
PAIR = [FRAMES.index(f) for f in ("0041","0054")]


def need(condition, where):
    if not condition:
        raise ValueError(str(where))


def read(path):
    def unique(pairs):
        d = dict(pairs)
        need(len(d) == len(pairs), ("duplicate JSON key", path))
        return d
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=unique)


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=1e-10, atol=1e-11, equal_nan=False)


def load_scores(path, host, tag, spp=256):
    j = read(path)
    need([j[k] for k in ("host","light","mode","spp","spp_per_batch","seeds")] ==
         [host,tag,"eval",spp,64,SEEDS], ("protocol",path))
    need(j["seed_sequences"] == {str(s): list(range(s,s+spp//64)) for s in SEEDS}, "seed blocks")
    need(set(j["frames"]) == set(FRAMES), ("frame set",path))
    a = []
    for i,f in enumerate(FRAMES):
        x = j["frames"][f]
        need(x["file"] == f and x["group"] == 90*(i//4), ("group",path,f))
        need(set(x["seeds"]) == set(map(str,SEEDS)), ("seeds",f))
        row = []
        for s in SEEDS:
            e = x["seeds"][str(s)]
            need("error" not in e, ("scorer",path,f,s))
            st = e.get("stats") or {}
            need(not st.get("mismatch") and not st.get("desync"), ("label",path,f,s))
            row.append([e[m] for m in METRICS+["wall_s"]])
        a.append(row)
    a = np.array(a,dtype=np.float64)
    need(np.isfinite(a).all() and (a[:,:,-1]>0).all(),("non-finite or clock",path))
    return a


def variance_rows(z):
    rows = {v["frame"]:v for v in z["frames"]}
    need(set(rows) == set(FRAMES) and len(z["frames"]) == 16, "two-seed keys")
    keys = ["mean_single_seed_mse","cross_residual","variance"]
    a = np.array([[rows[f][k] for k in keys] for f in FRAMES],float)
    need(np.isfinite(a).all() and (a[:,0]>0).all() and (a[:,2]>=0).all(),"linear stats")
    close(a[:,0],a[:,1]+a[:,2])
    close(a.mean(0),[z[k] for k in keys])
    close(a[:,2].sum()/a[:,0].sum(),z["variance_share"])
    return a


def describe(a):
    v = a[:,2]/a[:,0]
    return dict(pooled_V_over_M=a[:,2].sum()/a[:,0].sum(),
                frames_mean_V_over_M=v.mean(),frames_median_V_over_M=np.median(v),
                share_M_0041_0054=a[PAIR,0].sum()/a[:,0].sum(),
                frames_over_10pct=int((v>0.10).sum()))


def paired(a,o):
    r = a-o
    d = r / a[:,0:1]
    close(d[:,0],d[:,1]+d[:,2])
    return dict(frames_lower_V=int((r[:,2]>0).sum()),frames_lower_cross=int((r[:,1]>0).sum()),
                frames_lower_M=int((r[:,0]>0).sum()),mean_normalized_drop_M_C_V=d.mean(0).tolist(),
                sum_frame_drop_M_C_V=r.sum(0).tolist(),
                V_share_of_sum_drop=float(r[:,2].sum()/r[:,0].sum()) if r[:,0].sum()>0 else None,
                per_frame={f:dict(A_V_M=a[i,2]/a[i,0],O_V_M=o[i,2]/o[i,0],
                                   drop_norm_M_C_V=d[i].tolist()) for i,f in enumerate(FRAMES)})


def run(repo):
    root = Path(repo)/"results/head_cross_57"
    ar = read(root/"analysis57.json")
    man = read(root/"manifest57.json")
    b = read(root/"build57.json")
    matching = [k for k,v in man["inputs"].items() if k.startswith("table") and
                v["sha256"].startswith(b["table_sha16"])]
    out = dict(baseline=BASE,frames=FRAMES,records=0,source="eval scores plus archived two_seed summaries. Raw images were not read.",
               layout=dict(build57_matches=matching,table_seed=b["direction_seed"],
                           table_shape=[b["nx"],b["nd"]],same_line=b["same_line"],
                           validation_integral_max={k:read(root/(k+".json"))["table_a_cells"]["integral_rel_max"]
                              for k in ("validate57","validate57_cellsdbg","validate57_esc")}),
               hosts={})
    for h in HOSTS:
        a = {t:load_scores(root/"eval"/(h+"_"+t+".json"),h,t) for t in TAGS}
        out["records"] += sum(np.prod(x.shape[:2]).item() for x in a.values())
        A,M,O,W,K,AA,NA,AN,NN = [a[t][:,:,:len(METRICS)] for t in TAGS]
        x = (NA-AA+NN-AN)/2
        y = (AN-AA+NN-NA)/2
        effects = dict(net=M-A,camera=M-O,object_only=O-A,uncovered=O-W,level=K-A,discard_A=AA-K,
                       position=x,direction=y,interaction=NN-NA-AN+AA,remaining_N=W-NN,
                       NN_minus_A=NN-A,W_minus_A=W-A,position_minus_direction=NA-AN)
        close(M-A,(M-O)+(O-W)+(W-NN)+x+y+(AA-K)+(K-A))
        stats = {}
        for name,q in effects.items():
            ref = ar["scores"]["hosts"][h][name]
            db = q[:,:,0].mean(1)
            close(db,[ref["frame_db"][f] for f in FRAMES])
            close(q.mean((0,1)),[ref["mean"][m] for m in METRICS])
            stats[name] = dict(mean_db=db.mean(),med_db=np.median(db),groups=db.reshape(4,4).mean(1).tolist(),
                               seed_db=q[:,:,0].mean(0).tolist(),wins=int((db>0).sum()),frame_db=db.tolist())
        rows = {t:variance_rows(ar["two_seed"][h][t]) for t in TAGS}
        g = read(root/("calib57_"+h+".json"))["gains"]["gain_"+h+"_K"]
        check = read(root/("calib57_"+h+"_check.json"))
        close(g,check["gains_used"]["K"])
        out["hosts"][h] = dict(scores=stats,linear={k:describe(v) for k,v in rows.items()},
                             A_to_O=paired(rows["A"],rows["O"]),gain_K=g,
                             K_5704_group_max={i:v["K"]["abs_rel_max"] for i,v in check["groups"].items()})
    return out


def compare(x,y):
    if isinstance(x,dict):
        need(x.keys()==y.keys(),"json keys")
        for k,v in x.items():
            compare(v,y[k])
    elif isinstance(x,list):
        need(len(x)==len(y),"json length")
        for p,q in zip(x,y):
            compare(p,q)
    elif isinstance(x,(int,float)):
        close(x,y)
    else:
        need(x==y,(x,y))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--repo",required=True)
    p.add_argument("--out")
    p.add_argument("--check")
    args = p.parse_args()
    rep = run(args.repo)
    if args.check:
        compare(rep,read(args.check))
        print("reference check OK")
    if args.out:
        Path(args.out).write_text(json.dumps(rep,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("records",rep["records"],rep["layout"])
    for host,z in rep["hosts"].items():
        print(host,"O-A official",z["scores"]["object_only"]["mean_db"])
        print("A",z["linear"]["A"])
        print("O",z["linear"]["O"])
        print({k:v for k,v in z["A_to_O"].items() if k!="per_frame"})
