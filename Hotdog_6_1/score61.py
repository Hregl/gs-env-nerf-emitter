"""Read-only replay of the light solves, paired checks and camera statistics."""
import numpy as np
from core61 import (need,hashb,encode,sig,schedule,VAL,FIT,SEEDS,ARMS,AT,STEPS,BOUND,
                    eval_seeds,light_seeds,finite,solve,TOKEN,K,gains)

def valid_job(d,B=None):
    seed,arm,pilot=d["seed"],d["arm"],d["pilot"]
    n=3 if pilot else STEPS
    frames=FIT[:4] if pilot else VAL
    inner=FIT[:2] if pilot else FIT
    at=[1,2] if pilot else list(AT)
    need(seed in SEEDS and arm in ARMS and d["n"]==n,"identity")
    need(d["seq"]==hashb(encode(schedule(seed,n))) and d["sampler"]==TOKEN and d["neural_calls"]==0 and
         d["guard"]["mode"]=="train" and d["guard"]["installed"] and not d["guard"]["blocked"],"guard")
    need(d['pdf']['sample_pdf_rel']<=1e-5 and d['pdf']['min_pdf']>0 and d["vjp"]>=n and
         d["checks"]["compositor"]<1e-8 and d["checks"]["probe_change"]>1e-6,"inactive or stale lamp")
    need(d["trace"]["torch_count"]==[1,1] and d["trace"]["pipeline_loads"]==[1999]
         and d["trace"]["last_field"]==d["trace"]["active_field"]
         and not d["trace"]["denied"] and not d["trace"]["unclassified_loads"],"loading")
    need(len(d["train_view_loss"])==n and finite(d["train_view_loss"]),"loss log")
    need([e["u"] for e in d["events"]]==at,"refresh steps")
    need([v["step"] for v in d["updates"]]==sorted({1,n,*at,*[j+1 for j in at]}),"object steps")
    for k in ("rho","sdf"):
        need(all(np.isfinite(t["values"][k]["gradient"]) for t in d["updates"]),"nonfinite gradient")
        need(any(t["step"]>at[0] and t["values"][k]["gradient"]>0 and
                 (t["values"][k]["update"] or 0)>0 for t in d["updates"]),("inactive object",k))
    if B is not None:
        need(B.shape==(4551,3,K) and sig(B)==d["checks"]["basis"],"basis drift")
    last=np.zeros((3,K))
    for e in d["events"]:
        need(np.array_equal(last,e["prior"]),"light trajectory")
        need([v["meta"]["frame"] for v in e["designs"]]==inner,"fit views")
        for v in e["designs"]:
            need(v["seeds"]==list(light_seeds(e["u"],v["meta"]["frame"])) and max(v["closure"])<=1e-5
                 and max(v["relative_to_change"])<=.003,"column check")
        need(e["replay"]<=1e-5 and 0<=e["max_gain_delta"]<=BOUND+1e-10,"domain")
        if B is not None:
            t,info=solve(e["moment"],B,last)
            np.testing.assert_allclose(t,e["proposal"],atol=1e-8,rtol=1e-8)
            need(abs(e["max_gain_delta"]-np.abs(gains(B,e["applied"])).max())<1e-9,"gain replay")
        last=np.asarray(e["applied"])
        expected={"F":np.zeros((3,K)),"C":e["proposal"],"R":d["terminal"]["theta"]}[arm]
        need(np.array_equal(last,expected) and finite(last),"application")
    need(np.array_equal(last,d["terminal"]["theta"]) and d["terminal"]["shell"]==d["events"][-1]["shell"]
         and d["terminal"]["shell"]==d["eval_shell"][arm],"terminal drift")
    need(sorted(d["records"])==sorted(frames),"all frames")
    names={"C":{"C","Y"},"F":{"F","X"},"R":{"R"}}[arm]
    for f,v in d["records"].items():
        need(v["meta"]["frame"]==f and v["meta"]["size"]==512 and set(v["rows"])==names,"frame")
        for mode,rows in v["rows"].items():
            need([u["base"] for u in rows]==list(eval_seeds(f)),"draw pairing")
            if f==frames[0]:need(rows[0]["roundtrip"]<=1e-5,"roundtrip")
            for z in rows:
                need(z["render_seconds"]>0,"timing")
                for t in ("raw","den"):
                    r=z[t]
                    need(set(r)=={"psnr","mae","linear","mse","bg"} and finite(list(r.values()))
                         and min(r.values())>=-1e-10 and
                         abs(-10*np.log10(max(1e-30,r["mse"]))-r["psnr"])<1e-7,"metric")
    return True

def paired(jobs):
    need(set(jobs)==set(ARMS),"arms")
    c,f,r=[jobs[a] for a in ARMS]
    for arm,a in jobs.items():
        need(a["arm"]==arm,"arm label")
        for k in ("seed","plan","pilot","n","start","seq","mi_render_key","sampler","checks"):
            need(a[k]==c[k],("unpaired",k))
        for v,m in a["records"].items():
            need(m["meta"]==c["records"][v]["meta"],("view",v))
        for x,y in zip(a["events"],c["events"]):
            need([u['meta'] for u in x["designs"]]==[u['meta'] for u in y["designs"]],"fit pairs")
    need(c["eval_shell"]["C"]==r["eval_shell"]["R"]==f["eval_shell"]["X"] and
         c["eval_shell"]["Y"]==f["eval_shell"]["F"]==c["checks"]["shell"],"counterfactual lamp")
    need(c["terminal"]["theta"]==r["terminal"]["theta"] and
         r["source_terminal"]==f["source_terminal"]==hashb(encode(c["terminal"])),"terminal pairing")
    need(all(e['shell']==f['eval_shell']['F'] for e in f['events']) and
         all(e['shell']==c['eval_shell']['C'] for e in r['events']),"control drift")
    return True

def describe(a,ix,lower=False):
    a=np.asarray(a,float)
    need(a.shape==(3,32,2) and finite(a),"shape")
    x=a.mean(axis=(0,2))
    loo=(x.sum()-x)/31
    w=x*(-1 if lower else 1)
    return dict(delta=float(x.mean()),ci=np.percentile(x[ix].mean(1),[2.5,97.5]).tolist(),
        seed=a.mean(axis=(1,2)).tolist(),draw=a.mean(axis=(0,1)).tolist(),
        rotations=x.reshape(4,8).mean(1).tolist(),loo=[float(loo.min()),float(loo.max())],
        wins=int((w>1e-6).sum()),ties=int((abs(w)<=1e-6).sum()),worst=VAL[int(w.argmin())],
        worst_delta=float(x[w.argmin()]),camera=dict(zip(VAL,x.tolist())))
def decision(d,active=True):
    def effect(k,db):
        p=d[k]["den_psnr"]
        return bool(p["delta"]>=db and p["ci"][0]>0 and min(p["seed"]+p["draw"])>0 and p["loo"][0]>0
          and sum(x>0 for x in p["rotations"])>=3 and min(p["rotations"])>=-.10)
    flags=dict(main=effect("C-F",.20),path=effect("C-R",.10),object=effect("C-X",.10),
        mae=d["C-F"]["den_mae"]["delta"]<0,raw=d["C-F"]["raw_psnr"]["delta"]>0,
        background=d["C-F"]["den_bg"]["delta"]>=-.10,active=bool(active))
    if not active:out="inactive_schedule"
    elif all(flags.values()):out="propose_independent_full_protocol"
    elif flags["main"] and not flags["path"]:out="no_schedule_advantage"
    elif flags["main"] and not flags["object"]:out="no_object_advantage"
    else:out="stop_this_joint_schedule"
    return dict(outcome=out,gates=flags,full_training_allowed=False,test_access_allowed=False,
        xml_allowed=False,model_selected=False,quality_claim=False)
def summarize(alljobs):
    rng=np.random.default_rng(6101)
    ix=(rng.integers(8,size=(20000,4,8))+8*np.arange(4)[None,:,None]).reshape(-1,32)
    for s in SEEDS:paired(alljobs[s])
    contrasts=["C-F","C-R","C-X","Y-F","X-F","C-Y","R-F","R-X"]
    table={k:{} for k in contrasts};levels={k:{} for k in "CFRXY"}
    owners=dict(C="C",Y="C",R="R",X="F",F="F")
    interaction={}
    for phase in ("den","raw"):
        for m in ("psnr","mae","bg","linear","mse"):
            name=phase+"_"+m
            x={}
            for k,a in owners.items():
                x[k]=np.array([[[row[phase][m] for row in alljobs[s][a]["records"][f]["rows"][k]] for f in VAL] for s in SEEDS])
                levels[k][name]=float(x[k].mean())
            for k in contrasts:
                a,b=k.split("-")
                table[k][name]=describe(x[a]-x[b],ix,m in ("mae","linear","mse"))
            interaction[name]=describe(x["C"]-x["Y"]-x["X"]+x["F"],ix,m in ("mae","linear","mse"))
    flags=[]
    for s in SEEDS:
        z=alljobs[s]["C"]; events=z["events"]
        flags.append(len({e["shell"] for e in events})>1 and z["eval_shell"]["C"]!=z['eval_shell']['Y'])
    # Descriptive drift during the shared HU prefix, before the first lamp update.
    drift={}
    for seed in SEEDS:
        x={k:np.asarray(v["train_view_loss"][:AT[0]],float) for k,v in alljobs[seed].items()}
        drift[str(seed)]={k:float(np.abs(x[k]-x["C"]).sum()/max(1.e-12,np.abs(x["C"]).sum())) for k in ("F","R")}
    return dict(prefix_relative_l1=drift,comparisons=table,levels=levels,interaction=interaction,
        decision=decision(table,all(flags)),active_by_seed=flags,unit="camera; internal development only")
def markdown(a):
    lines=["# Hotdog · §6.1","", "决定  "+a["decision"]["outcome"],"",
           "## 训练相机诊断","","| 比较 | 降噪前景 ΔPSNR | 95% CI | 胜帧 / 32 | ΔMAE | raw ΔPSNR | 背景 ΔPSNR |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for k,q in a["comparisons"].items():
        p=q["den_psnr"]
        lines.append("| %s | %+.5f | [%+.5f, %+.5f] | %d | %+.7f | %+.5f | %+.5f |"%
            (k,p["delta"],*p["ci"],p["wins"],q["den_mae"]["delta"],q["raw_psnr"]["delta"],q["den_bg"]["delta"]))
    lines+=["","C 为联合臂，F 为固定 HU，R 为第 64 次更新后固定 C 终灯。X 将终灯放到 F 物体，Y 将 HU 放到 C 物体。","",
            "32 台相机只在本轮更新中留出。误差区间以相机为单位，条件于同一场景和三个训练种子。","",
            "## 预定门槛",""]+["- %s  %s"%(k,"通过" if x else "未通过") for k,x in a["decision"]["gates"].items()]
    return "\n".join(lines)+"\n"

