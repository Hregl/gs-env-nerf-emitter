"""Read-only replay of the light solves, paired checks and camera statistics."""
import numpy as np
from core62 import (need,hashb,encode,sig,schedule,VAL,FIT,SEEDS,ARMS,AT,STEPS,BOUND,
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
    need(d["source_terminal"] is None,"external lamp")
    base=d["checks"]["shell"]
    target=d["events"][0]["shell"]
    need((target==base)==(arm=="F"),"first switch")
    need(d["bound_shell"]==[base]*at[0]+[target]*(n-at[0]),"wrong lamp during training")
    need(d["eval_shell"]==({"F":base} if arm=="F" else {"E":target,"Y":base}),"wrong evaluation binding")
    need(d["terminal"]["object_state"] and all(d["terminal"][k]==d[k] for k in ("arm","seed","plan","pilot")),"identity drift")
    for e in d["events"]:
        need(e["shell"]==target,"second switch")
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
        expected=np.zeros((3,K)) if arm=="F" else np.asarray(d["events"][0]["proposal"])*2
        need(np.array_equal(last,expected) and finite(last),"application")
    need(np.array_equal(last,d["terminal"]["theta"]) and d["terminal"]["shell"]==d["events"][-1]["shell"]
         and d["terminal"]["shell"]==d["eval_shell"][arm],"terminal drift")
    need(sorted(d["records"])==sorted(frames),"all frames")
    names={"E":{"E","Y"},"F":{"F"}}[arm]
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

def paired(a,b,same_run=True):
    for k in ("seed","pilot","n","start","seq","mi_render_key","sampler","checks"):
        need(a[k]==b[k],("unpaired",k))
    if same_run:need(a["plan"]==b["plan"],"plan mismatch")
    need(a["records"].keys()==b["records"].keys(),"frame count")
    for f,m in a["records"].items():
        need(m["meta"]==b["records"][f]["meta"],("view",f))
    for x,y in zip(a["events"],b["events"]):
        need([u["meta"] for u in x["designs"]]==[u["meta"] for u in y["designs"]],"fit pairs")
    return True

def cube(group,mode,phase,field):
    a=np.array([[[v[phase][field] for v in group[s]["records"][f]["rows"][mode]] for f in VAL] for s in SEEDS])
    need(a.shape==(3,32,2) and finite(a),"cube")
    return a

def contrast(a,b):
    rng=np.random.default_rng(6201)
    ix=(rng.integers(8,size=(20000,4,8))+8*np.arange(4)[None,:,None]).reshape(-1,32)
    out={}
    for phase in ('den','raw'):
        for field in ('psnr','mae','bg','mse','linear'):
            x=cube(*a,phase,field);y=cube(*b,phase,field)
            p=describe(x-y,ix,field in ('mae','mse','linear'))
            g=(x-y).mean(2).reshape(3,4,8).mean(2)
            p.update(left=float(x.mean()),right=float(y.mean()),cells=g.tolist(),
                leave_cell_min=float(((g.sum()-g)/11).min()),
                leave_group_min=float(((g.sum()-g.sum(0))/9).min()),
                leave_seed_min=float(((g.sum()-g.sum(1))/8).min()),
                mean_abs_seed_camera=float(abs((x-y).mean(2)).mean()))
            out[phase+'_'+field]=p
    return out
def drift(a,b):
    x=np.array(a['train_view_loss'][:64]);y=np.array(b['train_view_loss'][:64])
    return float(np.abs(x-y).sum()/max(1e-12,np.abs(y).sum()))
def stability(ph,old,f):
    for s in SEEDS:paired(old[s],f[s],False)
    q=contrast((f,'F'),(old,'F'))
    p=q['den_psnr']
    drift64=[drift(f[s],old[s]) for s in SEEDS]
    gates=dict(mean=abs(p['delta'])<=.05,max_seed=max(map(abs,p['seed']))<=.10,
         seed_camera=p['mean_abs_seed_camera']<=.20,mae=abs(q['den_mae']['delta'])<=.00020,
         prefix=max(drift64)<=.002)
    return dict(plan=ph,repeat=q,prefix_relative_l1=drift64,checks=gates,pass_repeat=all(gates.values()))
def quality(q):
    p=q['den_psnr']
    return dict(mean=p['delta']>=.20,ci=p['ci'][0]>0,draws=min(p['draw'])>0,seeds=min(p['seed'])>0,
         loo=p['loo'][0]>0,rotations=sum(v>0 for v in p['rotations'])>=3 and min(p['rotations'])>=-.10,
         no_cell_dependence=p['leave_cell_min']>0 and p['leave_group_min']>0,
         mae=q['den_mae']['delta']<0,raw=q['raw_psnr']['delta']>0,
         background=q['den_bg']['delta']>=-.10)
def conclude(ph,old,f,e):
    r=stability(ph,old,f)
    comps={'F1-F0':r['repeat']};checks=dict(repeat=r['pass_repeat'])
    diag={}
    if not r["pass_repeat"]:
        need(not e,"E forbidden after failed repeat")
        outcome="stop_repeat_drift"
    else:
        need(set(e)==set(SEEDS),"missing early runs")
        for s in SEEDS:paired(f[s],e[s])
        for label,base in (("F1",f),("F0",old)):
            q=comps['E-'+label]=contrast((e,'E'),(base,'F'))
            checks.update({label+'_'+k:v for k,v in quality(q).items()})
            comps['Y-'+label]=contrast((e,'Y'),(base,'F'))
        comps['E-Y']=contrast((e,'E'),(e,'Y'))
        diag['prefix_relative_l1']=[drift(e[s],f[s]) for s in SEEDS]
        checks['prefix']=max(diag['prefix_relative_l1'])<=.002
        # A test of compatibility with HU, not a physical ground truth comparison.
        checks['HU_compatibility']=all(comps['Y-'+k]['den_psnr']['delta']>=-.10 for k in ('F1','F0'))
        if all(checks.values()):outcome='propose_separate_validation'
        elif all(v for k,v in checks.items() if k!='HU_compatibility'):outcome='stop_HU_incompatibility'
        else:outcome='stop_early_freeze'
    return dict(plan=ph,comparisons=comps,diagnostics=diag,repeat_checks=r['checks'],
        decision=dict(outcome=outcome,gates=checks,quality_claim=False,full_training_allowed=False,
          model_selected=False,test_access_allowed=False,xml_allowed=False))
def markdown(a):
    lines=['# Hotdog §6.2','','结果为 '+a['decision']['outcome'],'',
      '| 比较 | 降噪前景 ΔPSNR | 95% CI | 胜帧 / 32 | ΔMAE | raw ΔPSNR | 背景 ΔPSNR | 去掉任一组的最低值 |',
      '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,q in a['comparisons'].items():
        p=q['den_psnr']
        lines.append('| %s | %+.5f | [%+.5f, %+.5f] | %d | %+.7f | %+.5f | %+.5f | %+.5f |' %
           (k,p['delta'],*p['ci'],p['wins'],q['den_mae']['delta'],q['raw_psnr']['delta'],
             q['den_bg']['delta'],p['leave_group_min']))
    lines+=['','F0 为原固定灯，F1 为复跑固定灯。若复跑通过，E 只在第 64 步后应用一次光源更新，Y 为 E 物体放回 HU。',
        '区间仅描述既有 32 台训练相机和三个固定训练种子。空缺项表示对应实验未启动。','',
        '## 复跑检查','']+['- %s  %s'%(k,'通过' if v else '未通过') for k,v in a['repeat_checks'].items()]
    lines+=['','## 判定','']+['- %s  %s'%(k,'通过' if v else '未通过') for k,v in a['decision']['gates'].items()]
    return '\n'.join(lines)+'\n'

