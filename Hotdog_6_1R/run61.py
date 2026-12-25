"""Locked short-run training & replay. No changes to the installed backend."""
import argparse,datetime,os,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
from core61 import (BASE,OUT,SEEDS,ARMS,VAL,TRAIN,FIT,POOL,CAL,AT,STEPS,TOKEN,BOUND,ETA,RIDGE,
                    need,read,sha,hashb,encode,save,schedule)
from score61 import valid_job,paired,summarize,markdown
from native61 import adapt,make_hook
HERE=Path(__file__).resolve().parent
PLAN='plan61.json'
FIXED="9ba27bac6dc7eecaa134d0b0f70fd41cee22962705edeb651af1e9282a4ee489"
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def package():
    out={}
    for l in (HERE/'SHA256SUMS.txt').read_text('utf8').splitlines():
        k,s=l.split("  ")
        need(s==Path(s).name and s not in out and sha(HERE/s)==k,("package",s))
        out[s]=k
    need(set(out)=={f.name for f in HERE.iterdir() if f.suffix in ('.py','.md','.json')},"package list")
    return out
def setup(repo):
    for part in ("experiments","Hotdog_5_26","Hotdog_5_18","Hotdog_5_19","Hotdog_5_20"):
        name=str(repo/part)
        if name not in sys.path:sys.path.insert(0,name)
    import run520 as lib
    need(Path(lib.__file__).resolve()==repo/"Hotdog_5_20/run520.py","repo import")
    return lib
def normalized(path,expected):
    b=path.read_bytes()
    lf=b.replace(b'\r\n',b'\n')
    need(expected in (hashb(b),hashb(lf),hashb(lf.replace(b'\n',b'\r\n'))),("source",str(path)))
def source(repo):
    lib=setup(repo)
    p=repo/'results/hotdog_start_520/plan520.json'
    normalized(p,FIXED)
    doc=read(p)
    code=lib.sources(repo)
    need(set(code["files"])==set(doc["code"]["files"]) and code["warm"]==doc["code"]["warm"],"adapter identity")
    for f,h in doc["code"]["files"].items():normalized(repo/f,h)
    import run526
    f,src=adapt(repo)
    return dict(historical=code,adapter=hashb(src.encode()),extra={f:sha(repo/f) for f in
         ["experiments/hotdog_light516r.py","gs_env/fast_query.py","Head_5_13/direction513.py",
          "experiments/hotdog_guard516r.py"]},package=package(),package526=run526.package())
def audit(repo):
    c=source(repo)
    import run526
    d=repo/'results/hotdog_budget_526'
    normalized(d/"report_manifest526.json","1222b7aa5f598bf6e1f2caefd34b34907e7ea9a4ddad4795a518745229ec9c8f")
    a=read(d/"report_manifest526.json")
    need(len(a["report_files"])==14,"inventory")
    for n,q in a['report_files'].items():normalized(d/n,q["sha256"])
    hist=run526.replay(repo,thin=True)
    need(hist["decision526.json"]["outcome"]=="stop_512_upgrade" and hist["plan526.json"]["frames"]==VAL,"history")
    need(len(POOL)==148 and set(FIT)<=set(POOL) and len(FIT)==16 and len(VAL)==32 and not set(VAL)&set(CAL),"split")
    need([sum(int(f)//50==i for f in VAL) for i in range(4)]==[8]*4,"strata")
    print("CPU audit OK | 526 (14) + 520 adapter + 61 schedule")
    return dict(source=c,prior=hist["decision526.json"])
def git(repo,*args):return subprocess.check_output(["git","-C",str(repo),*args],text=True).strip()
def assets(repo,full):
    lib=setup(repo)
    old=lib.prior(repo);old.previous(repo)
    import hotdog_common516r as c
    need(repo==c.ROOT.resolve() and c.TRAIN==TRAIN and c.CALIB==CAL,"workspace or split")
    d=lib.read(repo/lib.OLD/'plan519.json',lib.PLAN)
    h=read(repo/'results/hotdog_start_520/plan520.json')["inputs"]
    plan,lamp=old.previous(repo).oldmeta(repo)
    need(lamp['direction']==d['direction'] and lamp['SU']==d['HU'],"base binding")
    for k,f in dict(config=Path(plan["config"]),HU=c.LIGHT_DIR/"HU.pt",J=c.LIGHT_DIR/"J.npz",
                  geometry=c.GEOM_DIR/"geometry.pt",voxel=c.REPO/"scenes/init_voxels/hotdog-diffuse/sdf-data-.vol").items():
        need(sha(f)==h[k],("asset",k))
    need(sha(c.DATA/'transforms.json')==plan["data"]["transforms_sha256"],"transforms")
    if full:
        for f in TRAIN:
            need([sha(c.DATA/"images"/(f+".exr")),sha(c.DATA/"masks"/(f+".png"))]==plan["data"]["training_hashes"][f],
                 ("training image",f))
        for x in d['anchors'].values():
            for v in x.values():need(sha(v["path"])==v["sha"],("u0",v["path"]))
    return dict(anchors=d["anchors"],inputs=h,direction=d["direction"],plan=d["old_plan"],
                meta=sha(c.GEOM_DIR/'geometry_meta.json'))
def clean(repo):
    need(git(repo,"rev-parse","HEAD")==BASE,"wrong base")
    need(not git(repo,"diff","--name-only","HEAD","--","experiments","third_party","gs_env","Head_5_13",
      "Hotdog_5_18","Hotdog_5_19","Hotdog_5_20","Hotdog_5_26"),"changed source")
def plan(repo,work):
    clean(repo)
    need(repo!=work and repo not in work.parents and (not work.exists() or not any(work.iterdir())),"new external work")
    d=repo/OUT
    need(not d.exists() or not any(d.iterdir()),"new results folder required")
    chk=audit(repo); old=assets(repo,True)
    work.mkdir(exist_ok=True,parents=True)
    required=sum(Path(t['path']).stat().st_size for a in old["anchors"].values() for t in a.values())+2*2**30
    free=shutil.disk_usage(work).free
    need(free>=required,("please choose another --work",required,free))
    p=dict(base=BASE,repo=str(repo),work=str(work),created=utc(),code=chk['source'],history=chk['prior'],
        assets=old,free=int(free),seeds=list(SEEDS),arms=list(ARMS),steps=STEPS,at=list(AT),
        recipes=dict(bound=BOUND,eta=ETA,ridge=RIDGE,common="HU+G, 3 same-cost shadow light solves",
              primary="C-F >=0.20 dB; C-R and C-X >=0.10; all gates per score61.decision",
              validation="internal training views held out of this MI schedule only, 2x256 spp, OptiX separately"),
        fit=FIT,val=VAL,seq={str(s):schedule(s,STEPS) for s in SEEDS},pilot=dict(seed=SEEDS[0],steps=3,at=[1,2],val=FIT[:4]),
        full_training_allowed=False,xml_allowed=False,test_access_allowed=False,model_selected=False,quality_claim=False)
    save(d/PLAN,p);save(work/PLAN,p)
    print("LOCK",sha(d/PLAN),work)
def locked(repo):
    clean(repo)
    f=repo/OUT/PLAN;p=read(f);w=Path(p['work'])
    need(p["base"]==BASE and p["repo"]==str(repo) and sha(f)==sha(w/PLAN) and source(repo)==p["code"],"lock drift")
    need(assets(repo,False)==p["assets"],"assets")
    return p,w,sha(f)
def tag(s,a,pilot):
    return ("pilot_" if pilot else "run_")+str(s)+"_"+a
def job(repo,s,arm,pilot):
    lib=setup(repo);doc,w,ph=locked(repo);old=lib.prior(repo)
    import hotdog_common516r as c, hotdog_guard516r as gu
    from start520 import Trace
    need(s in SEEDS and arm in ARMS and (not pilot or s==SEEDS[0]),"job")
    if not pilot:need(read(repo/OUT/'pilot61.json')==dict(plan=ph,pass_engineering=True),"pilot first")
    terminal=None;terminal_hash=None
    if arm!="C":
        path=w/tag(s,"C",pilot)/"G0/terminal.json"
        t=read(path);terminal_hash=sha(path)
        need(t["plan"]==ph and (t["seed"],t["arm"],t["pilot"])==(s,"C",pilot),"terminal")
        terminal=np.array(t["theta"],float)
    r=w/tag(s,arm,pilot)/"G0";r.mkdir(parents=True,exist_ok=False)
    c.R=r;c.WORK=r/"scratch";c.SEEDS=SEEDS
    shared=w/"shared"/("s%d"%s)
    allowed=[]
    for name in ("step-000001999.ckpt","sidecar-000001999.pt"):
        v=doc["assets"]["anchors"][str(s)][name]
        dst=shared/"u0/sdf-nerfacto/v1/nerfstudio_models"/name
        old.copy_once(v["path"],dst,v["sha"])
        allowed.append(dst.resolve())
    old.copy_once(repo/old.OLD/"plan516r.json",r/"plan516r.json",doc["assets"]["plan"])
    # Reuse the checked original plan. Do not call revision516.data_refs on XML files.
    c.plan_and_sha=lambda:(read(r/"plan516r.json"),doc["assets"]["plan"])
    f,src=adapt(repo)
    tr=Trace(r,"W0",allowed,[c.LIGHT_DIR/"HU.pt",c.GEOM_DIR/"geometry.pt"])
    sys.addaudithook(tr.audit_open)
    # Same process-local imports as the project workstation, before the first vendor import.
    for part in (".","Head_5_13","Head_5_14","Head_5_15","Hotdog_5_16R",
                 "third_party/nerf-emitter-main/differentiable-sdf-rendering/python",
                 "third_party/nerf-emitter-main"):
        x=str((repo/part).resolve())
        if x not in sys.path:sys.path.insert(0,x)
    c.setup_runtime()
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    h=make_hook(r,s,arm,pilot,terminal,ph)
    sys.argv=[str(f),"arm","--seed",str(s),"--out-root",str(r/"model"),"--arm","SU"]
    ctx=dict(__file__=str(f),__name__="__main__",shared518=shared,pilot518=True,hook518=h,trace520=tr)
    try:exec(compile(src,str(f),"exec"),ctx)
    finally:save(r/"access61.json",tr.log)
    folder=r/"logs"/("s%d_SU"%s)
    start=read(folder/"train_SU_start.json")
    need(start["schedule_sha256_expected"]==h.schedule_hash and start["loaded_step"]==1999 and
         start["u0_source_checkpoint_sha256"]==doc["assets"]["anchors"][str(s)][allowed[0].name]["sha"] and
         start["sidecar_restored"]["sha256"]==doc["assets"]["anchors"][str(s)][allowed[1].name]["sha"],"warm load")
    need(start["light_witness"]["light_sha256"]==doc["assets"]["inputs"]["HU"] and
         start["light_witness"]["direction_key"]==doc["assets"]["direction"],"initial HU")
    lines=[__import__("json").loads(z) for z in (folder/'steps.jsonl').read_text('utf8').splitlines()]
    need([z["step"] for z in lines]==list(range(2000,2000+h.n)) and len(h.log["render"])==h.n*6,"update count")
    need(not list(r.rglob("*.ckpt")) and not list(r.rglob("sidecar*.pt")) and h.count==1 and
         h.log["effective"]==[TOKEN] and h.log["build_G"]["token"]==TOKEN,"no saves, exactly one G")
    need([ [y['stem'] for y in z["images"]] for z in lines]==h.seq,"train order")
    for u,z in enumerate(lines):
        for j,y in enumerate(z["images"]):
            o=h.log["render"][u*6+j]
            need(y["render_seed_base"]==o["seed"] and y["spp"]==o["spp"],"render schedule")
    summ={k:start[k] for k in ("params_sha256_start","u0_source_checkpoint_sha256","lr","t","voxel_sha256","opt_keys")}
    summ.update(mi=tr.mi,field=tr.log["active_field"])
    batches=[(a['images'],a['lr_before'],a['lr_after']) for a in lines]
    payload=dict(plan=ph,seed=s,arm=arm,pilot=pilot,n=h.n,seq=h.schedule_hash,start=summ,
        mi_render_key=hashb(encode([h.log["render"],batches])),sampler=TOKEN,neural_calls=sum(h.calls.values())+sum(tr.log['setup_calls'].values()),
        guard=gu.summary(),trace=tr.log,pdf=h.log["pdf"][0],checks=h.checks,
        vjp=int(h.qc.dir_backward_calls),updates=h.logs,events=h.events,records=h.records,eval_shell=h.eval_shell,
        terminal=read(r/"terminal.json"),source_terminal=terminal_hash,forward_batches=h.draws,
        mi_wall=h.mi_wall,train_view_loss=h.view_losses,peak_mib=max(z["gpu_peak_mib"] for z in lines),basis_sha=sha(r/"basis.npy"),
        steps_sha=sha(folder/'steps.jsonl'),skipped_saves=h.skip)
    valid_job(payload,np.load(r/"basis.npy",allow_pickle=False))
    save(r/"done.json",payload)


def execute(repo,all_runs):
    doc,w,ph=locked(repo)
    d=repo/OUT
    need(assets(repo,True)==doc["assets"],"pre-run assets")
    def one(s,arm,pilot):
        key=tag(s,arm,pilot)
        r=w/key/'G0';dest=d/"jobs"/(key+".json")
        if not dest.exists():
            need(shutil.disk_usage(w).free>2**30,"work space under 1 GiB")
            need(not r.exists() and not (w/(key+".log")).exists(),("preserve previous failed attempt",key))
            print("Start",key,utc(),flush=True)
            log=w/(key+".log")
            temp=w/'temp';temp.mkdir(exist_ok=True)
            cmd=[sys.executable,"-B","-u",str(HERE/"run61.py"),"job","--repo",str(repo),
                 "--seed",str(s),"--arm",arm]+(["--pilot"] if pilot else [])
            t=time.monotonic()
            with log.open("xb") as file:
                ret=subprocess.run(cmd,cwd=repo,stdout=file,stderr=subprocess.STDOUT,
                    env=dict(os.environ,TMP=str(temp),TEMP=str(temp),TMPDIR=str(temp),PYTHONUTF8="1",
                             OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1"))
            wall=time.monotonic()-t
            need(ret.returncode==0,(str(log),ret.returncode))
            rec=read(r/"done.json")
            save(dest,dict(wall_s=wall,log_sha=sha(log),record=rec,utc=utc()))
        res=read(dest)
        rec=res["record"]
        need(res['log_sha']==sha(w/(key+".log")) and rec==read(r/"done.json") and
             rec["basis_sha"]==sha(r/"basis.npy") and rec["terminal"]==read(r/"terminal.json") and
             rec["steps_sha"]==sha(r/"logs"/("s%d_SU"%s)/"steps.jsonl") and
             (rec['plan'],rec['seed'],rec['arm'],rec['pilot'])==(ph,s,arm,pilot),"job drift")
        valid_job(rec,np.load(r/"basis.npy",allow_pickle=False))
        print("Verified",key,round(res["wall_s"],2),"s",flush=True)
        return rec
    def group(s,pilot):
        jobs={a:one(s,a,pilot) for a in (ARMS if s!=5182 else ("C","R","F"))}
        paired(jobs)
        return jobs
    batch=group(SEEDS[0],True)
    need(batch["C"]["events"][0]["max_gain_delta"]>1e-10,"no pilot change")
    save(d/"pilot61.json",dict(plan=ph,pass_engineering=True))
    print("Engineering pilot passed")
    if not all_runs:return
    jobs={s:group(s,False) for s in SEEDS}
    need(assets(repo,True)==doc["assets"],"post-run assets")
    for s in SEEDS:
        for name,a in doc["assets"]["anchors"][str(s)].items():
            need(sha(w/"shared"/("s%d"%s)/"u0/sdf-nerfacto/v1/nerfstudio_models"/name)==a["sha"],"shared warm drift")
    t=summarize(jobs);save(d/"scores61.json",t)
    tot={p.stem:read(p)["wall_s"] for p in sorted((d/"jobs").glob("*.json"))}
    need(len(tot)==12,"job count")
    save(d/"cost61.json",dict(job_wall_s=tot,sum_s=sum(tot.values()),
        training_s={tag(s,a,False):jobs[s][a]['mi_wall'] for s in SEEDS for a in ARMS},
        light_s={tag(s,a,False):sum(z['seconds'] for z in jobs[s][a]['events']) for s in SEEDS for a in ARMS}))
    table=d/"tables61.md"
    if table.exists():need(table.read_bytes()==markdown(t).encode("utf8"),"table drift")
    else:table.write_bytes(markdown(t).encode("utf8"))
    files=[d/z for z in (PLAN,"pilot61.json","scores61.json","cost61.json","tables61.md")]+sorted((d/"jobs").glob("*.json"))
    save(d/"manifest61.json",dict(stage="6.1",plan=ph,assets_after=True,decision=t["decision"],
                                 files={f.relative_to(d).as_posix():sha(f) for f in files}))
    for path in files+[d/"manifest61.json"]:
        setup(repo).prior(repo).copy_once(path,w/"backup/R"/path.relative_to(d),sha(path))
    print(markdown(t))
    replay(repo,False)
def replay(repo,thin):
    d=repo/OUT;m=read(d/"manifest61.json");p=read(d/PLAN);w=Path(p["work"])
    ph=m["plan"]
    need(p["base"]==BASE and p["code"]["package"]==package() and ph==m["files"][PLAN]
         and m["assets_after"] and len(m["files"])==17,"manifest")
    for f,h in m["files"].items():
        need(".." not in Path(f).parts and not Path(f).is_absolute(),"invalid filename")
        normalized(d/f,h)
    jobs={}
    for pilot,s in [(True,SEEDS[0])]+[(False,s) for s in SEEDS]:
        group={}
        for arm in ARMS:
            k=tag(s,arm,pilot)
            item=read(d/"jobs"/(k+".json"))
            z=item["record"]
            need((z["plan"],z["pilot"],z["arm"],z["seed"])==(ph,pilot,arm,s),"job ID")
            B=None
            if not thin:
                r=w/k/"G0"
                need(z==read(r/"done.json") and z["basis_sha"]==sha(r/"basis.npy") and
                     sha(w/(k+".log"))==item["log_sha"] and z["terminal"]==read(r/"terminal.json") and
                     z["steps_sha"]==sha(r/"logs"/("s%d_SU"%s)/"steps.jsonl"),"scratch changed")
                B=np.load(r/"basis.npy",allow_pickle=False)
            valid_job(z,B)
            group[arm]=z
        paired(group)
        if not pilot:jobs[s]=group
    t=summarize(jobs)
    setup(repo)
    from audit526 import equal
    equal(t,read(d/"scores61.json"))
    need(t["decision"]==m["decision"] and markdown(t)==(d/"tables61.md").read_text("utf8"),"report changed")
    print("Replay OK", "thin" if thin else "moments+metrics",t['decision']['outcome'])
if __name__=="__main__":
    pa=argparse.ArgumentParser()
    pa.add_argument("mode",choices=("audit","plan","pilot","run","job","replay"))
    pa.add_argument("--repo",type=Path,default=Path.cwd())
    pa.add_argument("--work",type=Path,default=Path("E:/projPaperNew_61R"))
    pa.add_argument("--seed",type=int);pa.add_argument("--arm",choices=ARMS)
    pa.add_argument("--pilot",action="store_true");pa.add_argument("--thin",action="store_true")
    a=pa.parse_args();root=a.repo.resolve()
    if a.mode=="audit":audit(root)
    if a.mode=="plan":plan(root,a.work.resolve())
    if a.mode in ("run","pilot"):execute(root,a.mode=="run")
    if a.mode=="job":job(root,a.seed,a.arm,a.pilot)
    if a.mode=="replay":replay(root,a.thin)

