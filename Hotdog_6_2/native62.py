"""Process-local CUDA/Mitsuba bridge. Uses unchanged historical trainer and guard on disk."""
from pathlib import Path
import time,random
from core62 import choose
import numpy as np
from core62 import (need,sig,hashb,save,encode,schedule,VAL,TRAIN,FIT,AT,PROBE,STEPS,TOKEN,
                    K,rel,basis,gains,emission,probe_mix,predicted,moment,solve,finite,scores,light_seeds,eval_seeds)

def adapt(repo):
    import run520 as old
    f,s=old.adapt(repo,False)
    one=old.prior(repo).previous(repo).one
    s=one(s,"    sched = schedule515(args.seed)","    sched = hook518.indices(stems)")
    s=one(s,'"schedule_sha256_expected": schedule_hash(args.seed),','"schedule_sha256_expected": hook518.schedule_hash,')
    s=one(s,"    trainer.save_checkpoint = trace520.reject_save","    trainer.save_checkpoint = hook518.no_save")
    s=one(s,'        trace520.finish(trainer.pipeline)','        if step==1999+hook518.n: trace520.finish(trainer.pipeline)')
    s=one(s,'        if step != 2000: raise RuntimeError("not step 2000")\n        ti_wrapper(step)\n        raise StopTrain("pilot518")',
          '        if not 2000 <= step < 2000+hook518.n: raise RuntimeError("step out of bounds")\n'
          '        result61 = ti_wrapper(step)\n        if step==1999+hook518.n: raise StopTrain("pilot518")\n        return result61')
    s=one(s,"    trace520.install(cfg,torch)","    cfg.write_mi_model_outputs=False\n    trace520.install(cfg,torch)")
    s=one(s,'    peak = PeakMeter(); peak.start()', '    peak = PeakMeter(); peak.start(); hook518.setup_meter=peak')
    compile(s,str(f),"exec")
    return f,s

def cpu(x):
    return x.detach().cpu().numpy().copy()

class Live:
    """Use a float64 runtime overlay. Never change HU.pt or persistent SH."""
    def __init__(self,q,cfg):
        import torch
        self.q=q; self.cfg=cfg
        need(q.n_s==4551 and q.near_min==4551 and q.keep_all and len(q.e_n)==57 and
            np.array_equal(cpu(q.shell_global),np.arange(4551)) and
            np.array_equal(cpu(q.near_global),np.arange(4551,4608)),"row identity")
        self.e=cpu(q.e_s)
        self.B=basis(cpu(q.cen_s),self.e)
        self.z=np.zeros((3,K))
        self.t=self.z.copy()
        self.key=q.dir_key
        self.stable=self.fixed()
        self.check()
    def fixed(self):
        q=self.q
        return [sig(cpu(x)) for x in (q.env.sh,q.e_n,q.bf.e[4551:],q._dir["coef"],q._dir["axes"],
          q.cen_s,q.cen_n,q.sig2_s,q.sig2_n,q.opac_s,q.opac_n,q.lists,q.counts,q.bnd)]
    def check(self):
        q=self.q
        need(q is q.env._shell_cuda and q.dir_key==self.key and self.stable==self.fixed(),"GS identity")
        now=emission(self.e,self.B,self.t)
        need(np.array_equal(cpu(q.e_s),now) and np.array_equal(cpu(q.bf.e[:4551]),now),"stale shell")
        return sig(now)
    def bind(self,t,probe=False):
        import torch
        q=self.q
        a=emission(self.e,self.B,t,probe)
        ten=torch.as_tensor(a,device=q.e_s.device,dtype=q.e_s.dtype)
        with torch.no_grad():
            q.e_s.copy_(ten)
            q.bf.e[:4551].copy_(ten)
        self.t=np.asarray(t,float).copy()
    def verify(self):
        import torch
        from proposal519 import sphere
        q=self.q
        dev=q.e_s.device
        d=torch.as_tensor(sphere(8192),dtype=torch.float64,device=dev).contiguous()
        o=torch.zeros_like(d)
        def query():
            with torch.no_grad():
                y,a=q.forward(o,d,self.cfg)
                y2=q._compose_dir(o,d,a['ids'],a['valid'],a['keep'],a['local'],self.cfg)
                r=rel(cpu(y2),cpu(y))
                need(r<1e-8,"CUDA and backward compositor")
                return cpu(y),[sig(cpu(a[k])) for k in ('ids','valid','keep')],r
        self.check()
        y,h,r=query()
        try:
            self.bind(probe_mix())
            self.check()
            v,t,u=query()
            need(h==t and rel(v,y)>1e-6,"dead emitter or changed hits")
        finally:self.bind(self.z)
        w,j,a=query()
        need(h==j and np.array_equal(w,y),"round trip")
        return dict(ids=h,probe_change=rel(v,y),compositor=max(r,u,a),shell=self.check(),basis=sig(self.B))

def make_hook(root,seed,arm,pilot,ph):
    import torch,drjit as dr,mitsuba as mi,cv2
    from hook519 import Probe,KEYS,snapshot,token
    import hotdog_light516r as light
    from start520 import mi_state

    class Joint(Probe):
        def __init__(self):
            super().__init__(root,"G",0)
            self.n=3 if pilot else STEPS
            self.at=(1,2) if pilot else AT
            self.frames=FIT[:2] if pilot else FIT
            self.seq=schedule(seed,self.n)
            self.schedule_hash=hashb(encode(self.seq))
            self.bound_shell=[];self.u=0;self.events=[];self.logs=[];self.b=[];self.skip=[]
            self.draws=0;self.view_losses=[]
        def indices(self,stems):
            need(sorted(stems)==TRAIN,"split")
            self.stems=stems
            return [[stems.index(f) for f in row] for row in self.seq]
        def no_save(self,step,*args,**kw):
            self.skip.append(int(step))
        def start(self,p):
            # Keep only the tested proposal, forward-seed trace and field guards.
            opt,loss=p.mi_opt_step,p.get_train_loss_dict
            super().start(p)
            p.mi_opt_step=opt;p.get_train_loss_dict=loss
            need(self.once_ok() and getattr(p,"light_opt",None) is None,"fixed guiding and no second optimizer")
            self.dm=p.datamanager;self.scene=p.sdf_scene;self.env=self.scene.environment()
            need(p.rotater is not None,"rotated scene")
            self.live=Live(self.qc,self.env.gs_cfg)
            self.setup_meter.stop()
            self.mi_meter=type(self.setup_meter)()
            self.mi_meter.start()
            self.t0=time.monotonic()
            self.prev=[self.qc.dir_calls,self.qc.dir_backward_calls]
            def opt61(step):
                import drjit as dr
                u=step-1999
                take=u in (1,self.n) or u in self.at or u-1 in self.at
                if take:
                    before={k:np.array(p.opt[key],copy=True) for k,key in KEYS.items()}
                    grad={k:float(np.linalg.norm(np.array(dr.grad(p.opt[key]),copy=True).astype(float))) for k,key in KEYS.items()}
                res=opt(step)
                if take:
                    stats={}
                    for k,key in KEYS.items():
                        a=before[k];b=np.array(p.opt[key],copy=True)
                        need(finite(a,b,grad[k]),"MI finite")
                        change=float(np.linalg.norm(b.astype(float)-a)) if b.shape==a.shape else None
                        stats[k]=dict(gradient=grad[k],update=change,old=sig(a),new=sig(b),shape=list(b.shape),
                            mean=float(b.mean()),std=float(b.std()))
                    self.logs.append(dict(step=u,values=stats))
                return res
            p.mi_opt_step=opt61
        def once_ok(self):
            return self.log["once"] and not self.log["disable_build"] and len(self.emit)==1
        def attach(self,batch,meta):
            need(self.u<self.n and len(self.b)<6 and meta['stem']==self.seq[self.u][len(self.b)] and
                 meta['image_idx']==meta['batch_image_idx'] and 'mask' not in batch,"schedule drift")
            if not self.b:self.bound_shell.append(self.live.check())
            self.b.append(meta["stem"])
            return batch
        def state(self):
            return hashb(encode(mi_state(self.p)))
        def camera(self,f,full):
            need(f in (self.frames if not full else (FIT[:4] if pilot else VAL)),"unauthorized camera")
            i=self.stems.index(f)
            item=self.dm.cached_train[i]
            idx=int(item.get("image_idx",i))
            need(idx==i,"camera index")
            self.p.rotater.apply_sdf_scene(self.scene,idx)
            sensor=self.sensor(i) if full else self.dm.mi_train_sensor_generator(i)
            self.p.rotater.apply_mi_sensor(sensor,idx)
            h,w=map(int,sensor.film().size())
            need(h==w and h>=32 and (not full or h==512),"film")
            img,mask=light.read_train_image_mask(f)
            # Full-resolution mask read for split support only, never a segmentation loss.
            ker=np.ones((7,7),np.uint8)
            fg=cv2.erode(mask.astype("u1"),ker)>0
            bg=cv2.dilate(mask.astype("u1"),ker)==0
            def shrink(m):
                return cv2.resize(m.astype("f4"),(w,h),interpolation=cv2.INTER_AREA)>.999
            if not full:
                fg,bg=shrink(fg),shrink(bg)
                img=cpu(item["image"]).reshape(h,w,3).astype(float)
            need(fg.any() and bg.any() and finite(img),"GT or regions")
            desc=dict(frame=f,idx=idx,gt=sig(img),fg=sig(fg),bg=sig(bg),size=h,
                      pose=sig(np.asarray(mi.traverse(sensor)["to_world"].matrix)),
                      rotation=sig(np.asarray(self.env.world_transform().matrix)))
            return sensor,img,fg,bg,desc
        def render_batches(self,sensor,base,n,h):
            q=self.qc;start=q.dir_calls
            a=np.zeros((h,h,3),float)
            with dr.suspend_grad():
                for k in range(n):
                    x=light.mi_render(self.p,self.scene,sensor,base+k,base+4+k)
                    dr.eval(x);torch.cuda.synchronize()
                    z=np.asarray(x,dtype="f4")[...,:3]
                    need(z.shape==a.shape and finite(z),"render array")
                    a+=z/n
                    self.draws+=1
                    del z,x
            need(q.dir_calls>start and self.env.gs_env._shell_cuda is q,"silent fallback")
            return a
        def refresh(self):
            # Only the first solve of E changes the active light. All other solves are controls.
            p=self.p; L=self.live;old=L.t.copy()
            start=time.monotonic()
            before=self.state()
            rstate=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state())
            pipeline_seed=int(np.array(p.seed))
            m=np.zeros((3,K+1,K+1));ds=[]
            try:
                for f in self.frames:
                    s,y,fg,bg,d=self.camera(f,False)
                    h=d['size']
                    # Balanced frame/region normalization. No adaptive mask or predicted-image threshold.
                    mask=fg|bg
                    y=y[mask]
                    w=(.05+np.clip(y,0,1))**-1.2
                    w*=np.where(fg[mask],.75/fg.sum(),.25/bg.sum())[:,None]
                    arr=[];errors=[];changed=[]
                    for b in light_seeds(self.u,f):
                        def sample(t,probe=False):
                            L.bind(t,probe)
                            return self.render_batches(s,b,1,h)[mask]
                        ref=sample(L.z)
                        cols=[ref]
                        for j in range(K):
                            theta=L.z.copy();theta[:,j]=PROBE
                            cols.append(sample(theta,True))
                        X=np.stack(cols,axis=2)
                        v=sample(probe_mix())
                        est=predicted(X,probe_mix())
                        errors.append(rel(v,est))
                        changed.append(float(np.abs(v-est).sum()/max(np.abs(v-ref).sum(),1e-12)))
                        if not ds and len(arr)==0:
                            replay=rel(sample(L.z),ref)
                            need(replay<1e-5,"HU replay")
                        arr.append(X)
                    need(max(errors)<=1e-5 and max(changed)<=.003,("response superposition",f,errors,changed))
                    m+=moment(np.stack(arr),y,w)/len(self.frames)
                    ds.append(dict(meta=d,seeds=list(light_seeds(self.u,f)),closure=errors,relative_to_change=changed))
                proposal,info=solve(m,L.B,old)
                live=choose(arm,self.u==self.at[0],proposal,old)
            finally:
                L.bind(old)
                random.setstate(rstate[0]);np.random.set_state(rstate[1])
                torch.set_rng_state(rstate[2]);torch.cuda.set_rng_state(rstate[3])
            need(before==self.state() and int(np.array(p.seed))==pipeline_seed,"inner step changed optimizer")
            L.bind(live)
            shell=L.check()
            need(token(snapshot(self.env))==TOKEN,"proposal drift")
            self.events.append(dict(u=self.u,prior=old.tolist(),proposal=proposal.tolist(),applied=live.tolist(),
                solve=info,moment=m.tolist(),max_gain_delta=float(abs(gains(L.B,live)).max()),
                designs=ds,replay=replay,object_state=before,shell=shell,seconds=time.monotonic()-start))
            print("refresh",arm,self.u,"rows",len(ds),"seconds",self.events[-1]["seconds"],flush=True)
        def step(self,step,losses):
            self.u+=1
            need(step==1999+self.u and self.u<=self.n and self.b==self.seq[self.u-1] and
                 self.count==1 and len(self.log['render'])==self.u*6,"MI update evidence")
            self.b=[]
            need("mask_loss" not in losses and token(snapshot(self.env))==TOKEN,"loss or proposal")
            value=float(losses["view_loss"].detach().cpu().reshape(-1)[0])
            need(np.isfinite(value),"nonfinite MI loss")
            self.view_losses.append(value)
            a=[self.qc.dir_calls,self.qc.dir_backward_calls]
            need(min(x-y for x,y in zip(a,self.prev))>0,"direction forward/backward")
            if self.u==1:
                need(self.log["effective"]==[TOKEN] and self.log["build_G"]["token"]==TOKEN,"G token")
                self.checks=self.live.verify()
            if self.u in self.at:self.refresh()
            self.prev=[self.qc.dir_calls,self.qc.dir_backward_calls]
            if self.u==self.n:
                torch.cuda.synchronize()
                self.mi_wall=time.monotonic()-self.t0
                self.mi_meter.stop()
                self.final_obj=self.state()
                self.current=self.live.t.copy()
                self.final_shell=self.live.check()
                # Only coefficients and hashes are retained.
                save(root/"terminal.json",dict(plan=ph,seed=seed,pilot=pilot,arm=arm,
                    shell=self.final_shell,theta=self.current.tolist(),object_state=self.final_obj))
                np.save(root/"basis.npy",self.live.B,allow_pickle=False)
                self.eval_meter=type(self.setup_meter)()
                self.eval_meter.start()
                try:self.evaluate()
                finally:self.eval_meter.stop()
                self.peaks={name:int(z.peak) if z.peak else None for name,z in
                    (("setup",self.setup_meter),("MI_incl_light",self.mi_meter),("evaluation",self.eval_meter))}
            elif self.u%32==0:print("MI",seed,arm,self.u,flush=True)

        def evaluate(self):
            from run526 import Plain
            L=self.live
            self.dm.rescale_train(1.0)
            self.sensor=light.sensor_setup(dict(dm=self.dm,pipeline=self.p))
            denoise=Plain()
            modes={"E":{"E":self.current,"Y":L.z},"F":{"F":L.z}}[arm]
            self.records={}
            self.eval_shell={}
            for k,t in modes.items():
                L.bind(t)
                self.eval_shell[k]=L.check()
            try:
                for j,f in enumerate(FIT[:4] if pilot else VAL):
                    sensor,y,fg,bg,desc=self.camera(f,True)
                    obs={}
                    order=list(modes)
                    if j%2:order.reverse()
                    for k in order:
                        L.bind(modes[k])
                        need(L.check()==self.eval_shell[k],"evaluation light")
                        rows=[]
                        for base in eval_seeds(f):
                            torch.cuda.synchronize();t=time.perf_counter()
                            raw=self.render_batches(sensor,base,4,512).astype("f4")
                            dt=time.perf_counter()-t
                            den=denoise(raw.copy())
                            def measures(x):
                                return scores(x,y,fg,bg)
                            rows.append(dict(base=base,raw=measures(raw),den=measures(den),
                                hashes=[sig(raw),sig(den)],render_seconds=dt))
                            if j==0 and len(rows)==1:
                                L.bind(L.z if k=="E" else probe_mix())
                                L.bind(modes[k])
                                check=self.render_batches(sensor,base,4,512).astype('f4')
                                rows[-1]["roundtrip"]=rel(check,raw)
                                need(rows[-1]["roundtrip"]<=1e-5,"evaluation replay mismatch")
                        obs[k]=rows
                    self.records[f]=dict(meta=desc,rows=obs)
            finally:L.bind(self.current)
            need(self.live.check()==self.final_shell and self.state()==self.final_obj and
                 token(snapshot(self.env))==TOKEN,"endpoint changed during evaluation")
    return Joint()

