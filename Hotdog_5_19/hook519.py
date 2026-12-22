"""One disposable step. Probe is installed after the native GS binding, before the first MI callback."""
from pathlib import Path
import time
import numpy as np
from audit519 import require,sha,digest,save,TRAIN
from proposal519 import token,check,pdf,sphere,quadrature
KEYS={'sdf':'SamplingIntegrator.sdf.data','rho':'diffuse-bsdf.reflectance.volume.data'}
def arr(x):return np.array(x,copy=True)
def as_sig(x):return digest(np.ascontiguousarray(x).tobytes())
def snapshot(e):
    import mitsuba as mi
    x=mi.traverse(e)
    p=x['position']
    a=dict(position=np.stack([arr(getattr(p,k)).reshape(-1) for k in 'xyz'],axis=1),
           weight=arr(x['weight']).reshape(-1),std=arr(x['std']).reshape(-1))
    check(a)
    return a
def install(e,a):
    import mitsuba as mi
    x,w,s=check(a)
    t=mi.traverse(e)
    t['position']=mi.Point3f(*[mi.Float(np.ascontiguousarray(c,'f')) for c in x.T])
    t['weight']=mi.Float(np.ascontiguousarray(w,'f'))
    t['std']=mi.Float(np.ascontiguousarray(s,'f'))
    t.update()
    require(token(snapshot(e))==token(a),'proposal readback')
def load_props(p,n):
    with np.load(p,allow_pickle=False) as f:
        return [{k:f[f'{i}_{k}'] for k in ('position','weight','std')} for i in range(n)]
def dump_props(p,vals):
    np.savez(p,**{f'{i}_{k}':x for i,v in enumerate(vals) for k,x in v.items()})
def pdf_test(e,a):
    import mitsuba as mi
    x=np.array([.54,.46,.51])
    t=e.world_transform()
    it=mi.SurfaceInteraction3f()
    it.p=t.transform_affine(mi.Point3f(*x))
    n=4096
    u=np.random.default_rng(519).random((2,n)).astype('f')
    samp,_=e.sample_direction(it,mi.Point2f(mi.Float(u[0]),mi.Float(u[1])))
    y=arr(samp.pdf).reshape(-1)
    z=arr(e.pdf_direction(it,samp)).reshape(-1)
    q=t.inverse().transform_affine(samp.d)
    d=np.stack([arr(getattr(q,k)).reshape(-1) for k in 'xyz'],axis=1).astype(float)
    d=d/np.linalg.norm(d,axis=1,keepdims=True)
    ref=pdf(a,x,d)
    ds=mi.DirectionSample3f()
    ww=sphere(n)
    ds.d=t.transform_affine(mi.Vector3f(*[mi.Float(np.ascontiguousarray(k,'f')) for k in ww.T]))
    uni=arr(e.pdf_direction(it,ds)).reshape(-1)
    require(y.shape==(n,) and np.isfinite([y,z,ref,uni]).all() and y.min()>0 and uni.min()>0,'pdf support')
    ratio=lambda l,r:float(np.abs(l-r).sum()/max(1e-30,np.abs(r).sum()))
    out=dict(sample_pdf_rel=ratio(y,z),analytic_rel=ratio(z,ref),
             analytic_uniform_rel=ratio(uni,pdf(a,x,ww)),min_pdf=float(uni.min()),
             integral_by_inverse_pdf=float(np.mean(1./z)/(4*np.pi)))
    require(out['sample_pdf_rel']<=1e-5 and max(out['analytic_rel'],out['analytic_uniform_rel'])<.01,('PDF',out))
    return out
class Probe:
    def __init__(self,path,arm,draw):
        self.path=Path(path)
        self.arm=arm
        self.draw=draw
        self.calls={}
        self.count=0
        self.log=dict(calls=self.calls,arm=arm,draw=draw)
        self.buf=[]
    def watch(self,obj,key,tag,forbid=False):
        orig=getattr(obj,key,None)
        if not callable(orig):return
        self.calls[tag]=0
        def obs(*a,**kw):
            self.calls[tag]+=1
            if forbid:raise RuntimeError('forbidden model call in replay or GS arm: '+tag)
            if tag=='bundle':
                b=a[0] if a else kw['camera_ray_bundle']
                self.log['bundle_rays']=int(len(b))
            return orig(*a,**kw)
        setattr(obj,key,obs)
    def start(self,pipeline):
        import torch,drjit as dr
        import nerfstudio.path_guiding.vmf_guiding as vm
        from emitters.nerf import NeRFEmitter
        import nerfstudio.pipelines.mitsuba_sdf as pipe
        self.p=p=pipeline
        e=p.sdf_scene.environment()
        self.qc=qc=e.gs_env._shell_cuda
        require(qc._dir is not None and qc.keep_all and not e.near_mis,'HU binding')
        require(type(p.path_guiding).__name__=='VonMisesFisherGuiding','unexpected guiding')
        self.emit=[e]+list(p.sdf_scene.integrator().adjoint_emitters)
        def desc(x):return type(x).__module__+'.'+type(x).__name__
        self.log.update(model=desc(p.model),field=desc(getattr(p.model,'field',None)),
            implementation=getattr(p.model.get_point_lights,'__qualname__','unknown'),
            adjoint=p.config.adjoint_sampling_strategy,mode=p.config.ray_source,
            emitters=len(self.emit),once=bool(p.config.no_update_nerf),scale=float(e.gs_scale),
            disable_build=bool(p.config.disable_build_emitter_proposal),light=qc.dir_key)
        save(self.path/'setup519.json',dict(self.log))
        self.watch(NeRFEmitter,'eval','nerf_eval',True)
        deny=self.arm in ('F','G')
        for obj,k,label in [(p.model,'get_point_lights_for_camera_ray_bundle','bundle'),
               (p.model,'get_point_lights','get_point_lights'),(p.model,'forward','model_forward'),
               (vm,'cluster_light','cluster'),(vm,'extract_light_point_cloud','pc')]:
            self.watch(obj,k,label,deny)
        field=getattr(p.model,'field',None)
        if field is not None:
            for k in ('forward','get_density','get_outputs'):
                self.watch(field,k,'field_'+k,deny)
        self.log['instrumented_methods']=sorted(self.calls)
        original=p.build_emitter_proposal
        def build():
            torch.cuda.synchronize()
            t=time.perf_counter()
            self.count+=1
            require(self.count==1,'more than one proposal build')
            if self.arm in ('B','L'):
                original()
                tmp=[snapshot(o) for o in self.emit]
                self.log['before_lock']=[token(a) for a in tmp]
            if self.arm in ('F','L'):
                vals=load_props(self.path.parent/'B0'/'proposal.npz',len(self.emit))
                for o,a in zip(self.emit,vals):install(o,a)
            if self.arm=='G':
                # Force the proposal to be recomputed once per u0 from GS alone.
                # Other draws of exactly this u0 load that immutable result.
                if self.path.name in ('G0','Grep'):
                    a,self.log['build_G']=quadrature(qc,e.gs_cfg,float(e.gs_scale))
                    vals=[a]*len(self.emit)
                else: vals=load_props(self.path.parent/'G0'/'proposal.npz',len(self.emit))
                for o,a in zip(self.emit,vals):install(o,a)
            now=[snapshot(o) for o in self.emit]
            torch.cuda.synchronize()
            self.log.update(build_seconds=time.perf_counter()-t,effective=[token(a) for a in now],
                            calls_during_build=dict(self.calls))
            dump_props(self.path/'proposal.npz',now)
            if self.path.name=='G0':
                self.log['pdf']=[pdf_test(o,a) for o,a in zip(self.emit,now)]
            # Explicitly witness unmodified GS radiance for the same canonical rays.
            with torch.no_grad():
                d=torch.tensor(sphere(8192),device=qc.cen_s.device,dtype=torch.float64)
                y,h=qc.forward(torch.zeros_like(d),d,e.gs_cfg)
                self.log['ray_hash']=[as_sig(t.detach().cpu().numpy()) for t in (y,h['ids'],h['valid'],h['keep'])]
            self.log['render_counter_start']=[int(qc.dir_calls),int(qc.dir_backward_calls)]
            save(self.path/'build.json',self.log)
        p.build_emitter_proposal=build
        orig_render=pipe.render_aggregate
        self.log['render']=[]
        def render(*a,**kw):
            require(self.count==1,'native callback did not construct a proposal')
            off=65536*self.draw
            rec={}
            for k in ('seed','seed_grad'):
                v=kw[k]
                rec[k]=int(v.item() if hasattr(v,'item') else v)+off
                if off:kw[k]=v+off
            rec.update(spp=int(kw['spp']),batch=int(kw['spp_per_batch']))
            self.log['render'].append(rec)
            return orig_render(*a,**kw)
        pipe.render_aggregate=render
        orig_opt=p.mi_opt_step
        def tensors():return {name:arr(p.opt[k]) for name,k in KEYS.items()}
        def grads():return {name:arr(dr.grad(p.opt[k])) for name,k in KEYS.items()}
        self.payload={}
        def opt(step):
            require(step==2000,'only first update allowed')
            before=tensors()
            self.log['initial']={k:as_sig(v) for k,v in before.items()}
            for k,v in grads().items():self.payload[k+'_grad']=v
            validator=p.opt_config.validate_gradients
            def observe(*a,**kw):
                ret=validator(*a,**kw)
                for k,v in grads().items():self.payload[k+'_valid']=v
                return ret
            p.opt_config.validate_gradients=observe
            ret=orig_opt(step)
            for k,v in tensors().items():
                require(v.shape==before[k].shape,'resolution changed on first step')
                self.payload[k+'_update']=v-before[k]
                if k=='sdf':self.payload['band']=np.abs(before[k])<.01
            return ret
        p.mi_opt_step=opt
        original_loss=p.get_train_loss_dict
        def loss(*a,**kw):
            x,z,c=original_loss(*a,**kw)
            require(len(x)==6 and 'mask_loss' not in z and len(self.buf)==6,'loss or batch')
            require(all(int(r['index'])==t['image_idx'] for t,r in zip(self.buf,x)),'image_index')
            for k in ('rgb','mask'):self.payload[k]=np.stack([arr(t[k]) for t in x])
            self.log['view_loss']=float(z['view_loss'].detach().cpu().reshape(-1)[0])
            return x,z,c
        p.get_train_loss_dict=loss
    def attach(self,batch,meta):
        require('mask' not in batch and meta['stem'] in TRAIN and meta['image_idx']==meta['batch_image_idx'],'batch')
        self.buf.append(dict(meta,image=as_sig(batch['image'].detach().cpu().numpy())))
        return batch
    def step(self,step,losses):
        require(step==2000 and len(self.log['render'])==6 and self.count==1,'one step only')
        require(self.log['effective']==[token(snapshot(e)) for e in self.emit],'proposal drift')
        require(all(np.isfinite(v).all() for v in self.payload.values()),'nonfinite values')
        q=self.qc
        cnt=np.array([int(q.dir_calls),int(q.dir_backward_calls)])-self.log['render_counter_start']
        require(cnt.min()>0,'missing GS direction forward or VJP')
        self.log.update(gs_counts=cnt.tolist(),batch=self.buf,builds=self.count,step=step)
        np.savez(self.path/'arrays.npz',**self.payload)

