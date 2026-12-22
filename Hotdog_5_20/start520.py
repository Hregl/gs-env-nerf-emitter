"""In-memory adapter. Isolated process only. Cold path never receives warm tensors."""
from pathlib import Path
import hashlib,sys,os,time,functools
import numpy as np
from audit520 import need,save,digest,OLD,PLAN,read
from score520 import prior
def cut(src,a,b,new):
    need(src.count(a)==src.count(b)==1 and src.index(a)<src.index(b),'adapter boundary')
    return src[:src.index(a)]+new+src[src.index(b):]
def adapt(repo,cold):
    old=prior(repo)
    f,s=old.adapter(repo)
    need(digest(s.encode())==read(repo/OLD/'plan519.json',PLAN)['source']['adapter'],'old adapter')
    one=old.previous(repo).one
    if cold:
        s=one(s,'    cfg.override_start_step = None','    cfg.override_start_step = 2000')
        s=cut(s,'    # ---- checkpoint source','    # ---- deterministic setup',
              '    load_dir = None\n    load_step = None\n')
        s=cut(s,'    loaded_step = int(trainer._start_step) - 1','    # ---- verify train/eval split',
              '    loaded_step = None\n    sc_info = None\n')
        s=cut(s,'        "u0_source_checkpoint":','        "sidecar_restored":',
              '        "u0_source_checkpoint": None,\n        "u0_source_checkpoint_sha256": None,\n')
        need('u0_ckpt_dir' not in s and 'restore_sidecar(trainer,' not in s,'warm statements')
    s=one(s,'    cfg.save_config()','    trace520.install(cfg,torch)\n    cfg.save_config()')
    s=one(s,'    trainer.setup()','    trace520.setup(trainer)')
    s=one(s,'    if args.mode=="arm": hook518.start(trainer.pipeline)',
          '    trace520.enter(trainer, loaded_step)\n    hook518.start(trainer.pipeline)')
    s=one(s,'    trainer.save_checkpoint = save_wrapper','    trainer.save_checkpoint = trace520.reject_save')
    s=one(s,'    def once518(step):\n        ti_wrapper(step)',
          '    def once518(step):\n        if step != 2000: raise RuntimeError("not step 2000")\n        ti_wrapper(step)')
    s=one(s,'        if args.mode=="arm": hook518.step(step,res[1])',
          '        hook518.step(step,res[1])\n        trace520.finish(trainer.pipeline)')
    compile(s,str(f),'exec')
    return f,s
def field_hash(field):
    h=hashlib.sha256();n=0
    for name,v in sorted(field.named_parameters()):
        if not v.is_floating_point() or not v.numel():continue
        n+=v.numel()
        h.update(repr((name,tuple(v.shape),str(v.dtype))).encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    need(n,'no floating NerfactoField parameters')
    return dict(count=n,sha=h.hexdigest())
def sig(x):
    a=np.array(x,copy=True)
    need(a.dtype.kind in 'bifuc' and np.isfinite(a).all(),'bad MI initial state')
    return [list(a.shape),str(a.dtype),digest(a.tobytes())]
def mi_state(p):
    from hook519 import KEYS
    d={}
    for name,k in KEYS.items():
        state=getattr(p.opt,'state',{}).get(k)
        v=next(x for x in p.opt_config.variables if x.k==k)
        d[name]=dict(value=sig(p.opt[k]),moments=None if state is None else [sig(a) for a in state],
                     mean=None if getattr(v,'mean',None) is None else sig(v.mean),
                     initial_lr=float(v.initial_lr) if hasattr(v,'initial_lr') and v.initial_lr is not None else None,
                     regularizer=float(v.regularizer_weight) if v.regularizer_weight is not None else None)
    return d
def filekind(file):
    name=Path(str(file)).name.lower()
    if name.endswith('.ckpt'):return 0
    if name.startswith('sidecar') and name.endswith('.pt'):return 1
    return -1
def auxiliary(path):
    p=Path(path)
    name=p.name.lower()
    parts=[k.lower() for k in p.parts]
    if name in ('alex.pth','squeeze.pth','vgg.pth') and ('lpips_models' in parts or 'lpips' in parts):return True
    return name in ('alexnet-owt-7be5be79.pth','alexnet-owt-4df8aa71.pth') and 'checkpoints' in parts
class Trace:
    def __init__(self,path,label,allowed,lights):
        self.path=path
        self.label=label
        self.warm=label.startswith('W')
        self.allowed=allowed
        self.lights=[Path(x).resolve() for x in lights]
        self.log=dict(checkpoint_loader=[],pipeline_loads=[],torch_count=[0,0],
                      setup_calls={},denied=[],opens=[],loads=[],unclassified_loads=[],metrics=[])
    def reject_save(self,*a,**kw):
        raise RuntimeError('disposable 520 cannot save checkpoints')
    def check(self,f):
        t=filekind(f)
        if t>=0:
            ok=self.warm and Path(f).resolve()==self.allowed[t]
            if not ok:
                self.log['denied'].append(str(f))
                raise RuntimeError('unexpected checkpoint/sidecar '+str(f))
        return t
    def audit_open(self,event,args):
        if event=='open' and args and isinstance(args[0],(str,bytes)):
            f=os.fsdecode(args[0])
            if f.lower().endswith(('.ckpt','.pt')):
                if self.check(f)>=0:self.log['opens'].append(Path(f).name)
    def install(self,cfg,torch):
        from nerfstudio.models.sdf_nerfacto import SdfNerfactoModel
        from nerfstudio.fields.nerfacto_field import NerfactoField
        from emitters.nerf import NeRFEmitter
        from nerfstudio.pipelines.mitsuba_sdf import MitsubaSdfPipeline
        need(cfg.load_checkpoint is None and cfg.load_config is None and cfg.load_dir is None
             and cfg.load_step is None and cfg.override_start_step==(None if self.warm else 2000),
             'config')
        self.torch=torch
        original=torch.load
        def monitor(f,*args,**kwargs):
            name=os.fsdecode(f) if isinstance(f,(str,bytes,os.PathLike)) else getattr(f,'name',None)
            if not isinstance(name,(str,bytes,os.PathLike)):
                self.log['unclassified_loads'].append('filelike')
            else:
                path=Path(os.fsdecode(name)).resolve()
                t=self.check(path)
                if t>=0:self.log['torch_count'][t]+=1
                elif auxiliary(path):self.log['metrics'].append(dict(name=path.name,size=path.stat().st_size))
                elif path not in self.lights:self.log['unclassified_loads'].append(path.name)
                self.log['loads'].append(path.name)
            return original(f,*args,**kwargs)
        torch.load=monitor
        # Observe public field entry points before setup, including direct method dispatch.
        def deny(owner,k):
            orig=getattr(owner,k)
            tag=owner.__name__+'.'+k
            self.log['setup_calls'][tag]=0
            @functools.wraps(orig)
            def blocked(*a,**kw):
                self.log['setup_calls'][tag]+=1
                raise RuntimeError('unexpected neural lighting call '+tag)
            setattr(owner,k,blocked)
        for cls,methods in ((SdfNerfactoModel,('get_point_lights_for_camera_ray_bundle','get_point_lights','get_rgb','forward_grad','get_backward_outputs','forward')),
                            (NerfactoField,('forward','get_density','get_outputs')),(NeRFEmitter,('eval',))):
            for method in methods:deny(cls,method)
        orig=MitsubaSdfPipeline.load_pipeline
        def lp(obj,loaded_state,step,*a,**kw):
            self.log['pipeline_loads'].append(int(step))
            need(self.warm and step==1999,'unexpected load_pipeline')
            return orig(obj,loaded_state,step,*a,**kw)
        MitsubaSdfPipeline.load_pipeline=lp
    def setup(self,trainer):
        conf=trainer.config
        loader=trainer._load_checkpoint
        def watch():
            actual=conf.load_dir is not None
            self.log['checkpoint_loader'].append(actual)
            need(actual==self.warm and conf.load_checkpoint is None,'native checkpoint')
            if actual:
                need(conf.load_step==1999 and Path(conf.load_dir).resolve()==self.allowed[0].parent,'warm path')
            else:need(conf.load_step is None,'cold path')
            loader()
            need(int(trainer._start_step)==(2000 if actual else 0),'pre-override step')
        trainer._load_checkpoint=watch
        t=time.monotonic()
        trainer.setup()
        self.log.update(setup_s=time.monotonic()-t,start=int(trainer._start_step))
        need(self.log['start']==2000,'override')
    def enter(self,tr,loaded):
        p=tr.pipeline
        need(p.mi_step(2000)==0 and loaded==(1999 if self.warm else None),'step mapping')
        f=p.model.field
        self.mi=mi_state(p)
        self.log.update(loaded=loaded,init_field=field_hash(f))
        if self.label=='X0':
            # Only private random parameters in this process. Never save the resulting model.
            with self.torch.no_grad():
                for v in f.parameters():
                    if v.is_floating_point():v.zero_()
        self.log.update(active_field=field_hash(f))
        need(self.mi==mi_state(p),'mutation affected MI state')
        save(self.path/'startup520.json',self.log)
    def finish(self,p):
        self.log.update(last_field=field_hash(p.model.field))

