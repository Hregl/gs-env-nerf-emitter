"""Frozen HU, native primal render. No field, optimizer or train calls during evaluation."""
from pathlib import Path
import time,os
from contextlib import contextmanager
import numpy as np
from audit523 import prev,old,OUT,TOKEN,sha,sig,save,read,need,FRAMES
from audit521 import LL,TRAIN,OLD as TRANSFER
from native521 import paths,prepare
from native522 import emission
from protocol523 import JOBS,MODES,seeds,variants,rel,check
@contextmanager
def alternate(q,C,t):
    # set_direction resets forward counters. Account for calls within each intervention.
    original=q._dir;key=q.dir_key;state=q.dir_token()
    xy=original['axes'].detach().cpu().numpy().copy()
    u,v=xy[:3],xy[3:];width=float(original['width'])
    alt=C.direction_key(t,u,v,width)
    try:
        q.set_direction(t,u,v,width,key=alt)
        need(q.dir_key==alt and np.array_equal(q._dir['coef'].detach().cpu().numpy(),t),'alternative binding')
        yield alt
        need(q.dir_key==alt and q._dir['key']==alt,'coefficient key drift')
    finally:
        q._dir=original
        q.dir_key=key
        q._last_dir_token=None
        q._last_dir_cfg=None
        need(q.dir_token()==state,'direction restoration')
@contextmanager
def split(mi,dr,path,stats):
    from integrators.reparam_split_light import ReparamSplitLightIntegrator as Integrator
    before=Integrator.evaluate_light
    need(path in ('C','O'),'route')
    def total(x):
        z=dr.sum(dr.select(x,mi.UInt32(1),mi.UInt32(0)))
        return int(np.asarray(z).reshape(-1)[0])
    def hook(self,scene,var_dict):
        active=mi.Bool(var_dict['active_s'])
        # Dr.Jit arrays do not implement Python ==/!= elementwise; use dr.eq/dr.neq.
        miss=dr.eq(self._strategy,4.0)
        alt=var_dict['valid_ray']<.5
        mis=total(active & dr.neq(miss,alt))
        need(mis==0,('strategy vs foreground',mis))
        stats.append([total(active & miss),total(active & ~miss),mis])
        ret=before(self,scene,var_dict)
        var_dict['rgb']=dr.select(miss if path=='C' else ~miss,var_dict['rgb'],mi.Color3f(0.0))
        return ret
    Integrator.evaluate_light=hook
    try:yield
    finally:Integrator.evaluate_light=before
def old_match(repo,f,raw,y,fg,bg):
    # Compare identical stored pixels. No fitted factors from 5.22 are used.
    errs={}
    for d,tag,v in [(old.OLD,'I',raw['I']),(old.OUT,'near',raw['C']+raw['O'])]:
        folder=Path(read(repo/d/('plan521.json' if d==old.OLD else 'plan522.json'))['work'])
        ref=read(repo/d/'jobs'/'123_U_U.json')['frames'][f]
        file=folder/'jobs'/'123_U_U'/(f+'.npz')
        need(sha(file)==ref['hash'],'old pixels')
        with np.load(file,allow_pickle=False) as z:
            for name,key,sel,gt in [('im_0','pix',fg,'y'),('bg','bg_pix',bg,'bg_y')]:
                idx=z[key]
                need(sel.ravel()[idx].all() and np.array_equal(y.reshape(-1,3)[idx],z[gt]),'mask/target')
                err=rel(v.reshape(2,-1,3)[:,idx],z[name])
                need(err<=1e-5,('5.21/22 replay',tag,name,f,err))
                errs[tag+'_'+name]=err
    return errs
def worker(repo,work,ph,tag):
    s,frames=JOBS[tag]
    g=l='U'
    C=prepare(repo)
    import torch,cv2,drjit as dr,mitsuba as mi
    mi.set_variant('cuda_ad_rgb')
    from nerfstudio.scripts import train as _train
    import hotdog_light516r as light,hotdog_guard516r as guard
    from surface517 import ALB,SDF
    from hook519 import snapshot,install,load_props,dump_props,pdf_test
    from proposal519 import token,quadrature
    from nerfstudio.utils import eval_utils
    from emitters.nerf import NeRFEmitter
    from nerfstudio.models.sdf_nerfacto import SdfNerfactoModel
    from nerfstudio.fields.nerfacto_field import NerfactoField
    meta=read(repo/TRANSFER/'lights516.json',LL)
    cfg,ck,h=paths(repo,s,g)
    w=work/tag
    w.mkdir(exist_ok=False,parents=True)
    lamp=C.LIGHT_DIR/('HU.pt' if l=='U' else 'A0.pt')
    lhash=meta['SU' if l=='U' else 'J']
    need(sha(lamp)==lhash and sha(C.LIGHT_DIR/'J.npz')==meta['direction_file_sha256'],'light changed')
    counts={}
    def forbid(owner,m):
        tag=owner.__name__+'.'+m
        need(hasattr(owner,m),tag)
        counts[tag]=0
        def block(*a,**kw):
            counts[tag]+=1
            raise RuntimeError('unexpected neural call '+tag)
        setattr(owner,m,block)
    for cls,names in [(NeRFEmitter,['eval']),(SdfNerfactoModel,['forward','get_rgb','get_point_lights',
       'get_point_lights_for_camera_ray_bundle']),(NerfactoField,['forward','get_density','get_outputs'])]:
        for name in names:forbid(cls,name)
    geom,_=C.load_geometry_meta()
    base=eval_utils.eval_setup
    def bind(*args,**kw):
        # Override only the external light pointer in the in-memory config. load_analysis_pipeline
        # then compares all live geometry, SH tensors and the J coefficients to the requested lamp.
        p=kw['_config']
        need(Path(p.load_dir).resolve()==ck.parent and p.load_step==2319,'receiver load')
        need(Path(p.pipeline.gs_env_checkpoint).resolve()==Path(meta['light_files']['SU' if g=='U' else 'J']).resolve(),
             'wrong original light')
        p.pipeline.gs_env_checkpoint=str(lamp.resolve())
        return base(*args,**kw)
    eval_utils.eval_setup=bind
    try:
        entry=light.load_analysis_pipeline(cfg,2319,light_path=lamp,direction_path=C.LIGHT_DIR/'J.npz',
            expected_light_sha=lhash,expected_dir_key=meta['direction'],geom_t=geom,guard_mode='train')
    finally:eval_utils.eval_setup=base
    need(sha(entry['ckpt'])==h['checkpoint'] and set(entry['stems'])==set(TRAIN),'receiver or split')
    q=entry['qc'];env=entry['env'];p=entry['pipeline'];scene=entry['scene'];dm=entry['dm']
    need(q._dir is not None and q.keep_all and not env.near_mis and q.dir_key==meta['direction']
         and not list(scene.integrator().adjoint_emitters),'direction binding or adjoints')
    initial_key=q.dir_token()
    shell_before=C._tensor_shell_witness(q)
    need(entry['light_witness']['shell_tensor_sha256']==shell_before,'loaded shell')
    props=w/'proposal.npz'
    a,build=quadrature(q,env.gs_cfg,float(env.gs_scale))
    dump_props(props,[a])
    need(token(a)==TOKEN,'harness must match G')
    install(env,a)
    pdf=pdf_test(env,a)
    def array(k):
        table=mi.traverse(scene)
        z=table[k] if k in table else p.opt[k]
        return np.asarray(z,dtype='f4').copy()
    # The row-constant control uses actual A0 DC emission, equal to HU on all 57 rows.
    coeff=q._dir['coef'].detach().cpu().numpy().copy()
    dc=q.e_n.detach().cpu().numpy().copy()
    vs=variants(coeff,dc)
    old_r=read(repo/old.OUT/'jobs'/f'{s}_U_U.json')
    need(old_r['original']==sig(array(ALB)) and old_r['sdf']==sig(array(SDF)) and
         old_r['host_sha']==h['checkpoint'] and old_r['direction']==q.dir_key,'receiver')
    need(old_r['shell_sha']==shell_before,'wrong HU shell')
    need(not any(os.environ.get(k) for k in ['HL_DUMP','HL_AOV_NORMAL','HL_NORMAL_OVERRIDE','HL_NORMAL_CAPTURE']),'external override')
    def draw(sensor,b0):
        acc=np.zeros((512,512,3),float)
        for off in range(4):
            im=light.mi_render(p,scene,sensor,b0+off,b0+off+4)
            dr.eval(im);torch.cuda.synchronize()
            x=np.asarray(im,dtype='f4')[...,:3]
            need(x.shape==acc.shape and np.isfinite(x).all(),'shape/NaN')
            acc+=x*.25
        return acc.astype('f4')
    sensor_gen=light.sensor_setup(entry)
    result={};calls=0;keys={};restore=None
    for f in frames:
        t=time.monotonic()
        i,idx,fn=light.train_frame_index(entry,f)
        need(Path(fn).stem==f,'mapped frame')
        entry['rot'].apply_sdf_scene(scene,idx)
        sensor=sensor_gen(i);entry['rot'].apply_mi_sensor(sensor,idx)
        need([int(v) for v in sensor.film().size()]==[512,512],'sensor')
        need(token(snapshot(env))==TOKEN,'rotated proposal')
        y,mask=light.read_train_image_mask(f)
        y=y.astype('f4');kernel=np.ones((7,7),np.uint8)
        fg=cv2.erode(mask.astype('u1'),kernel)>0
        bg=cv2.dilate(mask.astype('u1'),kernel)==0
        aimg={};modes={};routes={}
        def take(name):
            b=q.dir_calls
            aimg[name]=np.stack([draw(sensor,base_seed) for base_seed in seeds(f)])
            modes[name]=int(q.dir_calls-b)
            need(modes[name]>0 and token(snapshot(env))==TOKEN,'GS not used or proposal changed')
        for mode in MODES:
            if mode=='I':
                take(mode)
            elif mode in ('C','O'):
                counts_batch=[]
                with emission(q,(0.,0.,0.)),split(mi,dr,mode,counts_batch):
                    take(mode)
                need(len(counts_batch)==8,'route batches')
                routes[mode]=counts_batch
            else:
                with alternate(q,C,vs[mode]) as kk:
                    keys.setdefault(mode,kk)
                    need(keys[mode]==kk,'changed key')
                    take(mode)
            need(initial_key==q.dir_token() and shell_before==C._tensor_shell_witness(q),'light restoration')
        need(routes['C']==routes['O'] and min(np.sum(routes['C'],axis=0)[:2])>0,'route counts')
        calls+=sum(modes.values())
        checkv=check({k:v.reshape(2,-1,3).astype(float) for k,v in aimg.items()},fg.ravel(),bg.ravel())
        er=old_match(repo,f,aimg,y,fg,bg) if f in FRAMES else {}
        if f==frames[0]:
            start=q.dir_calls
            restore=rel(draw(sensor,seeds(f)[0]),aimg['I'][0])
            need(restore<=1e-5 and q.dir_calls>start,'restore replay')
            calls+=int(q.dir_calls-start)
        need(sig(array(ALB))==old_r['original'] and sig(array(SDF))==old_r['sdf'],'receiver mutated')
        file=w/(f+'.npz')
        need(not file.exists(),'no overwrite')
        np.savez(file,gt=y,fg=fg,bg=bg,**aimg)
        result[f]=dict(hash=sha(file),gt=sig(y),fg=sig(fg),bg=sig(bg),modes=modes,closure=checkv,
            routes=routes['C'],index=i,idx=idx,seeds=seeds(f),old_match=er,
            sensor=sig(np.asarray(mi.traverse(sensor)['to_world'].matrix)),
            env=sig(np.asarray(env.world_transform().matrix)),wall_s=time.monotonic()-t)
        print(tag,f,checkv,round(result[f]['wall_s'],2),flush=True)
    grd=guard.summary()
    need(grd['installed'] and grd['mode']=='train' and not grd['blocked'] and not any(counts.values()),'guard')
    need(len(set(keys.values())|{q.dir_key})==4,'degenerate intervention')
    save(repo/OUT/'jobs'/(tag+'.json'),dict(plan=ph,job=tag,seed=s,frames=result,host=h['checkpoint'],
        original=old_r['original'],sdf=old_r['sdf'],light=lhash,direction=q.dir_key,shell=shell_before,
        variants=keys,token=token(snapshot(env)),pdf=pdf,build=build,proposal=sha(props),
        guard=grd,neural_calls=sum(counts.values()),counters=counts,gs_calls=calls,restore=restore,
        n_renders=len(frames)*12+1))
