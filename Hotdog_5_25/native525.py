"""Hotdog evaluation on train cameras only. Use the verified 5.24R streaming digest."""
from pathlib import Path
import time,os,hashlib
from contextlib import nullcontext
import numpy as np
from audit525 import need,read,save,sha,sig,old,sc,rel,OUT,TOKEN,geom as lamp_geometry
from audit523 import OUT as H523
from audit521 import LL,TRAIN,OLD as TRANSFER
from native521 import paths,prepare
from native523 import alternate
from protocol523 import seeds as history_seeds
from groups525 import JOBS,TRAIN_NAMES,EVAL_NAMES,bases,pixels,modes,regroup,check_fit,verify_eval

def worker(repo,work,ph,tag,lockhash):
    s,phase,frames=JOBS[tag]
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
    def tensor_sig(k,chunk=16):
        # Streaming digest over a device tensor. Avoids repeated full-volume
        # host copies (np.asarray of the optimizer SDF retained 64 MiB per call).
        table=mi.traverse(scene)
        z=table[k] if k in table else p.opt[k]
        hh=hashlib.sha256()
        n=int(dr.shape(z)[0])
        for a0 in range(0,n,chunk):
            hh.update(np.ascontiguousarray(np.asarray(z[a0:a0+chunk],dtype='f4')).tobytes())
        return hh.hexdigest()
    old_r=read(repo/old.OUT/'jobs'/f'{s}_U_U.json')
    need(old_r['original']==tensor_sig(ALB) and old_r['sdf']==tensor_sig(SDF) and
         old_r['host_sha']==h['checkpoint'] and old_r['direction']==q.dir_key,'receiver')
    need(old_r['shell_sha']==shell_before,'wrong HU shell')
    need(not any(os.environ.get(k) for k in ['HL_DUMP','HL_AOV_NORMAL','HL_NORMAL_OVERRIDE','HL_NORMAL_CAPTURE']),'external override')
    need(light.SPP_BATCH==64,'64 spp batch required')
    group,centers=lamp_geometry(repo)
    def cpu(x):return x.detach().cpu().numpy().copy()
    need(np.array_equal(cpu(q.near_global),np.arange(4551,4608)) and
         np.max(np.abs(cpu(q.cen_n)-centers))<=1e-6,'geometry-to-basis mapping')
    orig=cpu(q._dir['coef']);xy=cpu(q._dir['axes']);width=float(q._dir['width'])
    need(C.direction_key(orig,xy[:3],xy[3:],width)==q.dir_key,'base direction')
    lock=read(repo/OUT/'gains525.lock.json',lockhash) if phase=='eval' else None
    if lock is not None:need(lock['plan']==ph and lock['groups']==group['groups'],'solution provenance')
    mult=modes(phase,lock)
    variants={k:regroup(orig,group['groups'],v) for k,v in mult.items()}
    keys={k:C.direction_key(t,xy[:3],xy[3:],width) for k,t in variants.items()}
    need(keys['I']==q.dir_key and np.array_equal(variants['I'],orig),'identity')
    nb=dict(pilot=1,fit=2,eval=4)[phase]
    calls=0
    n_batch=0
    def draw(sensor,b0,batches):
        nonlocal n_batch
        acc=np.zeros((512,512,3),float)
        calls0=q.dir_calls
        for k in range(batches):
            im=light.mi_render(p,scene,sensor,b0+k,b0+k+4)
            dr.eval(im);torch.cuda.synchronize()
            x=np.asarray(im,dtype='f4')[...,:3]
            need(x.shape==acc.shape and np.isfinite(x).all(),'image')
            n_batch+=1
            acc+=x/float(batches)
        need(q.dir_calls>calls0,'inactive GS')
        return acc.astype('f4')
    sensor_gen=light.sensor_setup(entry)
    result={};restore=None
    for f in frames:
        tic=time.monotonic()
        i,idx,fn=light.train_frame_index(entry,f)
        need(Path(fn).stem==f,'camera mapping')
        entry['rot'].apply_sdf_scene(scene,idx)
        sensor=sensor_gen(i)
        entry['rot'].apply_mi_sensor(sensor,idx)
        need([int(v) for v in sensor.film().size()]==[512,512] and token(snapshot(env))==TOKEN,'sensor or G')
        y,mask=light.read_train_image_mask(f)
        y=y.astype('f4')
        fg=cv2.erode(mask.astype('u1'),np.ones((7,7),np.uint8))>0
        need(fg.shape==(512,512) and np.isfinite(y).all() and fg.any(),'GT or mask')
        bg=cv2.dilate(mask.astype('u1'),np.ones((7,7),np.uint8))==0
        need(bg.any() and not np.any(fg&bg),'background mask')
        pix=None if phase=='eval' else pixels(f,fg)
        seeds=bases(f,phase)
        order=list(EVAL_NAMES if phase=='eval' else TRAIN_NAMES)
        if phase=='eval':
            shift=frames.index(f)%len(order);order=order[shift:]+order[:shift]
        perf={};gs={};historical=None;images={}
        for name in order:
            ctx=nullcontext(q.dir_key) if name=='I' else alternate(q,C,variants[name])
            with ctx as key:
                need(key==keys[name] and q.dir_key==key,'binding')
                before=q.dir_calls
                torch.cuda.synchronize()
                t=time.monotonic()
                raw=np.stack([draw(sensor,v,nb) for v in seeds])
                perf[name]=(time.monotonic()-t)/2
                gs[name]=int(q.dir_calls-before);calls+=gs[name]
                need(gs[name]>0 and q.dir_key==key and token(snapshot(env))==TOKEN,'calls')
                images[name]=raw if pix is None else raw.reshape(2,-1,3)[:,pix].copy()
            need(q.dir_token()==initial_key and q.dir_key==keys['I'],'direction restore')
        if f==frames[0]:
            before=q.dir_calls
            now=draw(sensor,seeds[0],nb)
            delta=now if pix is None else now.reshape(-1,3)[pix]
            restore=rel(delta,images['I'][0]);calls+=int(q.dir_calls-before)
            need(restore<=1e-5,('replay',restore))
        if phase=='pilot':
            before=q.dir_calls
            archived=read(repo/H523/'rows523.json')['s123'][f]
            full=draw(sensor,history_seeds(f)[0],4);calls+=int(q.dir_calls-before)
            hs=sc.metrics(full[fg][None].astype(float),y[fg].astype(float))
            historical={k:abs(hs[k][0]-archived['foreground']['I'][k][0]) for k in hs}
            need(historical['psnr']<=1e-4 and max(historical[k] for k in ('mae','raw_mse'))<=1e-6,
                 ('5.23R replay',historical))
        if phase=='eval':
            stats=dict(rel=verify_eval(images,lock['T'][0]))
            payload=dict(gt=y,fg=fg,bg=bg,**images)
        else:
            payload=dict(y=y.reshape(-1,3)[pix],pix=pix,blocks=np.stack([images[k] for k in TRAIN_NAMES],1))
            _,_,stats=check_fit(payload['y'],payload['blocks'])
        need(initial_key==q.dir_token() and shell_before==C._tensor_shell_witness(q) and
             tensor_sig(ALB)==old_r['original'] and tensor_sig(SDF)==old_r['sdf'],'restoration')
        fp=w/(f+'.npz')
        need(not fp.exists(),'overwrite')
        np.savez(fp,**payload)
        result[f]=dict(hash=sha(fp),gt=sig(y),fg=sig(fg),bg=sig(bg),n_fg=int(fg.sum()),n_bg=int(bg.sum()),
            pix=None if pix is None else sig(pix),closure=stats,history=historical,
            index=i,idx=idx,draws=seeds,sensor=sig(np.asarray(mi.traverse(sensor)['to_world'].matrix)),
            env=sig(np.asarray(env.world_transform().matrix)),gs=gs,seconds=perf,order=order,wall_s=time.monotonic()-tic)
        print(tag,f,'batches',n_batch,'seconds',round(result[f]['wall_s'],2),flush=True)
    grd=guard.summary()
    need(grd['installed'] and grd['mode']=='train' and not grd['blocked'] and not any(counts.values()),'guard')
    save(repo/OUT/'jobs'/(tag+'.json'),dict(plan=ph,lock=lockhash,job=tag,seed=s,phase=phase,frames=result,
        host=h['checkpoint'],original=old_r['original'],sdf=old_r['sdf'],light=lhash,direction=q.dir_key,
        shell=shell_before,token=token(snapshot(env)),pdf=pdf,build=build,proposal=sha(props),guard=grd,
        groups=group['groups'],keys=keys,neural_calls=sum(counts.values()),counters=counts,
        gs_calls=calls,restore=restore,n_batch64=n_batch))
