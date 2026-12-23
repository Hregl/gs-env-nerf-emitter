"""Only a temporary diffuse material binding. Native HU and fixed G in all arms."""
from pathlib import Path
import time,os,hashlib
import numpy as np
from audit524 import need,read,save,sha,sig,equal,old,previous,sc,rel,OUT,TOKEN
from audit521 import LL,TRAIN,OLD as TRANSFER
from native521 import paths,prepare
from material524 import Grid,K,JOBS,MODES,group,challenge,closure,draws,pixels
from protocol523 import seeds as history_seeds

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
    def array(k):
        table=mi.traverse(scene)
        z=table[k] if k in table else p.opt[k]
        return np.asarray(z,dtype='f4').copy()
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
    rho=array(ALB)
    grid=Grid(rho,array(SDF))
    modes=None
    if phase=='eval':
        lk=read(repo/OUT/'coefficients524.lock.json',lockhash)
        need(lk['plan']==ph,'frozen coefficients')
        modes=lk['solutions'][str(s)]
        equal(grid.desc,read(repo/OUT/'jobs'/('fit'+str(s)+'.json'))['grid'])
    def put(v):
        table=mi.traverse(scene)
        table[ALB]=mi.TensorXf(np.ascontiguousarray(v,dtype='f4'))
        table.update()
        need(tensor_sig(ALB)==sig(v) and tensor_sig(SDF)==old_r['sdf'],'wrong live binding')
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
    start_calls=q.dir_calls
    result={};bindings={};restore=None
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
        pix=pixels(f,fg) if phase!='eval' else np.flatnonzero(fg)
        bases=draws(f,phase)
        bind={};perf={};checkv=None;historical=None
        payload=dict(y=y.reshape(-1,3)[pix],pix=pix)
        def take(name,v):
            put(v)
            bind[name]=sig(v)
            t=time.monotonic()
            a=np.stack([draw(sensor,b,4 if phase=='eval' else 1).reshape(-1,3)[pix] for b in bases])
            perf[name]=(time.monotonic()-t)/2
            need(token(snapshot(env))==TOKEN and tensor_sig(ALB)==bind[name],'proposal or material changed')
            return a
        try:
            ref=take('I',rho)
            if phase=='eval':
                payload['I']=ref
                for name in MODES[1:]:
                    key=name if name=='P' else 'X'+str(group(f))
                    fitted=modes[key]
                    need(f not in fitted['fit_frames'] and (name=='P' or fitted['omit']==group(f)),'holdout')
                    v,desc=grid.candidate(fitted['beta'])
                    need(bindings.setdefault(key,desc)==desc,'per-view change')
                    payload[name]=take(key,v)
            else:
                ims=[ref]+[take(str(j),grid.column(j)) for j in range(K)]
                payload['imgs']=np.stack(ims,axis=1)
                if phase=='pilot' or f in frames[::8]:
                    v,desc=grid.candidate(challenge(grid.mass))
                    payload['probe']=take('probe',v)
                    checkv=closure(payload['y'],payload['imgs'],payload['probe'],grid.mass)
        finally:
            put(rho)
        if f==frames[0]:
            restore=rel(draw(sensor,bases[0],4 if phase=='eval' else 1).reshape(-1,3)[pix],ref[0])
            need(restore<=1e-5,('restore',restore))
        if phase=='pilot':
            archived=read(repo/previous.OUT/'rows523.json')['s123'][f]
            historical=draw(sensor,history_seeds(f)[0],4)
            hs=sc.metrics(historical[fg][None].astype(float),y[fg].astype(float))
            historical={k:abs(hs[k][0]-archived['foreground']['I'][k][0]) for k in hs}
            need(historical['psnr']<=1e-4 and max(historical[k] for k in ('mae','raw_mse'))<=1e-6,
                 ('5.23R replay',historical))
        need(initial_key==q.dir_token() and shell_before==C._tensor_shell_witness(q) and
             tensor_sig(ALB)==old_r['original'] and tensor_sig(SDF)==old_r['sdf'],'restoration')
        fp=w/(f+'.npz')
        need(not fp.exists(),'overwrite')
        np.savez(fp,**payload)
        result[f]=dict(hash=sha(fp),gt=sig(y),fg=sig(fg),n_fg=int(fg.sum()),pix=sig(pix),
            sampled=sig(payload['y']),n=int(len(pix)),binding=bind,closure=checkv,history=historical,
            index=i,idx=idx,draws=bases,sensor=sig(np.asarray(mi.traverse(sensor)['to_world'].matrix)),
            env=sig(np.asarray(env.world_transform().matrix)),seconds=perf,wall_s=time.monotonic()-tic)
        print(tag,f,'batch',n_batch,'seconds',round(result[f]['wall_s'],2),flush=True)
    grd=guard.summary()
    need(grd['installed'] and grd['mode']=='train' and not grd['blocked'] and not any(counts.values()),'guard')
    save(repo/OUT/'jobs'/(tag+'.json'),dict(plan=ph,lock=lockhash,job=tag,seed=s,phase=phase,frames=result,
        host=h['checkpoint'],original=old_r['original'],sdf=old_r['sdf'],light=lhash,direction=q.dir_key,
        shell=shell_before,token=token(snapshot(env)),pdf=pdf,build=build,proposal=sha(props),guard=grd,
        grid=grid.desc,applied=bindings,neural_calls=sum(counts.values()),counters=counts,
        gs_calls=int(q.dir_calls-start_calls),restore=restore,n_batch64=n_batch))
