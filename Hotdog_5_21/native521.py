"""Actual training cameras only. One process per seed, receiver geometry, light."""
from pathlib import Path
import sys, os, time
import numpy as np
from audit521 import OLD,OUT,SEEDS,TEST,TRAIN,CAL,FRAMES,LL,EPL,TOKEN,read,save,need,sig,sha
from score521 import pick,MATS,GEO
def root(repo,s,g):
    return repo/'third_party/nerf-emitter-main/outputs/synthetic/hotdog_transfer_516r/gs'/f's{s}'/('SU' if g=='U' else 'J')/'sdf-nerfacto/v1'
def paths(repo,s,g):
    b=root(repo,s,g)
    h=read(repo/OLD/'endpoints516.json',EPL)['seeds'][str(s)]['locks']['SU' if g=='U' else 'J']
    ck=b/'nerfstudio_models/step-000002319.ckpt'
    cfg=b/'config.yml'
    need(sha(ck)==h['checkpoint'] and sha(cfg)==h['config'],('endpoint',s,g))
    return cfg,ck,h
def prepare(repo):
    for name in ('experiments','Hotdog_5_17','Hotdog_5_19'):
        sys.path.insert(0,str(repo/name))
    import hotdog_common516r as C
    need(C.ROOT.resolve()==repo and C.TRAIN==TRAIN and set(C.TEST)==TEST and list(C.CALIB)==CAL,'root/split')
    C.setup_runtime()
    return C
def make_maps(repo,work,ph,s):
    C=prepare(repo)
    from surface517 import SDF,ALB,prepare as project
    import torch
    endpoints={}
    for g in GEO:
        _,ck,h=paths(repo,s,g)
        state=torch.load(str(ck),weights_only=False,map_location='cpu')
        need(int(state['step'])==2319,'step')
        def array(k):return state['pipeline'][k].detach().cpu().numpy().astype('f4',copy=True)
        sdf=array(SDF)
        if sdf.ndim==4 and sdf.shape[-1]==1:sdf=sdf[...,0]
        endpoints[g]=(sdf,array(ALB),h['checkpoint'])
        del state
    for g,d in [('J','U'),('U','J')]:
        a,A,hh=endpoints[g];b,B,dh=endpoints[d]
        own,other,valid,summary=project(a,b,A,B)
        need(own.shape==other.shape==A.shape and all(np.isfinite(k).all() for k in (own,other)),'map')
        folder=work/'maps'/f'{s}_{g}'
        folder.mkdir(exist_ok=False,parents=True)
        hashes={}
        for name,x in {g:own,d:other,'valid':valid}.items():
            f=folder/(name+'.npy')
            np.save(f,x,allow_pickle=False)
            hashes[name]=sha(f)
        save(repo/OUT/'maps'/f'{s}_{g}.json',dict(plan=ph,receiver=hh,donor=dh,hashes=hashes,
             sdf=sig(a),albedo=sig(A),stats=summary,seed=s,geometry=g))
def render_seeds(f):
    # Pairs share random numbers within a draw. No overlap between frames and draws.
    return [521000+int(f)*32+i for i in (0,16)]
def probe(pipe,mi,sensor,valid,vol):
    from surface517 import sample
    y,x=np.mgrid[2:512:4,2:512:4]
    uv=mi.Point2f(((x.ravel()+.5)/512).astype('f4'),((y.ravel()+.5)/512).astype('f4'))
    ray,_=sensor.sample_ray(mi.Float(0),mi.Float(.5),uv,mi.Point2f(.5,.5),mi.Bool(True))
    obj=pipe.sdf_object
    pi=obj.ray_intersect_preliminary(ray,active=mi.Bool(True))
    t=np.asarray(pi.t).reshape(-1);hit=np.isfinite(t)&(t>0)
    need(hit.sum()>0,'no SDF hits')
    si=obj.compute_surface_interaction(ray,pi.t)
    def vec(v):return np.stack([np.asarray(v[i]).reshape(-1) for i in range(3)],axis=1)[hit]
    p=vec(si.p)
    need(np.isfinite(p).all() and p.min()>=0 and p.max()<=1,'SDF convention')
    tex=mi.load_dict({'type':'volume','volume':{'type':'gridvolume','data':mi.TensorXf(vol)}})
    bsdf=mi.load_dict({'type':'diffuse','reflectance':tex})
    look=float(np.abs(sample(vol,p)-vec(bsdf.eval_diffuse_reflectance(si))).mean())
    return float(np.clip(sample(valid,p).mean(),0,1)),look
def worker(repo,work,ph,s,g,l,pilot=False):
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
    meta=read(repo/OLD/'lights516.json',LL)
    cfg,ck,h=paths(repo,s,g)
    lane='pilot' if pilot else 'jobs'
    k=f'{s}_{g}_{l}'
    w=work/lane/k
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
    props=work/lane/f'{s}_{g}_G.npz'
    if l=='U':
        a,build=quadrature(q,env.gs_cfg,float(env.gs_scale))
        need(not props.exists(),'proposal reuse')
        dump_props(props,[a])
    else:
        build=None
        a=load_props(props,1)[0]
    need(token(a)==TOKEN,'harness must match G')
    install(env,a)
    pdf=pdf_test(env,a)
    def array(k):
        table=mi.traverse(scene)
        z=table[k] if k in table else p.opt[k]
        return np.asarray(z,dtype='f4').copy()
    folder=work/'maps'/f'{s}_{g}'
    mf=repo/OUT/'maps'/f'{s}_{g}.json';m=read(mf)
    need(m['plan']==ph and m['receiver']==h['checkpoint'] and m['geometry']==g,'map provenance')
    def load(n):
        f=folder/(n+'.npy')
        need(sha(f)==m['hashes'][n],'map hash')
        return np.load(f,allow_pickle=False)
    vals={'0':array(ALB),'J':load('J'),'U':load('U')}
    valid=load('valid')
    installed={k:sig(v) for k,v in vals.items()}
    need(m['albedo']==installed['0'] and m['sdf']==sig(array(SDF)),'receiver tensors')
    def put(k):
        table=mi.traverse(scene)
        table[ALB]=mi.TensorXf(vals[k])
        table.update()
        need(sig(array(ALB))==installed[k] and sig(array(SDF))==m['sdf'],'wrong live binding')
    def draw(sensor,b0):
        out=np.zeros((512,512,3),float)
        for b in range(4):
            v=light.mi_render(p,scene,sensor,b0+b,b0+4+b)
            dr.eval(v)
            torch.cuda.synchronize()
            z=np.asarray(v,dtype='f4')[...,:3]
            need(z.shape==out.shape and np.isfinite(z).all(),'render shape/NaN')
            out+=z*.25
        return out.astype('f4')
    frames=FRAMES[::4] if pilot else FRAMES
    sensor_gen=light.sensor_setup(entry)
    calls=q.dir_calls
    rec={};n=0;rt=[]
    try:
        for f in frames:
            t=time.monotonic();before=q.dir_calls
            i,idx,fn=light.train_frame_index(entry,f)
            entry['rot'].apply_sdf_scene(scene,idx)
            sensor=sensor_gen(i)
            entry['rot'].apply_mi_sensor(sensor,idx)
            need(token(snapshot(env))==TOKEN,'proposal after rotation')
            img,fg=light.read_train_image_mask(f)
            kernel=np.ones((7,7),np.uint8)
            pix,bg=pick(f,cv2.erode(fg.astype('u1'),kernel)>0,cv2.dilate(fg.astype('u1'),kernel)==0)
            payload=dict(y=img.reshape(-1,3)[pix].astype('f4'),pix=pix,bg_pix=bg,
                         bg_y=img.reshape(-1,3)[bg].astype('f4'))
            cov,look=probe(p,mi,sensor,valid,vals['U' if g=='J' else 'J'])
            seeds=render_seeds(f)
            need(Path(fn).stem==f,'image mapping')
            pair=dict(env=sig(np.asarray(env.world_transform().matrix)),frame=f,index=i,image_index=idx,pix=sig(pix),bg=sig(bg),gt=sig(payload['y']),
                bg_gt=sig(payload['bg_y']),sensor=sig(np.asarray(mi.traverse(sensor)['to_world'].matrix)),
                seeds=seeds,film=[int(x) for x in sensor.film().size()])
            need(pair['film']==[512,512],'sensor size')
            for mat in MATS:
                put(mat)
                seq=[]
                for b0 in seeds:
                    aimg=draw(sensor,b0).reshape(-1,3)
                    seq.append(aimg[pix]);n+=1
                    if mat=='0':
                        if b0==seeds[0]:out_bg=[]
                        out_bg.append(aimg[bg])
                payload['im_'+mat]=np.stack(seq)
                need(sig(array(ALB))==installed[mat],'material drift')
            payload['bg']=np.stack(out_bg)
            put('0')
            if f==frames[0]:
                v=draw(sensor,seeds[0]).reshape(-1,3)[pix].astype(float)
                orig=payload['im_0'][0].astype(float)
                rr=float(np.abs(v-orig).sum()/max(np.abs(orig).sum(),1e-20))
                rt.append(rr);need(rr<=1e-5,('restore replay',rr))
            need(q.dir_calls>before and token(snapshot(env))==TOKEN,'inactive lamp')
            file=w/(f+'.npz')
            np.savez(file,**payload)
            rec[f]=dict(pair=pair,coverage=cov,lookup=look,dir_calls=q.dir_calls-before,hash=sha(file),wall_s=time.monotonic()-t)
            print(k,f,round(cov,5),round(rec[f]['wall_s'],2),flush=True)
    finally:put('0')
    need(initial_key==q.dir_token() and shell_before==C._tensor_shell_witness(q),'light changed')
    grd=guard.summary()
    need(grd['installed'] and grd['mode']=='train' and not grd['blocked'] and not any(counts.values()),'guard')
    save(repo/OUT/lane/(k+'.json'),dict(plan=ph,seed=s,geometry=g,lamp=l,host_sha=h['checkpoint'],light_sha=lhash,
         shell_sha=shell_before,direction=q.dir_key,token=token(snapshot(env)),guard=grd,neural_calls=sum(counts.values()),counters=counts,
         gs_calls=int(q.dir_calls-calls),proposal_sha=sha(props),build=build,pdf=pdf,map_sha=sha(mf),
         original=installed['0'],installed=installed,sdf=m['sdf'],restored=True,frames=rec,n_renders=n,roundtrip=rt))

