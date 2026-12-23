"""Frozen rendering adapter from Hotdog_5_21/native521.py, revision b92a7c4.
Override decoded shell radiance only after building the unchanged proposal.
Never write legacy maps, configs, files, tensors or original source.
"""
from audit522 import OLD,OUT,PH,need,read,save,sha,sig,FRAMES,SEEDS,prev,TOKEN
from native521 import paths,prepare,probe,render_seeds,pick,MATS
from audit521 import LL,TRAIN,OLD as TRANSFER
from pathlib import Path
import numpy as np, time
from contextlib import contextmanager
TRIAL=(0.80,1.12,0.90)
@contextmanager
def emission(q,gain):
    import torch
    bf=q.bf
    e,all_e=q.e_s,bf.e
    ids=q.shell_global
    need(e.shape==(4551,3) and all_e.shape==(4608,3) and q.near_min==4551 and
         torch.equal(ids.sort().values,torch.arange(4551,device=ids.device)),'shell layout')
    need(torch.allclose(e,all_e[ids],rtol=1e-11,atol=1e-12),'decoded fallback mismatch')
    factor=torch.as_tensor(gain,device=e.device,dtype=e.dtype)
    need(factor.shape==(3,) and torch.isfinite(factor).all().item() and factor.min().item()>=0,'gain')
    old=q.dir_token()
    scaled=(e*factor).contiguous()
    table=all_e.clone()
    table[ids]=scaled
    need(torch.equal(table[4551:],all_e[4551:]),'local modified')
    try:
        q.e_s=scaled
        bf.e=table
        live=q.dir_token()
        need(live!=old and torch.equal(q.bf.e[ids],q.e_s),'shell switch')
        yield
        need(q.dir_token()==live and bf.e is table,'mutated binding')
    finally:
        q.e_s=e
        bf.e=all_e
        need(old==q.dir_token() and bf.e is all_e,'binding restoration')
def worker(repo,work,ph,s,g,l,pilot=False):
    oldwork=Path(read(repo/OLD/"plan521.json",PH)["work"])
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
    props=work/lane/f'{s}_{g}_G.npz' if l=='U' else work/lane/f'{s}_{g}_J_G.npz'
    if l=='U':
        a,build=quadrature(q,env.gs_cfg,float(env.gs_scale))
        need(not props.exists(),'proposal reuse')
        dump_props(props,[a])
    else:
        build=None
        need(pilot and not props.exists(),'J pilot requires isolated proposal')
        origin=oldwork/'jobs'/f'{s}_{g}_G.npz'
        need(sha(origin)==read(repo/OLD/'jobs'/f'{s}_{g}_J.json')['proposal_sha'],'old G')
        a=load_props(origin,1)[0]
        dump_props(props,[a])
    need(token(a)==TOKEN,'harness must match G')
    install(env,a)
    pdf=pdf_test(env,a)
    def array(k):
        table=mi.traverse(scene)
        z=table[k] if k in table else p.opt[k]
        return np.asarray(z,dtype='f4').copy()
    folder=oldwork/'maps'/f'{s}_{g}'
    mf=repo/OLD/'maps'/f'{s}_{g}.json';m=read(mf)
    need(m['plan']==PH and m['receiver']==h['checkpoint'] and m['geometry']==g,'map provenance')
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
                for label,gain in ([('',(0.,)*3),('check_',TRIAL)] if pilot else [('',(0.,)*3)]):
                    seq=[];out_bg=[]
                    with emission(q,gain):
                        live_start=q.dir_calls
                        for b0 in seeds:
                            aimg=draw(sensor,b0).reshape(-1,3)
                            seq.append(aimg[pix]);n+=1
                            if mat=='0':out_bg.append(aimg[bg])
                        need(q.dir_calls>live_start,'inactive intervention')
                    payload[label+'im_'+mat]=np.stack(seq)
                    if mat=='0':payload[label+'bg']=np.stack(out_bg)
                need(sig(array(ALB))==installed[mat],'material drift')
            put('0')
            if f==frames[0]:
                v=draw(sensor,seeds[0]).reshape(-1,3).astype(float)
                origin=oldwork/'jobs'/k/(f+'.npz')
                need(sha(origin)==read(repo/OLD/'jobs'/(k+'.json'))['frames'][f]['hash'],'source hash')
                with np.load(origin,allow_pickle=False) as old:
                    for name,idxs in [('im_0',pix),('bg',bg)]:
                        ref=old[name][0].astype(float)
                        rr=float(np.abs(v[idxs]-ref).sum()/max(np.abs(ref).sum(),1e-20))
                        rt.append(rr);need(rr<=1e-5,('restore replay',name,rr))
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
         intervention='zero_shell',trial=TRIAL if pilot else None,shell_sha=shell_before,direction=q.dir_key,token=token(snapshot(env)),guard=grd,neural_calls=sum(counts.values()),counters=counts,
         gs_calls=int(q.dir_calls-calls),proposal_sha=sha(props),build=build,pdf=pdf,map_sha=sha(mf),
         original=installed['0'],installed=installed,sdf=m['sdf'],restored=True,frames=rec,n_renders=n,roundtrip=rt))

