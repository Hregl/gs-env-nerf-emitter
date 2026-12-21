"""Fresh native Hotdog reference. Default invocation validates only. No evaluation."""
import argparse,hashlib,os,sys,time
from pathlib import Path
import revision516 as r

def configure(cfg,repo):
    t=repo/r.VENDOR
    p=cfg.pipeline
    dm=p.datamanager
    dp=dm.dataparser
    r.need(cfg.method_name=='sdf-nerfacto' and cfg.experiment_name==r.EXP,'wrong source run')
    r.need((cfg.max_num_iterations,p.takeover_step,p.load_mean_step)==(2320,2000,2319),'budget')
    r.need(p.mi_opt_config_name=='diffuse-12-relativel1-hqq' and dp.load_mask is False,'Hotdog recipe')
    r.need(p.override_trainer_config and not p.no_update_nerf and not p.detach_op,'native updates disabled')
    r.need(getattr(p,'gs_env_checkpoint',None) is None and getattr(p,'env_map_path',None) is None,'wrong light')
    r.need(cfg.machine.num_devices==1 and cfg.machine.num_machines==1 and cfg.machine.machine_rank==0,'single GPU')
    for key in ('load_config','load_dir','load_step','load_checkpoint','override_start_step'):
        r.need(getattr(cfg,key,None) is None,('unexpected resume',key))
    cfg.output_dir=t/'outputs/synthetic/hotdog_transfer_516r/HR'
    cfg.timestamp='v1'
    cfg.data=None
    dm.data=None
    dp.data=t/'data/instant-ngp'/r.CAPTURE
    p.load_voxel_path=t/'scenes/init_voxels/hotdog-diffuse'
    dm.eval_num_images_to_sample_from=0
    dm.eval_num_times_to_repeat_images=0
    root=repo/r.TARGET
    r.need(cfg.get_base_dir().resolve()==root.resolve() and
           cfg.get_checkpoint_dir().resolve()==(root/r.CK).parent.resolve(),'unsafe training paths')
    r.need(root.resolve()!= (repo/r.ORIG).resolve(),'output collision')
    return cfg

def digest(model):
    h=hashlib.sha256()
    n=0
    for k,x in sorted(model.named_parameters()):
        if 'field.' in k and 'proposal' not in k and x.requires_grad:
            y=x.detach().cpu().contiguous()
            h.update((k+str(y.shape)+str(y.dtype)).encode())
            h.update(y.reshape(-1).view(__import__('torch').uint8).numpy().tobytes())
            n+=y.numel()
    r.need(n>0,'no trainable NeRF field parameters')
    return h.hexdigest()

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--repo',type=Path,default=Path('.'))
    a.add_argument('--launch',action='store_true',help='start one real 2320-step run')
    args=a.parse_args()
    repo=args.repo.resolve()
    start=time.perf_counter()
    plan,ph=r.verified(repo)
    vm=repo/r.VENDOR
    run=repo/r.RESULTS
    dest=repo/r.TARGET
    r.need(not dest.exists() and not (run/'hr516r.json').exists(),'HR already exists; no overwrite or repeats')
    for key in list(os.environ):
        if key.startswith(('GS_','PAIR_','SDF_','ALB_','CALIB_','LIGHT_','SHELL_')) or key=='EXTRA_SAVE_STEPS':
            del os.environ[key]
    os.chdir(str(vm))
    sys.path[:0]=list(map(str,[vm,vm/'differentiable-sdf-rendering/python',repo,repo/'experiments',repo/'tools']))
    import torch,yaml,inspect
    import mitsuba as mi
    mi.set_variant('cuda_ad_rgb')
    from nerfstudio.scripts import train
    from head_train513 import install_sealed_guard,SEALED_STEMS
    r.need(Path(train.__file__).resolve()==(vm/'nerfstudio/scripts/train.py').resolve(),'wrong vendor')
    r.need(set(SEALED_STEMS)==set(r.TEST),'incorrect sealed set')
    install_sealed_guard()
    # Only deserialize the exact historical project YAML (python-object tags).
    b=Path(plan['config']).read_bytes()
    r.need(hashlib.sha256(b).hexdigest()==r.CFG,'untrusted YAML')
    cfg=configure(yaml.load(b.decode('utf-8-sig'),Loader=yaml.Loader),repo)
    print('HR config OK, seed',cfg.machine.seed,'target',dest,'launch',args.launch,flush=True)
    if not args.launch:
        return
    r.need(torch.cuda.is_available(),'no CUDA')
    dest.mkdir(parents=True,exist_ok=False)
    cfg.save_config()
    cf=dest/'config.yml'
    ch=r.sha(cf)
    r.save(dest/'started516r.json',dict(plan_sha256=ph,source=r.CFG,config=ch,seed=cfg.machine.seed,utc=r.now()))
    train._set_random_seed(cfg.machine.seed)
    trainer=cfg.setup(local_rank=0,world_size=1)
    r.need(Path(trainer.checkpoint_dir).resolve()==(dest/r.CK).parent.resolve(),'wrong checkpoint dir')
    trainer.setup()
    r.need(trainer._start_step==0,'unexpected resume')
    pipe=trainer.pipeline
    dm=pipe.datamanager
    ids=lambda d:[Path(x).stem for x in d._dataparser_outputs.image_filenames]
    r.need(ids(dm.train_dataset)==r.TRAIN and ids(dm.eval_dataset)==r.TEST,'split')
    r.need(getattr(pipe.config,'gs_env_checkpoint',None) is None and not pipe.config.no_update_nerf,'GS leak')
    tr=trainer.train_iteration
    mi_step=pipe.mi_opt_step
    steps,updates,fields=[],[],{}
    def wrapped_mi(step,*aa,**kk):
        out=mi_step(step,*aa,**kk)
        updates.append(int(step))
        return out
    def wrapped(step,*aa,**kk):
        r.need(len(steps)==step and bool(pipe.takeover_backward(step))==(step>=2000),'step drift')
        out=tr(step,*aa,**kk)
        steps.append(int(step))
        if step in (1999,2319):
            fields[step]=digest(pipe.model)
        return out
    pipe.mi_opt_step=wrapped_mi
    trainer.train_iteration=wrapped
    torch.cuda.synchronize()
    before=time.perf_counter()
    trainer.train()
    torch.cuda.synchronize()
    end=time.perf_counter()
    r.need(steps==list(range(2320)) and updates==list(range(2000,2320)),'missing iterations')
    r.need(fields[1999]!=fields[2319] and r.sha(cf)==ch,'frozen native field or modified config')
    path=dest/r.CK
    # Read only the locally created file in the new, isolated run directory.
    kw={'weights_only':False} if 'weights_only' in inspect.signature(torch.load).parameters else {}
    state=torch.load(str(path),map_location='cpu',**kw)
    r.need(int(state['step'])==2319 and len(state['pipeline'])>0,'bad checkpoint')
    digest_ck=r.sha(path)
    doc=dict(name='HR',fresh=True,plan_sha256=ph,original_config=r.CFG,
             machine_seed=int(cfg.machine.seed),step=2319,pretrain=2000,mi_updates=len(updates),
             native_field_changed=True,field_at_1999=fields[1999],field_at_2319=fields[2319],
             train_s=end-before,process_to_train_end_s=end-start,torch_peak_mib=torch.cuda.max_memory_allocated()/2**20,
             locks={'N':dict(checkpoint=digest_ck,config=ch,light=None,direction=None)},
             checkpoint_path=r.TARGET.as_posix()+'/'+r.CK,utc=r.now())
    r.save(run/'hr516r.json',doc)
    print('HR only',digest_ck,flush=True)
if __name__=='__main__':
    main()
