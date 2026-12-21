"""One-time local plan + asset hashes. Does not read any test image or mask.
Example: python Hotdog_5_16/plan516.py --repo .
"""
import argparse,datetime,hashlib,json,subprocess,sys
from pathlib import Path
import numpy as np
from audit516 import BASE,CONFIG,HN,TEST,CALIB,ENVS,SEEDS,need,read,match_bytes,old_modules
from score516 import NAME,CAPTURE
def h(p):
    z=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):z.update(b)
    return z.hexdigest()
def setup(repo,config=None,ckpt=None):
    def git(*args):
        return subprocess.check_output(['git']+list(args),cwd=repo,text=True).strip()
    need(git('rev-parse','HEAD')==BASE,'record the plan on the baseline revision')
    sc=old_modules(repo)
    t=repo/'third_party/nerf-emitter-main'
    hn=t/'outputs/synthetic'/NAME/'sdf-nerfacto/v1'
    config=(config or hn/'config.yml').resolve()
    ckpt=(ckpt or hn/'nerfstudio_models/step-000002319.ckpt').resolve()
    need(h(ckpt)==HN,'historical Hotdog checkpoint mismatch')
    _,fmt=match_bytes(config,CONFIG)
    data=t/'data/instant-ngp'
    cap=data/CAPTURE
    train=sorted(set('%04d'%i for i in range(200))-set(TEST))
    need(len(train)==180 and set(CALIB)<=set(train),'frame split')
    # Only filenames/metadata here. The local exporter must separately check dataparser membership.
    for folder,ext in [('images','.exr'),('masks','.png')]:
        need(all((cap/folder/(i+ext)).is_file() for i in train),'missing training data')
    rel={}
    for env in ENVS:
        sources=t/'scenes/emitters'/env
        ep=data/'relight_evaluate'/('hotdog-diffuse_in_'+env)
        texture={'lythwood':'lythwood.exr','ballroom':'ballroom.hdr','cathedral_prerotate':'env.exr'}[env]
        rel[env]={'xml_sha256':h(sources/'scene.xml'),'texture_sha256':h(sources/'textures'/texture),
                  'transforms_sha256':h(ep/'transforms.json')}
    need(len({x['transforms_sha256'] for x in rel.values()})==1,
         'XML camera files differ: verify actual pose/order before claiming camera pairing')
    voxel=t/'scenes/init_voxels/hotdog-diffuse/sdf-data-.vol'
    sources=list(Path(__file__).resolve().parent.glob('*.py'))+[Path(__file__).with_name('RUN_5_16.md')]
    sources+=list((repo/'experiments').glob('*516*.py'))
    return dict(base=BASE,scene=NAME,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        primary='HU-HN relighting macro PSNR',control='HU-HJ',seeds=list(SEEDS),fit_seed=42,
        schedule_sha256={str(s):sc.schedule_hash(s) for s in (42,)+SEEDS},
        capture=CAPTURE,calibration=CALIB,novel=TEST,training=train,novel_render_seeds=[0,1000],
        hn=dict(checkpoint=HN,config=CONFIG,light=None,direction=None),
        hn_config_original_format=fmt,hn_config_actual_sha256=h(config),
        initial_sdf=h(voxel),data=dict(transforms_sha256=h(cap/'transforms.json'),relight=rel),
        sources={str(f.relative_to(repo)):h(f) for f in sorted(set(sources))},
        python=sys.version,numpy=np.__version__,working_tree=git('status','--short'),
        condition='Three fixed object-training seeds, original Hotdog reference, common XMLs; no test selection')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--repo',type=Path,default=Path('.'))
    ap.add_argument('--config',type=Path)
    ap.add_argument('--ckpt',type=Path)
    args=ap.parse_args()
    root=args.repo.resolve()
    plan=setup(root,args.config,args.ckpt)
    path=root/'results/hotdog_transfer_516/plan516.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8',newline='\n') as f:
        json.dump(plan,f,indent=2,ensure_ascii=False)
    print('Locked',path,h(path))

