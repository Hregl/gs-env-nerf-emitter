import os,sys,yaml
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
import mitsuba as mi; mi.set_variant('cuda_ad_rgb')
sys.path[:0]=[r'D:/projPaperNew/tools',r'D:/projPaperNew/experiments']
import head_gs_bounded_shell_eval
from nerfstudio.utils.eval_utils import eval_setup
from pathlib import Path
REPO=r'D:/projPaperNew/third_party/nerf-emitter-main'
CFG={'gs':REPO+'/outputs/synthetic/head_staircase_v2_gs_bounded/sdf-nerfacto/v1/eval_config.yml',
     'nerf':REPO+'/outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/eval_config.yml'}
for h in [sys.argv[1]]:
    c=yaml.load(open(CFG[h],encoding='utf-8'),Loader=yaml.Loader); c.vis='none'
    c.load_dir=Path(CFG[h]).parent/'nerfstudio_models'
    c.pipeline.gs_env_checkpoint=Path(r'D:/projPaperNew/results/head_capacity_55/lights/A.pt')
    _,p,_,step=eval_setup(None,_config=c,test_mode='test')
    e=p.sdf_scene.environment()
    print(h,'step',step,'class',type(e).__name__,'mro',[x.__name__ for x in type(e).__mro__][:5])
    print('  has set_gs',hasattr(e,'set_gs'),'has nerf op',getattr(e,'nerf_emitter_op',None) is not None,
          'has gs_env',getattr(e,'gs_env',None) is not None,'camera_idx',getattr(e,'camera_idx',None),
          'm_scale',getattr(e,'m_scale',None),'skip',getattr(e,'skip_distance',None),'outside',getattr(e,'outside_only',None))
    print('  eval func',e.eval.__func__.__qualname__ if hasattr(e.eval,'__func__') else e.eval)
