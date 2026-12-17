"""Isolated, opt-in JClear forward experiment for Head @ 1fe115f.
No training. A separate compiled module and a scoped override for ONE ShellCuda object.
The deployed files and default extension are never overwritten. Validate on local GPU.
"""
from contextlib import contextmanager
from pathlib import Path
import hashlib, os, sys
import numpy as np

SOURCE_SHA='f805f4770f32a1df80896738710f3bcba315b33abd1e7123b69f640da203ac61'

def kernel_text(repo):
    s=(Path(repo)/'gs_env/csrc/shell_query_kernel.cu').read_text(encoding='utf-8')
    if hashlib.sha256(s.encode()).hexdigest()!=SOURCE_SHA:
        raise ValueError('unexpected original .cu file; review against 1fe115f')
    lo=s.index('__global__ void shell_fwd_dir(')
    hi=s.index('std::vector<torch::Tensor> shell_forward_dir(',lo)
    a='for (int j = 0; j < n_near; ++j) {'
    b='for (int j = 0; keep && j < n_near; ++j) {'
    body=s[lo:hi]
    if body.count(a)!=1 or 'const unsigned char keep =' not in body:raise ValueError('kernel context')
    return s[:lo]+body.replace(a,b)+s[hi:]

def build(repo,local_dir):
    from torch.utils.cpp_extension import load
    txt=kernel_text(repo)
    name='shell_clear511_'+hashlib.sha256(txt.encode()).hexdigest()[:12]
    path=Path(local_dir).resolve()/name
    path.mkdir(parents=True,exist_ok=True)
    cu=path/(name+'.cu')
    if not cu.exists() or cu.read_text(encoding='utf-8')!=txt:cu.write_bytes(txt.encode())
    if os.name=='nt':
        scripts=str(Path(sys.prefix)/'Scripts')
        if scripts not in os.environ.get('PATH','').split(os.pathsep):
            os.environ['PATH']=os.environ.get('PATH','')+os.pathsep+scripts
    flags=['-O3']+([os.environ['GS_SHELL_CFLAGS']] if os.environ.get('GS_SHELL_CFLAGS') else [])
    return load(name=name,sources=[str(cu)],build_directory=str(path),extra_cuda_cflags=flags,verbose=False)

def _fix_fallback(qc,original,fb,o,d,ids,valid,L,cfg):
    # Preserve the original fallback on kept rays, including its tie convention.
    import torch
    ids,valid,L=original(fb,o,d,ids,valid,L,cfg)
    take=fb.nonzero(as_tuple=True)[0]
    choose=take[~qc._keep(o[take],d[take])]
    shell=qc.shell_global
    bf=qc.bf
    for sel in choose.split(256):
        if sel.numel()==0:continue
        oo,dd=o[sel],d[sel]
        t,v=bf._hit(oo,dd,bf.centers[shell][None],bf.sigma2[shell][None],bf.support2[shell][None])
        t=torch.where(v,t,torch.full_like(t,float('inf')))
        loc=t.argsort(dim=1,stable=True)[:,:2]
        ok=v.gather(1,loc)
        selids=shell[loc]
        out=qc._compose_dir(oo,dd,selids,ok,torch.zeros(len(sel),device=o.device,dtype=torch.bool),
                            torch.zeros_like(ok),cfg)
        ids[sel]=torch.where(ok,selids,torch.zeros_like(selids)).to(ids.dtype)
        valid[sel]=ok.to(valid.dtype)
        L[sel]=out.to(L.dtype)
    return ids,valid,L

@contextmanager
def jclear(qc,compiled,expected_J_key):
    """Single process, no concurrent queries. Enter AFTER install_dir(J)."""
    if qc._dir is None or not expected_J_key or qc.dir_key!=expected_J_key:raise ValueError('J binding')
    if not np.array_equal(qc.near_global.detach().cpu().numpy(),np.arange(4605,4618)):
        raise ValueError('Head row layout')
    old_mod=qc._ensure()
    if compiled is old_mod or getattr(qc,'_active511',False):raise ValueError('wrong module or nested state')
    n=qc.dir_calls
    old=qc._fallback
    had='_fallback' in vars(qc)
    qc._active511=True
    try:
        qc.mod=compiled
        qc._fallback=lambda *args:_fix_fallback(qc,old,*args)
        yield qc
        if qc.dir_calls<=n or qc.dir_key!=expected_J_key or qc.mod is not compiled:
            raise RuntimeError('JClear not used or binding changed')
    finally:
        qc.mod=old_mod
        if had:qc._fallback=old
        else:del qc._fallback
        del qc._active511
