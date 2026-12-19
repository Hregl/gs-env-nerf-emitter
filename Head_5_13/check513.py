"""File locks + CPU derivative checks. Does not run the native backend."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from direction513 import reference

def verify(repo):
    lock=json.loads(Path(__file__).with_name('locked513.json').read_text(encoding='utf8'))
    files=dict(A='head_capacity_55/lights/A.pt',J='head_direction_59/lights/J.npz',
               SF='head_shared_512/lights/SF.pt',SU='head_shared_512/lights/SU.pt')
    for name,path in files.items():
        f=repo/'results'/path
        with f.open('rb') as s:
            h=hashlib.sha256()
            for block in iter(lambda:s.read(1048576),b''):h.update(block)
        if h.hexdigest()!=lock[name]: raise ValueError('hash mismatch '+str(f))
        print(name,'OK',lock[name])
    j=json.loads((repo/'results/head_shared_512/lights512.lock.json').read_text(encoding='utf-8-sig'))
    if j['direction_table']['key']!=lock['J_key']: raise ValueError('J key mismatch')
    print('recompute J key from the actual native loader too')

def checks():
    rng=np.random.default_rng(513)
    n=384
    o=rng.normal(size=(n,3))*.1
    d=rng.normal(size=(n,3))
    d/=np.linalg.norm(d,axis=1,keepdims=True)
    d*=rng.uniform(.4,2.,(n,1))
    c=o[:,None,:]+d[:,None,:]*np.array([.5,1.])[None,:,None]+.1*rng.normal(size=(n,2,3))
    g=rng.normal(size=(n,3))
    near=np.tile([[1,0],[0,1],[0,0],[1,1]],(n//4,1)).astype(bool)
    v=np.ones((n,2),bool);v[::5,1]=False;v[::17]=False
    keep=np.arange(n)%3!=0
    dc=rng.uniform(0,5,(n,2,3))
    coeff=rng.uniform(0,20,(n,2,4,3))
    op=rng.uniform(.2,.85,(n,2));op[10,0]=2.;c[10,0]=o[10]+d[10]
    args=[g,c,np.full((n,2),.035),op,dc,coeff,np.eye(3)[:2],.15,v,near,keep,.99,.03]
    rgb,go,gd=reference(o,d,*args)
    def value(a,b):
        return (g*reference(a,b,*args)[0]).sum(1)
    for i,grad in enumerate([go,gd]):
        fd=np.empty_like(o); eps=1.e-6
        for j in range(3):
            e=eps*np.eye(3)[j]
            a,b=(e,0.) if i==0 else (0.,e)
            fd[:,j]=(value(o+a,d+b)-value(o-a,d-b))/(2*eps)
        rel=np.abs(fd-grad).sum()/np.abs(fd).sum()
        print(('origin','direction')[i],'relative L1',rel)
        if not rel<1e-7:raise ArithmeticError('finite differences')
    np.testing.assert_allclose((gd*d).sum(1),0.,atol=1e-9)
    rgb2,go2,gd2=reference(o,2*d,*args)
    for a,b in [(rgb2,rgb),(go2,go),(gd2*2,gd)]:
        np.testing.assert_allclose(a,b,rtol=1e-11,atol=1e-10)
    # Keep=false on the first near hit must still attenuate the shell behind it.
    idx=12
    if not (v[idx].all() and near[idx,0] and not near[idx,1] and not keep[idx]):raise ValueError('fixture')
    if not np.linalg.norm(go[idx])>1.e-9:raise ValueError('masked attenuation')
    a=list(args);a[5]=np.repeat(dc[:,:,None,:],4,axis=2)
    equal=reference(o,d,*a)
    a[9]=np.zeros_like(near);a[4]=dc*(~near|keep[:,None])[:,:,None]
    for x,y in zip(equal,reference(o,d,*a)):np.testing.assert_allclose(x,y,atol=1e-11)
    if not np.all(rgb[~v[:,0]]==0):raise ArithmeticError('miss')
    print('analytic oracle CPU checks OK')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--repo',type=Path)
    a=p.parse_args()
    checks()
    if a.repo:verify(a.repo)
