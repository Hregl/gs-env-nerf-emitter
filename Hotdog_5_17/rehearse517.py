"""Exercise the 48 job joins in TEMP only. Cross rows here are artificial. No renderer."""
import argparse,contextlib,io,shutil,tempfile
from pathlib import Path
import audit517 as a
import score517 as sc

def rehearse(repo):
    a.audit(repo)
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td)
        a.save(tmp/a.OUT/'plan517.json',{'test':True})
        ph=a.sha(tmp/a.OUT/'plan517.json')
        for s,c,e in sc.jobs():
            u=c[0]=='U'
            src,arm=a.key(s,'HU' if u else 'HR')
            base=Path(src)/'export'/e/(arm+'.json')
            basecred=Path(src)/'relight'/'credentials'/('credentials_'+e+'_'+arm+'.json')
            x=a.read(repo/a.R/base)
            if not (tmp/a.R/base).exists():
                a.save(tmp/a.R/base,x)
            root=sc.jobpath(tmp,s,c,e)
            fp=root/'export'/e/(arm+'.json')
            cp=root/'relight'/'credentials'/('credentials_'+e+'_'+arm+'.json')
            donor=a.source(repo,s,'HR' if u else 'HU',e)['checkpoint_sha256']
            z=dict(seed=s,cell=c,env=e,plan=ph,receiver=x['checkpoint_sha256'],sdf_unchanged=True,albedo_bound=True,
                   restored=True,baseline_albedo='native',map_sha=None,installed='native',sdf='sdf')
            if c[1]!='0':
                mf=tmp/a.OUT/'maps'/('%d_%s.json'%(s,c[0]))
                a.save(mf,dict(plan=ph,host=c[0],seed=s,receiver=z['receiver'],donor=donor,
                               tensor_sha={'U.npy':'U','R.npy':'R'},sdf='sdf',albedo='native'))
                z.update(installed=c[1],donor=donor,material_source=donor if c[0]!=c[1] else z['receiver'],
                         map_sha=a.sha(mf),coverage=[1.]*20,lookup_mae=[0.]*20)
                if c[0]!=c[1]:
                    # Deliberately synthetic contrast (transfer of 80% of the metric difference).
                    ds=a.ordered(a.source(repo,s,'HR' if u else 'HU',e),e)
                    for r,b in zip(a.ordered(x,e),ds):
                        for name in a.MET:
                            r[name]+=.8*(b[name]-r[name])
            a.save(fp,x)
            a.save(cp,a.read(repo/a.R/basecred))
            a.save(root/'done517.json',dict(z,export=a.sha(fp),credential=a.sha(cp)))
        with contextlib.redirect_stdout(io.StringIO()):
            out=sc.score(tmp)
        a.need(out['interpretation']=='material' and out['records']==960,'factorial fixture')
        z=root/'done517.json'
        wrong=a.read(z)
        wrong['installed']='bad'
        z.unlink()
        a.save(z,wrong)
        try:
            sc.one(tmp,s,c,e,ph)
        except ValueError as exc:
            a.need('live volume hash' in str(exc),str(exc))
        else:
            raise ValueError('tampered volume accepted')
    print('Real aggregate audit OK. Synthetic join and wrong-volume rejection OK. No real swap scores generated.')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--repo',type=Path,default=Path('.'))
    rehearse(parser.parse_args().repo.resolve())
