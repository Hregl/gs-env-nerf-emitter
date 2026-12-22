"""CPU and mock-record tests, without NN inference or GPU imports."""
import argparse,copy,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from audit520 import OLD,OUT,SEEDS,PLAN,TOKEN,read,save,sha,audit,clip_check,local520
from score520 import CAP,LABELS,prior,pair,score,summarize_seed,verify_trace,draw,HERE
from start520 import adapt,Trace,auxiliary
from run520 import sources
def arr():
    a={k:np.array([1.,2.,4.]) for k in CAP if not k.endswith('_band')}
    a['band']=np.array([True,False,True])
    return a
def fixtures(s):
    q={l:read(ROOT/OLD/'jobs'/f's{s}'/(l+'.json'))['result'] for l in ['G0','G1']}
    rows={}
    for l in LABELS:
        v=rows[l]=copy.deepcopy(q['G'+str(draw(l))])
        w=l[0]=='W'
        f='trained' if w else 'random'
        z='zero' if l=='X0' else f
        v.update(label=l,trace=dict(start=2000,denied=[],loaded=1999 if w else None,init_field=f,
                    active_field=z,last_field=z,checkpoint_loader=[w],pipeline_loads=[1999] if w else [],
                    torch_count=[int(w)]*2,unclassified_loads=[],setup_calls={str(i):0 for i in range(10)}),
                 build_G=q['G0']['build_G'],pdf=q['G0']['pdf'],mi_state={},lr={},t={},opt_keys=[],init={},voxel='test')
    return rows,q
class Tests(unittest.TestCase):
    def test_archive(self):
        a=audit(ROOT)
        self.assertEqual(a['jobs'],57)
        self.assertAlmostEqual(a['timers']['G_build']['median'],.22976845)
        self.assertEqual(a['timers']['G_load']['n'],15)
        self.assertAlmostEqual(a['seed']['5182']['ratios']['sdf_valid_band'],.95814616)
    def test_reference(self):
        ref=read(HERE/'reference520.json')
        now=audit(ROOT)
        for seed in ref['seed']:
            self.assertEqual(now['seed'][seed],ref['seed'][seed])
        for k,t in ref['timers'].items():
            for v in t:self.assertAlmostEqual(t[v],now['timers'][k][v])
    def test_sources(self):
        d=sources(ROOT)
        self.assertNotEqual(d['warm'],d['cold'])
    def test_adapter(self):
        for cold in [False,True]:
            _,s=adapt(ROOT,cold)
            self.assertEqual('restore_sidecar(trainer,' in s,not cold)
            self.assertEqual('cfg.override_start_step = 2000' in s,cold)
            self.assertIn('trainer.save_checkpoint = trace520.reject_save',s)
            self.assertIn('raise StopTrain("pilot518")',s)
            self.assertIn('trace520.setup(trainer)',s)
            self.assertIn('hook518.start(trainer.pipeline)',s)
    def test_cold_loader(self):
        a=Trace(Path('.'),'C0',[],[])
        t=NS(config=NS(load_dir=None,load_checkpoint=None,load_step=None),
             _load_checkpoint=lambda:None,_start_step=0)
        def setup():
            t._load_checkpoint();t._start_step=2000
        t.setup=setup
        a.setup(t)
        self.assertEqual(a.log['checkpoint_loader'],[False])
        for f in ['step-000001999.ckpt','sidecar-000001999.pt','other.ckpt']:
            with self.assertRaises(RuntimeError):a.audit_open('open',(f,))
        with self.assertRaises(RuntimeError):a.reject_save()
    def test_warm_loader(self):
        paths=[Path(s).resolve() for s in ('a.ckpt','sidecar.pt')]
        t=Trace(Path('.'),'W0',paths,[])
        self.assertEqual(t.check(paths[0]),0)
        self.assertEqual(t.check(paths[1]),1)
        with self.assertRaises(RuntimeError):t.check('b.ckpt')
        self.assertTrue(auxiliary('lpips_models/alex.pth'))
        self.assertFalse(auxiliary('model/alex.pth'))
    def test_clip(self):
        x=np.arange(30,dtype=float).reshape(6,5)/21-.25
        b=x.clip(-.1,.1)
        self.assertTrue(clip_check(x,b,x)['clip_reproduced'])
        self.assertFalse(clip_check(x,x,x)['clip_reproduced'])
        self.assertAlmostEqual(clip_check(x,b,x)['trace']['sdf_grad_band'],np.var(x,axis=0,ddof=1).sum())
    def test_raw_archive(self):
        with tempfile.TemporaryDirectory() as temp:
            jobs={}
            a=np.arange(18,dtype=float).reshape(6,3)/13-.5
            t=clip_check(a,a.clip(-.1,.1),a)['trace']
            for arm in 'FG':
                for i in range(6):
                    k=arm+str(i)
                    f=Path(temp)/'s1'/k/'arrays.npz'
                    f.parent.mkdir(parents=True)
                    np.savez(f,band=np.ones(3,dtype=bool),sdf_grad=a[i],sdf_valid=a[i].clip(-.1,.1),sdf_update=a[i])
                    jobs[k]=dict(arrays_sha=sha(f))
            q={'variance':{k:{'F':v,'G':v} for k,v in t.items()}}
            self.assertTrue(local520(Path(temp),1,jobs,q)['checked'])
            jobs['F0']['arrays_sha']='x'
            with self.assertRaises(ValueError):local520(Path(temp),1,jobs,q)
    def test_band(self):
        a=arr();b=arr()
        self.assertTrue(pair(a,b)['passed'])
        b['band'][0]=False
        self.assertFalse(pair(a,b)['passed'])
        b=arr();b['sdf_update'][0]+=.02
        self.assertIn('sdf_update_band',pair(a,b)['failures'])
    def test_bad_array(self):
        a=arr();a['mask'][0]=np.nan
        with self.assertRaises(ValueError):pair(a,arr())
    def test_trace(self):
        r,_=fixtures(5181)
        for l,v in r.items():self.assertTrue(verify_trace(v,l,5181,PLAN))
        r['X0']['trace']['active_field']='random'
        with self.assertRaises(ValueError):verify_trace(r['X0'],'X0',5181,PLAN)
        r['C0']['calls']['field_get_density']=1
        with self.assertRaises(ValueError):verify_trace(r['C0'],'C0',5181,PLAN)
        r['C1']['trace']['torch_count']=[0,1]
        with self.assertRaises(ValueError):verify_trace(r['C1'],'C1',5181,PLAN)
    def test_failed_conditions(self):
        rows,q=fixtures(5181)
        for l,reason in [('Wrep','inconclusive_repeat'),('X0','field_sensitive'),('C1','cold_mismatch')]:
            a={k:arr() for k in LABELS}
            a[l]['rgb'][1]+=1
            self.assertEqual(summarize_seed(5181,rows,a,q)['verdict'],reason)
        rows['C0']['lr']={'rho':.2}
        self.assertEqual(summarize_seed(5181,rows,{k:arr() for k in LABELS},q)['verdict'],'review_inputs')
    def test_replay_mock(self):
        prior(ROOT)
        from hook519 import dump_props
        from proposal519 import token,fit,sphere
        from unittest.mock import patch
        p=fit(sphere(240),np.full(240,.095),np.arange(240)+1.,.3333)
        with tempfile.TemporaryDirectory() as td:
            repo=Path(td);work=repo/'work'
            for s in SEEDS:
                rows,q=fixtures(s)
                for l,r in q.items():save(repo/OLD/'jobs'/f's{s}'/(l+'.json'),dict(result=r))
                for l,r in rows.items():
                    d=work/f's{s}'/l/'G0';d.mkdir(parents=True)
                    log=d/'logs'/f's{s}_SU';log.mkdir(parents=True)
                    save(log/'train_SU_start.json',{})
                    save(log/'steps.jsonl',{})
                    np.savez(d/'arrays.npz',**arr())
                    dump_props(d/'proposal.npz',[p])
                    trace=work/f'{s}_{l}.log';trace.write_bytes(b'test')
                    r.update(start_sha=sha(log/'train_SU_start.json'),steps_sha=sha(log/'steps.jsonl'),
                             arrays_sha=sha(d/'arrays.npz'),proposal_sha=sha(d/'proposal.npz'))
                    save(d/'done.json',r)
                    save(repo/OUT/'jobs'/f's{s}'/(l+'.json'),dict(result=r,wall_s=30.,stdout_sha=sha(trace)))
            with patch('score520.prior',return_value=None),patch('proposal519.token',return_value=TOKEN):
                self.assertTrue(score(repo,(5181,),work,PLAN)['pilot_ok'])
                r=score(repo,SEEDS,work,PLAN)
                self.assertTrue(r['first_step_supported'])
                self.assertFalse(r['full_training_allowed'])
                self.assertEqual(r['jobs'],18)
                trace.write_bytes(b'changed')
                with self.assertRaises(ValueError):score(repo,SEEDS,work,PLAN)
    def test_save_immutable(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'dummy.json';save(f,{'a':1})
            with self.assertRaises(ValueError):save(f,{'a':2})
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--repo',type=Path,default=Path('.'))
    ROOT=p.parse_args().repo.resolve()
    unittest.main(argv=['test520'],verbosity=2)
