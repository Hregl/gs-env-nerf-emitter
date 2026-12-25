"""Portable CPU tests for Hotdog 6.2. All fixtures are synthetic."""
import unittest, tempfile, copy
from pathlib import Path
import numpy as np
import core62 as c
import score62 as s

def demo(seed,arm,pilot=False):
    n=3 if pilot else c.STEPS
    at=[1,2] if pilot else c.AT
    fs=c.FIT[:2] if pilot else c.FIT
    val=c.FIT[:4] if pilot else c.VAL
    z=np.zeros((3,8));a=z.copy();a[0,0]=.01
    term=dict(theta=(a if arm!='F' else z).tolist(),shell='base' if arm=='F' else 'end')
    term.update(seed=seed,pilot=pilot,plan="example",arm=arm,object_state="demo")
    names={"E":"EY","F":"F"}[arm]
    design=lambda u,f:dict(meta=dict(frame=f),seeds=list(c.light_seeds(u,f)),closure=[0,0],relative_to_change=[0,0])
    event=[];t=z
    for i,u in enumerate(at):
        p=a if i==len(at)-1 else a/2
        v=c.choose(arm,i==0,p,t)
        shell=term['shell']
        event.append(dict(u=u,prior=t.tolist(),proposal=p.tolist(),applied=v.tolist(),shell=shell,
                          designs=[design(u,f) for f in fs],replay=0,max_gain_delta=.01))
        t=v
    def row(k,b):
        db=dict(E=32,F=31,Y=31.3)[k]
        r=dict(psnr=db,mae=.2/db,linear=.003,mse=10**(-db/10),bg=20.)
        return dict(base=b,render_seconds=1.,raw=r,den=r,roundtrip=0)
    rows={f:dict(meta=dict(frame=f,size=512),rows={k:[row(k,b) for b in c.eval_seeds(f)] for k in names}) for f in val}
    return dict(seed=seed,arm=arm,plan='example',pilot=pilot,n=n,seq=c.hashb(c.encode(c.schedule(seed,n))),
        train_view_loss=[1.]*n,start={'init':seed},mi_render_key='same',sampler=c.TOKEN,neural_calls=0,
        guard=dict(mode='train',installed=True,blocked=[]),pdf=dict(sample_pdf_rel=0,min_pdf=.01),vjp=n,
        trace=dict(torch_count=[1,1],pipeline_loads=[1999],last_field='h',active_field='h',denied=[],unclassified_loads=[]),
        checks=dict(shell='base',compositor=0,probe_change=.1),
        updates=[dict(step=u,values={k:dict(gradient=1,update=.1) for k in ('sdf','rho')})
                 for u in sorted({1,n,*at,*[v+1 for v in at]})],
        terminal=term,source_terminal=None,bound_shell=['base']*at[0]+[term['shell']]*(n-at[0]),
        events=event,records=rows,eval_shell={k:'base' if k in 'FY' else 'end' for k in names})
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        g=np.random.default_rng(61)
        cls.e=g.uniform(.01,2,(4551,3))
        cls.B=c.basis(g.normal(size=cls.e.shape),cls.e)
        cls.z=np.zeros((3,8))
        cls.x=g.normal(size=(2,40,3,9))
        cls.y=g.normal(size=(40,3))
        cls.w=g.uniform(.1,1,(40,3))
        cls.jobs={seed:{a:demo(seed,a) for a in c.ARMS} for seed in c.SEEDS}
        cls.f={k:v['F'] for k,v in cls.jobs.items()}
        cls.ea={k:v['E'] for k,v in cls.jobs.items()}
        cls.table=s.conclude('example',cls.f,cls.f,cls.ea)
    def test_split(self):
        self.assertEqual(len(c.POOL),148)
        self.assertTrue(set(c.FIT)<=set(c.POOL))
        self.assertFalse((set(c.TEST)|set(c.VAL))&set(c.POOL))
        self.assertEqual([sum(int(f)//50==g for f in c.FIT) for g in range(4)],[4]*4)
    def test_order(self):
        for seed in c.SEEDS:
            a=c.schedule(seed,c.STEPS)
            self.assertEqual(a[:3],c.schedule(seed,3))
            flat=sum(a,[])
            self.assertEqual(set(flat[:148]),set(c.POOL))
            self.assertTrue(all(len(set(row))==6 for row in a))
    def test_bad_schedule(self):
        self.assertRaises(ValueError,c.schedule,5181,320)
        self.assertRaises(ValueError,c.schedule,42,3)
    def test_disjoint_draws(self):
        v=[b+k for f in c.VAL for b in c.eval_seeds(f) for k in range(8)]
        v.extend(b+k for f in c.FIT for u in c.AT for b in c.light_seeds(u,f) for k in (0,4))
        self.assertEqual(len(set(v)),len(v))
    def test_bounds(self):
        a=c.emission(self.e,self.B,c.probe_mix())
        np.testing.assert_allclose(a.sum(0),self.e.sum(0),rtol=1e-12)
        self.assertLessEqual(np.max(np.abs(a/self.e-1)),.25)
    def test_probe_only(self):
        x=self.z.copy();x[:,0]=c.PROBE
        c.emission(self.e,self.B,x,True)
        self.assertRaises(ValueError,c.emission,self.e,self.B,x)
    def test_bad_input(self):
        self.assertRaises(ValueError,c.basis,self.e,-self.e)
        self.assertRaises(ValueError,c.basis,np.ones_like(self.e),self.e)
        self.assertRaises(ValueError,c.gains,self.B,self.z+np.nan)
    def test_moment(self):
        t=c.probe_mix()
        m=c.moment(self.x,self.y,self.w)
        v=np.c_[t,np.ones(3)]
        a=np.einsum('ci,cij,cj->c',v,m,v)
        err=c.predicted(self.x,t)-self.y
        np.testing.assert_allclose(a,(err[0]*err[1]*self.w).sum(0),atol=1e-11)
        np.testing.assert_allclose(m,c.moment(self.x[::-1],self.y,self.w))
    def test_gradient(self):
        m=c.moment(self.x,self.y,self.w)
        t=c.probe_mix()
        a=2*(m[:,:8,:8]@t[...,None]+m[:,:8,8:]).squeeze(2)
        def f(t):return np.sum((c.predicted(self.x,t)-self.y).prod(0)*self.w)
        for i,j in np.ndindex(t.shape):
            d=self.z.copy();d[i,j]=1e-5
            self.assertAlmostEqual((f(t+d)-f(t-d))/2e-5,a[i,j],places=7)
    def test_ridge(self):
        m=np.repeat(np.eye(9)[None],3,axis=0)
        m[:,8,0]=m[:,0,8]=-.11
        t,r=c.solve(m,self.B,self.z)
        np.testing.assert_allclose(t[:,0],.05)
        self.assertFalse(any(x['scaled'] for x in r))
    def test_indefinite(self):
        m=np.repeat(np.eye(9)[None],3,axis=0);m[:,0,0]=-2
        m[:,8,0]=m[:,0,8]=5
        t,r=c.solve(m,self.B,self.z)
        self.assertTrue(all(x['scaled'] for x in r))
        self.assertAlmostEqual(abs(c.gains(self.B,t)).max(),.125)
        self.assertRaises(ValueError,c.solve,m,self.B,t*5)
    def test_scores(self):
        x=np.zeros((2,3,3));y=x.copy();y[0,0]=1
        f=np.zeros((2,3),bool);f[0]=1
        self.assertAlmostEqual(c.scores(x,y,f,~f)['mse'],1/3)
        self.assertRaises(ValueError,c.scores,x,y,f,f)

    def test_arms(self):
        for pilot in (True,False):
            a,b=demo(5181,'F',pilot),demo(5181,'E',pilot)
            s.valid_job(a);s.valid_job(b);s.paired(a,b)
    def test_ignored_shadow(self):
        x=c.choose('E',True,c.probe_mix()/2,self.z)
        np.testing.assert_array_equal(x,c.probe_mix())
        np.testing.assert_array_equal(c.choose('E',False,-x,x),x)
        np.testing.assert_array_equal(c.choose('F',False,-x,self.z),self.z)
        self.assertRaises(ValueError,c.choose,'F',False,x,x)
        self.assertRaises(ValueError,c.choose,'E',True,x,x)
    def test_reject_late_substitution(self):
        x=demo(5181,'E');x['events'][-1]['applied']=self.z.tolist()
        self.assertRaises(ValueError,s.valid_job,x)
    def test_reject_future(self):
        x=demo(5181,'E');x['source_terminal']='future'
        self.assertRaises(ValueError,s.valid_job,x)
    def test_order_witness(self):
        x=demo(5181,'E');x['bound_shell'][63]='end'
        self.assertRaises(ValueError,s.valid_job,x)
    def test_false_bindings(self):
        for k,v in [('mi_render_key','bad'),('start',{}),('seq','forged')]:
            f,e=demo(5181,'F'),demo(5181,'E');f[k]=v
            self.assertRaises(ValueError,s.paired,f,e)
    def test_validation_leak(self):
        d=demo(5181,'E');d['events'][0]['designs'][0]['meta']['frame']=c.VAL[0]
        self.assertRaises(ValueError,s.valid_job,d)
    def test_no_field(self):
        d=demo(5181,'F');d['neural_calls']=1
        self.assertRaises(ValueError,s.valid_job,d)
    def test_no_automatic_train(self):
        d=self.table['decision']
        self.assertTrue(all(d['gates'].values()))
        self.assertFalse(any(d[k] for k in ('full_training_allowed','xml_allowed','test_access_allowed','quality_claim','model_selected')))
    def test_metric(self):
        q=self.table['comparisons']['E-F0']
        self.assertEqual(q['den_mae']['wins'],32)
        self.assertEqual(q['den_psnr']['ci'],[1,1])
        self.assertEqual(q['den_psnr']['leave_cell_min'],1)
    def test_rotation_concentration(self):
        p=copy.deepcopy(self.table['comparisons']['E-F1'])
        p['den_psnr']['leave_group_min']=-.01
        self.assertFalse(s.quality(p)['no_cell_dependence'])
    def test_fail_repeat(self):
        f=copy.deepcopy(self.f);f[5182]['train_view_loss'][2]=2.
        q=s.conclude('example',self.f,f,{})
        self.assertEqual(q['decision']['outcome'],'stop_repeat_drift')
        self.assertRaises(ValueError,s.conclude,'example',self.f,f,self.ea)
    def test_HU(self):
        e=copy.deepcopy(self.ea)
        for d in e.values():
            for record in d['records'].values():
                for row in record['rows']['Y']:row['den']['psnr']=29.
        self.assertEqual(s.conclude('example',self.f,self.f,e)['decision']['outcome'],'stop_HU_incompatibility')
    def test_no_draw_masking(self):
        import ast
        a=ast.parse(Path(__file__).with_name("native62.py").read_text("utf8"))
        joint=next(t for t in ast.walk(a) if isinstance(t,ast.ClassDef) and t.name=="Joint")
        names={t.name for t in joint.body if isinstance(t,ast.FunctionDef)}
        self.assertNotIn("draw",names)
        self.assertIn("render_batches",names)
    def test_actual_hook_constructor(self):
        import sys,types,unittest.mock as mock
        import run62,native62
        r=Path(__file__).resolve().parent.parent
        run62.setup(r)
        stubs={name:types.ModuleType(name) for name in
            ['torch','mitsuba','cv2','drjit','hotdog_light516r']}
        real_model=native62.make_hook
        with mock.patch.dict(sys.modules,stubs):
            for arm in c.ARMS:
                v=real_model(r,5181,arm,False,"mock")
                self.assertTrue(callable(v.render_batches))
                self.assertEqual(v.draw,0)
                self.assertEqual(len(v.indices(c.TRAIN)),192)
                self.assertEqual(v.at,(64,112,160))
                self.assertTrue(all(callable(getattr(v,k)) for k in
                    ['start','refresh','step','attach','evaluate','camera','state']))
    def test_write_once(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Path(folder)/'p.json';c.save(f,{'test':1});c.save(f,{'test':1})
            self.assertRaises(ValueError,c.save,f,{'test':2})
if __name__=='__main__':unittest.main(verbosity=2)

