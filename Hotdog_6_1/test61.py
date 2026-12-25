"""Portable CPU tests for Hotdog 6.1. All fixtures are synthetic."""
import unittest, tempfile, copy
from pathlib import Path
import numpy as np
import core61 as c
import score61 as s

def demo(seed,arm,pilot=False):
    n=3 if pilot else c.STEPS
    at=[1,2] if pilot else c.AT
    fs=c.FIT[:2] if pilot else c.FIT
    val=c.FIT[:4] if pilot else c.VAL
    z=np.zeros((3,8));a=z.copy();a[0,0]=.01
    term=dict(theta=(a if arm!='F' else z).tolist(),shell='base' if arm=='F' else 'end')
    other=dict(theta=a.tolist(),shell='end')
    names={'C':'CY','R':'R','F':'FX'}[arm]
    design=lambda u,f:dict(meta=dict(frame=f),seeds=list(c.light_seeds(u,f)),closure=[0,0],relative_to_change=[0,0])
    event=[];t=z
    for i,u in enumerate(at):
        p=a if i==len(at)-1 else a/2
        v={'C':p,'R':a,'F':z}[arm]
        shell='mid' if i<len(at)-1 and arm=='C' else term['shell']
        event.append(dict(u=u,prior=t.tolist(),proposal=p.tolist(),applied=v.tolist(),shell=shell,
                          designs=[design(u,f) for f in fs],replay=0,max_gain_delta=.01))
        t=v
    def row(k,b):
        db=dict(C=32,F=31,R=31.8,X=31.7,Y=31.3)[k]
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
        terminal=term,source_terminal=None if arm=='C' else c.hashb(c.encode(other)),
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
        cls.table=s.summarize(cls.jobs)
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
    def test_draws_and_controls(self):
        for pilot in (True,False):
            d={a:demo(5181,a,pilot) for a in c.ARMS}
            for v in d.values():s.valid_job(v)
            s.paired(d)
    def test_false_bindings(self):
        for k,v in [('source_terminal','bad'),('mi_render_key','bad'),('start',{})]:
            j=copy.deepcopy(self.jobs[5181]);j['R'][k]=v
            self.assertRaises(ValueError,s.paired,j)
    def test_validation_leak(self):
        d=demo(5181,'C');d['events'][0]['designs'][0]['meta']['frame']=c.VAL[0]
        self.assertRaises(ValueError,s.valid_job,d)
    def test_frozen_field(self):
        d=demo(5181,'C');d['neural_calls']=1
        self.assertRaises(ValueError,s.valid_job,d)
    def test_direction(self):
        p=self.table['comparisons']['C-F']
        self.assertEqual(p['den_mae']['wins'],32)
        self.assertEqual(p['den_psnr']['delta'],1)
        self.assertEqual(p['den_psnr']['ci'],[1.,1.])
    def test_no_automatic_train(self):
        d=self.table['decision']
        self.assertTrue(all(d['gates'].values()))
        self.assertFalse(any(d[k] for k in ('full_training_allowed','xml_allowed','test_access_allowed','quality_claim','model_selected')))
    def test_control_failure(self):
        p=copy.deepcopy(self.table['comparisons'])
        p['C-R']['den_psnr']['delta']=.08
        self.assertEqual(s.decision(p)['outcome'],'no_schedule_advantage')
        self.assertEqual(s.decision(p,False)['outcome'],'inactive_schedule')
    def test_static_only(self):
        p=copy.deepcopy(self.table['comparisons'])
        p['C-X']['den_psnr']['delta']=0.
        self.assertEqual(s.decision(p)['outcome'],'no_object_advantage')
    def test_write_once(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Path(folder)/'p.json';c.save(f,{'test':1});c.save(f,{'test':1})
            self.assertRaises(ValueError,c.save,f,{'test':2})
if __name__=='__main__':unittest.main(verbosity=2)

