"""Offline tests on archived JSON and synthetic matrices. No training or dataset images."""
from pathlib import Path
import sys,tempfile,unittest,copy,json
from unittest.mock import patch
import numpy as np
from scipy import sparse
import audit516 as a
import bedroom516 as b
import score516 as s
repo=Path(__file__).resolve().parent.parent
if '--repo' in sys.argv:
    i=sys.argv.index('--repo')
    repo=Path(sys.argv[i+1]).resolve()
    del sys.argv[i:i+2]
class Audit(unittest.TestCase):
    def test_archive(self):
        r,_=a.replay(repo)
        from audit514 import check_equal
        check_equal(a.read(Path(__file__).with_name('reference515.json')),r)
        self.assertEqual(r['paired']['SU-Nold']['lost_all'],['0015','0016'])
        self.assertTrue(all(v[0]>0>v[1] for v in r['paired']['SU-J']['group180_raw_then_official'].values()))
    def test_scene(self):
        r=a.target(repo)
        self.assertAlmostEqual(r['macro_psnr'],31.1489613851)
        self.assertAlmostEqual(r['novel']['psnr'],33.1257570267)
        self.assertFalse(set(a.CALIB)&set(a.TEST))
    def test_crlf(self):
        with tempfile.TemporaryDirectory() as t:
            f=Path(t)/'proof.json'
            f.write_bytes(b'{\n}')
            self.assertEqual(a.match_bytes(f,a.digest(b'{\r\n}'))[1],'CRLF')
            f.write_bytes(b'{\n }')
            with self.assertRaises(ValueError):a.match_bytes(f,a.digest(b'{\r\n}'))
    def test_local_plan_on_synthetic_paths(self):
        import plan516 as p
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            vendor=root/'third_party/nerf-emitter-main'
            data=vendor/'data/instant-ngp'
            def put(path,v=b'synthetic'):
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(v)
            put(root/'Hotdog_5_16/RUN_5_16.md')
            put(root/'Hotdog_5_16/plan516.py')
            for i in sorted(set('%04d'%j for j in range(200))-set(a.TEST)):
                put(data/p.CAPTURE/'images'/(i+'.exr'))
                put(data/p.CAPTURE/'masks'/(i+'.png'))
            put(data/p.CAPTURE/'transforms.json')
            put(vendor/'scenes/init_voxels/hotdog-diffuse/sdf-data-.vol')
            for e,tex in zip(a.ENVS,('lythwood.exr','ballroom.hdr','env.exr')):
                put(vendor/'scenes/emitters'/e/'scene.xml')
                put(vendor/'scenes/emitters'/e/'textures'/tex)
                put(data/'relight_evaluate'/('hotdog-diffuse_in_'+e)/'transforms.json')
            put(root/'config.yml')
            put(root/'model')
            with patch.multiple(p,__file__=str(root/'Hotdog_5_16/plan516.py'),HN=a.digest(b'synthetic'),
                        CONFIG=a.digest(b'synthetic'),old_modules=lambda path:a.old_modules(repo)),patch.object(p.subprocess,'check_output',return_value=a.BASE):
                z=p.setup(root,root/'config.yml',root/'model')
            self.assertEqual(len(z['training']),180)
            self.assertTrue(set(z['training']).isdisjoint(a.TEST))

class Model(unittest.TestCase):
    def test_grid(self):
        h=np.zeros(4608,int)
        h[[4,17,27,29]]=4
        g=b.geometry([[0,.1,.72],[0,-.1,1.2]],h)
        self.assertEqual(g['n_local'],4)
        np.testing.assert_array_equal(g['grid_to_global'][g['global_to_grid']],np.arange(b.N))
        np.testing.assert_allclose(np.linalg.norm(g['centers'][:4604],axis=1),1.5,atol=2e-7)
        np.testing.assert_allclose(g['axes']@g['axes'].T,np.eye(2),atol=1e-12)
    def test_fail_geometry(self):
        with self.assertRaises(ValueError):b.geometry([],np.ones(b.N,int))
        with self.assertRaises(ValueError):b.geometry([[0,0,1]],np.zeros(b.N,int))
    def test_directions(self):
        d=np.random.default_rng(516).normal(size=(500,3))
        axes=np.eye(3)[:2]
        w=b.angular(d,axes)
        self.assertTrue(np.all(w>=0))
        np.testing.assert_allclose(w.sum(1),1,atol=1e-13)
        np.testing.assert_allclose(b.angular(2*d,axes),w)
    def test_bad_id(self):
        with self.assertRaises(ValueError):
            b.weights([[3,3]],np.ones((1,2),bool),[[.9,.4]],0)
    def test_response_closure(self):
        g=np.random.default_rng(516)
        n=1024
        ns=b.N-23
        ids=np.c_[g.integers(0,ns,n),g.integers(ns,b.N,n)]
        ids[::2]=ids[::2,::-1]
        v=np.ones((n,2),bool)
        v[::5,1]=False
        al=g.random((n,2))
        d=g.normal(size=(n,3))
        f=np.eye(3)[:2]
        px=np.arange(n)%67
        T=g.random((n,3))
        z=np.bincount(px)[px]
        args=67,px,ids,v,al,.03,T,z,ns
        x=b.response(*args,'near',d,f)
        y=b.response(*args,'shell')
        E=g.random((ns,3))
        C=g.random((23,4,3))
        target=np.zeros((67,3))
        for i,ind in enumerate(ids):
            t=1.
            for j,k in enumerate(ind):
                if not v[i,j] or t<=.03:continue
                light=E[k] if k<ns else b.angular(d[i:i+1],f)[0]@C[k-ns]
                target[px[i]]+=T[i]*t*al[i,j]*light/(4*z[i])
                t*=1-al[i,j]
        for c in range(3):np.testing.assert_allclose(x[c]@C[:,:,c].ravel()+y[c]@E[:,c],target[:,c],atol=1e-13)
    def test_nested_solver(self):
        g=np.random.default_rng(516)
        e=g.uniform(.2,1.,(5,3))
        X=[sparse.eye(20,format='csr')]*3
        raw=e.repeat(4,0)
        y=raw+np.array([.02,-.02,.02,-.02]*5)[:,None]
        t=b.block(raw,y,X,e,'fg')
        blocks={(f,k,r):t if r=='fg' else None for f in a.CALIB for k in [2001,3001] for r in ['fg','core','ring15']}
        M,Q=b.combine(blocks)
        C,report=b.fit_near(M,Q,e)
        self.assertEqual(C.shape,(5,4,3))
        self.assertLess(np.linalg.norm(C.reshape(20,3)-y),np.linalg.norm(raw-y))
        np.testing.assert_allclose(C.mean((0,1)),e.mean(0),atol=1e-7)
    def test_bad_empirical_integral(self):
        with self.assertRaises(ValueError):
            b.fit_near(np.array([np.eye(9)]*3),np.zeros((3,8)),np.ones((2,3)))
    def test_shell_solver(self):
        resp,fit=b.bind512(repo,4575)
        sh=np.zeros((b.N,1,3),dtype='f4')
        e=np.ones((4575,3),float)
        out=resp.encode_sh(sh,e)
        self.assertTrue(np.array_equal(out[4575:],sh[4575:]))
        op=sparse.eye(20,format='csr')
        v,rep=fit.solve(op,np.full(20,.25),np.full(20,.32),np.full(20,.25),np.arange(20)%4,np.arange(20)//4,'SU')
        self.assertTrue(np.all(v>.25))
        self.assertLess(rep['cost_after'],rep['cost_J'])
class Scoring(unittest.TestCase):
    def test_full_synthetic_export(self):
        # Shapes and metadata plumbing only. HN anchor comparison is separately tested below.
        sc=a.old_modules(repo)
        hist=repo/'results/head_replication_515'
        q=a.read(hist/'endpoints515.json')
        d=a.read(repo/'results/head_generalization_514/plan514.json')['data']
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)
            plan={'base':a.BASE,'scene':s.NAME,'seeds':list(a.SEEDS),'data':d,
                'hn':dict(checkpoint=a.HN,config=a.CONFIG,light=None,direction=None)}
            a.dump(p/'plan516.json',plan)
            assets=dict(n_shell=4557,n_local=51,J='1'*64,SU='2'*64,direction='3'*64,
                        geometry='4'*64,near_tensor='5'*64,fit_seed=42,plan_sha256=sc.sha(p/'plan516.json'))
            a.dump(p/'lights516.json',assets)
            q['lights_sha256']=sc.sha(p/'lights516.json')
            for label in ['Nold']+['s'+str(v) for v in a.SEEDS]:
                for arm in (['Nold'] if label=='Nold' else ['J','SU']):
                    if label=='Nold':
                        lk=plan['hn']
                    else:
                        z=q['seeds'][label[1:]]
                        z.update(updates={'J':320,'SU':320},paired_steps_verified=True)
                        lk=z['locks'][arm]
                        lk.update(light=assets[arm],direction=assets['direction'])
                    for k in sc.MODES:
                        novel=k=='novel'
                        fn=('novel/credentials/credentials_' if novel else 'relight/credentials/credentials_'+k+'_')+arm+'.json'
                        for rel in (fn,'export/'+k+'/'+arm+'.json'):
                            row=a.read(hist/label/rel)
                            row.update(checkpoint_sha256=lk['checkpoint'],source_config_sha256=lk['config'])
                            if rel==fn:
                                row['eval_dataset']['data_root']=s.CAPTURE if novel else 'hotdog-diffuse_in_'+k
                            elif novel:
                                row.update(light_sha256=lk['light'],dir_key=lk['direction'])
                            a.dump(p/('HN' if label=='Nold' else label)/rel,row)
            a.dump(p/'endpoints516.json',q)
            original=a.read(hist/'Nold/export/novel/Nold.json')
            fixture={'per_frame':[x for x in sorted(original['rows'],key=lambda v:v['frame']) if x['seed']==0]}
            def fake(path):
                return fixture if str(path).endswith('/official.json') or Path(path).name=='official.json' else a.read(path)
            with patch.object(s,'replay_anchor',return_value=[]),patch.object(s,'read',side_effect=fake):
                result=s.score(repo,p)
            self.assertEqual(result['records'],700)
            self.assertTrue(result['verdict']['primary_relight'])
            self.assertFalse(result['verdict']['novel_psnr'])
            q['seeds']['123']['locks']['J']['direction']=sc.DKEY
            with self.assertRaises(ValueError):s.validate_locks(plan,assets,q,sc)
    def test_reference_fail(self):
        n=dict(novel=np.ones((20,2,5)),relight=np.ones((3,20,4)))
        with self.assertRaises(ValueError):s.replay_anchor(n,a.target(repo))
    def test_negative_seed(self):
        sc=a.old_modules(repo)
        x={'novel':np.ones((20,2,5)),'relight':np.ones((3,20,4))}
        y={k:v*0 for k,v in x.items()}
        q=s.contrast_set(sc,x,y,y)
        per={str(seed):copy.deepcopy(q) for seed in a.SEEDS}
        self.assertTrue(s.decide(per,q,[20]*3)['primary_relight'])
        per['123']['HU-HN']['relight']['psnr']['mean']=-1.
        self.assertFalse(s.decide(per,q,[20]*3)['primary_relight'])
if __name__=='__main__':unittest.main(verbosity=2)

