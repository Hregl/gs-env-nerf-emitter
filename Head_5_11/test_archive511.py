"""Run after archive download. The new scores here are simulated test inputs only."""
from pathlib import Path
import sys, tempfile, unittest
from types import SimpleNamespace
import numpy as np
from audit511 import ROOT,HOSTS,read,dump
from score511 import run
from clear511 import kernel_text,jclear
from split511 import BITS
REPO=Path(sys.argv.pop(1)) if len(sys.argv)>1 else Path('.')

class TestArchive(unittest.TestCase):
    def test_generation(self):
        s=kernel_text(REPO)
        self.assertEqual(s.count('keep && j < n_near'),1)
        self.assertEqual(s.replace('keep && j < n_near','j < n_near'),
                         (REPO/'gs_env/csrc/shell_query_kernel.cu').read_text(encoding='utf-8'))
    def test_scope(self):
        class Rows:
            def detach(self):return self
            def cpu(self):return self
            def numpy(self):return np.arange(4605,4618)
        class Dummy:
            def _ensure(self):return self.mod
            def _fallback(self):return 1
        q=Dummy();q.near_global=Rows();q._dir={};q.dir_key='J';q.dir_calls=0
        old=object();q.mod=old
        with self.assertRaises(ValueError):
            with jclear(q,object(),'bad'):pass
        with self.assertRaises(RuntimeError):
            with jclear(q,object(),'J'):pass
        self.assertIs(q.mod,old)
        self.assertEqual(q._fallback(),1)
        with jclear(q,object(),'J'):q.dir_calls+=1
        self.assertIs(q.mod,old)
    def test_io(self):
        # Hypothetical zero effect B, all real JE deltas assigned to R.
        mapping=dict(JB='J',JBC='JC',JR='JE',JRC='JEC',JClear='J')
        with tempfile.TemporaryDirectory() as td:
            td=Path(td)
            for h in HOSTS:
                for tag in list(BITS)+['A','S','N','JClear']:
                    src=mapping.get(tag,tag)
                    d=read(REPO/ROOT/'eval'/f'{h}_{src}256.json')
                    d['light']=tag+'256'
                    if tag in BITS and tag in mapping:
                        for ff in d['frames'].values():
                            for rec in ff['seeds'].values():
                                st=rec['stats']
                                st.update(partition511=dict(I_obj=5,I_cam=2,B=0,R_shell=12,R_other=0,
                                     C_blocked=3,C_shell=2,C_other=0),n_active=24)
                                n=12*BITS[tag][1]+5*BITS[tag][2]
                                st['source_rows']={'J':24-n,'N':n}
                                st['cache']={'fingerprint_mismatch':0}
                    dump(td/f'{h}_{tag}256.json',d)
            z=run(td)
            self.assertEqual(z['summary']['H']['B']['psnr']['mean'],0)
            self.assertAlmostEqual(z['summary']['H']['R']['psnr']['mean'],3.145219,places=5)
            self.assertEqual(z['signal']['statistical_leader'],'R')
            f=td/'gs_JB256.json'
            d=read(f)
            d['frames']['0004']['seeds']['1']['stats']['partition511']['B']+=1
            dump(f,d)
            with self.assertRaises(ValueError):run(td,True)
if __name__=='__main__':unittest.main()
