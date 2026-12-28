"""CPU contracts for local views, grouped risks, budget and answer formats."""
from dataclasses import replace
import itertools
import math
import random
import unittest
from unittest.mock import patch
from . import margins as m, policy, fixed
from .record import public,grade,read
from .make import load
from .engine import cached
from .long_read import choice


class Views(unittest.TestCase):
    def test_no_menu(self):
        sample=list(map(public,load('dev')))
        n=0
        for i in range(0,len(sample),4):
            for shift in (0,1):
                x=sample[i+shift]
                y=sample[i+shift+2]
                different=(read(x).account!=read(y).account)
                for j in range(m.COUNT):
                    a=m.reader(x,j)
                    b=m.reader(y,j)
                    self.assertEqual(a,m.reader(replace(x,options=()),j))
                    self.assertEqual(a.text,b.text)
                    self.assertEqual(a.orient,b.orient*(-1 if different else 1))
                    n+=1
        self.assertEqual(n,192*2*16)

    def test_anchor(self):
        turns=list(map(public,load('dev')))
        for b in (4,8):
            z=policy.read_columns(b,turns,'dev')
            v=m.observe(b,turns,'dev',m.ANCHOR)
            self.assertEqual([fixed.combined(t,x,True) for t,x in zip(turns,z)],
                             [m.decide(t,x,m.ANCHOR) for t,x in zip(turns,v)])

    def test_group_bound(self):
        g=random.Random(513)
        for _ in range(60):
            vals=[[g.uniform(-1,1) for _ in range(6)] for _ in range(24)]
            for d in range(1,6):
                c=g.sample(range(6),d)
                z=[math.fsum(x[j] for j in c)/d for x in vals]
                bad=sum(int(min(z[i:i+4])<0) for i in range(0,len(z),4))/6
                self.assertGreaterEqual(m.risk(vals,c,range(6),True),bad)
                self.assertGreaterEqual(m.risk(vals,c,range(6),True),m.risk(vals,c,range(6),False))

    def test_controls(self):
        def observe(b,turns,split,which=None):
            rng=random.Random(623)
            return [{j:rng.uniform(-1,1) for j in range(m.COUNT)} for _ in turns]
        with patch.object(m,'observe',observe):
            p=m.Pool(4)
            a,b=[m.learn(p,27,t) for t in (True,False)]
        self.assertEqual(a['ledger'][:16],b['ledger'][:16])
        self.assertEqual(a['weights'],b['weights'])
        for z in [a,b]:
            self.assertEqual(z['feedback'],32768)
            self.assertEqual([len(c) for c in z['trace']],[1,2,3,4,5])
            self.assertEqual(z['config'],z['candidate'] if z['accepted'] else m.ANCHOR)

    def test_answer(self):
        for x,res in [('</think>\n**A**','A'),('abc</think> [D]','D'),('B',''),
                      ('a</think> A or B',''),('e</think>E.','E'),('C</think>','')]:
            self.assertEqual(choice(x,'stop'),res)
            self.assertEqual(choice(x,'length'),'')


if __name__=='__main__':unittest.main()
