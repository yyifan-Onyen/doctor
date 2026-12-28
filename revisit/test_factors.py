"""No GPU required. Stress the crossed objective with arbitrary local readers."""
import random
from unittest import TestCase,main
from unittest.mock import patch
from . import robust as m, policy, fusion
from .make import load
from .orbit import dataset,summary
from .record import public,read,grade
from .strong_rules import comparative
from .infer import key


def arbitrary(size,part,turns):
    matrix=[]
    for t in turns:
        vals={}
        for k in fusion.KEYS:
            q=fusion.key_check(t,k)
            vals['key',k]=q.orient*random.Random(key('toy',q.text)).uniform(-1.,1.)
        for axis,selected in [('key',['index']),('account',policy.SYMMETRIC[1])]:
            for k in selected:
                q=policy.query(t,axis,k)
                vals[axis,k]=q.orient*random.Random(key('toy',q.text)).uniform(-1.,1.)
        matrix.append(m.features(vals,comparative(read(t))))
    return matrix


class FactorContracts(TestCase):
    def test_objective(self):
        data=load('dev')
        with patch.object(m,'observe',arbitrary):
            m.crossed_check(4,data,list(map(public,data)))

    def test_caps(self):
        with patch.object(m,'observe',arbitrary):
            world=m.Population(4)
            x=[m.choose(world,27,y) for y in m.OBJECTIVES]
        for a in x:
            self.assertEqual(a['labels'][:16],x[0]['labels'][:16])
            self.assertEqual(len(a['labels']),24)
            self.assertEqual(sum(z['n'] for z in a['labels']),32768)
            self.assertEqual(a['final'],a['winner'] if a['accepted'] else m.ANCHOR)

    def test_double_error(self):
        assert m.Choice(m.Outcomes([1]*4,[0]*4),[0,1,0,1],[0]*4).robust()==[0]
        assert m.Choice(m.Outcomes([1]*4,[0]*4),[1,1,0,0],[0]*4).robust()==[1]


if __name__=='__main__':main()
