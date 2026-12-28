"""Exercise the optimizer interfaces offline with deterministic test fixtures."""
import io
import json
import os
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from .baselines import gepa_run,experience_run,experience_step
from .playbook import ace_run
from .record import Turn


class Tiny:
    def __init__(self,d):
        self.where=Path(d)
        self.size={'fit':64,'screen':8}
        self.turns={s:[Turn('Example','Short quote',('first','second','third','fourth','fifth','sixth'))]*n for s,n in self.size.items()}
        self.seed=27
        self.feedback=0

    def order(self,n):return [i%64 for i in range(n)]
    def score(self,note):return float(bool(note))
    def safe(self,text):return True
    def discuss(self,role,texts,cap=None):
        z={'reflection':'\x60\x60\x60\nRead carefully before deciding.\n\x60\x60\x60',
           'advantage':'Find the order of visits.','summarize':'The second look.',
           'update':'[{"op":"add","text":"Identify the revisit."}]'}[role]
        return [dict(text=z) for s in texts]
    def judge(self,part,idx,note,draws=1):
        self.feedback+=len(idx)*draws
        return [[dict(choice=['A','B'][k%2],text='an example response',hit=int(
                   k%2==1 or note=='Read carefully before deciding.')) for k in range(draws)] for i in idx]

    def infer(self,texts,role,alphabet,limit,temp):
        if role=='reflector':ans='Examine both assignments.'
        else:ans=json.dumps({'reasoning':'From verification results','operations':[{'type':'ADD','section':'STRATEGIES & INSIGHTS',
                               'content':'Check the final key.'}]})
        return [dict(text=ans,input=256,output=8) for s in texts]


def test():
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as d:
        g=Tiny(d)
        a=gepa_run(g)
        json.dumps(a)
        assert a['calls'] and g.feedback<=32768
        print('GEPA',g.feedback,a['screen'],a['index'],a['calls'])
        with redirect_stdout(io.StringIO()) as dbg:
            p=ace_run(Tiny(d),rounds=1)
        json.dumps(p)
        print('ACE',p['index'],p['records'][-1]['proposals'],p['records'][-1]['added'])
        assert p['records'][-1]['added']>0,dbg.getvalue()[-700:]
        e=experience_run(Tiny(d),rounds=1)
        assert e['index']==1
        assert experience_step(['a','b'],'[{"op":"delete","id":1},{"op":"modify","id":2,"text":"c"}]')==(['c'],2)
        print('Experience learning',e['index'])


if __name__=='__main__':test()
