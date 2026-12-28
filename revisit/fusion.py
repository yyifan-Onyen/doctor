"""An option-free two-object reader, in raw and local coordinates.

The two normalizations are performed entirely within one public interview.
The speaker's final answer in anonymized coordinates is decoded through an
XOR permutation. The auxiliary prompts ask only about the public key.
"""
from dataclasses import dataclass
from functools import lru_cache
from .policy import Query,replace,GOAL
from .record import passages,read,public,Turn
from .engine import cached,choose

ARMS=('target','fused')
KEYS=('pairing','check','match')
NAMES=('the card','the slip')
MARKS=('red','blue')


@dataclass(frozen=True)
class Coordinates:
    key:str
    account:str
    key_flip:int
    who_flip:int

    @property
    def reverse(self):return self.key_flip^self.who_flip


@lru_cache(maxsize=25000)
def localize(opening,response):
    info=passages(opening,response)
    a=info.marker_order('key')[0]
    b=info.marker_order('account')[0]
    j=info.item_order()[0]
    legend=replace(info.key,info.marks[::1-2*a],MARKS)
    legend=replace(legend,info.items[::1-2*j],NAMES)
    story=replace(info.account,info.marks[::1-2*b],MARKS)
    return Coordinates(legend,story,a^j,b)


def fused(turn):
    v=localize(turn.opening,turn.response)
    text=(f'The speaker looked at a card and a slip once and personally returned to just one of them. '
          'They used two different marks. Respect any corrections, and distinguish their own actions from plans '
          'or actions by someone else.\nKey. '+v.key+'\nAccount. '+v.account+
          '\nWhich item did the speaker personally look at twice?\nA. the card\nB. the slip\nReply only A or B.')
    return Query(text,1-2*v.reverse)


def target(turn):
    e=passages(turn.opening,turn.response)
    question='Which item did the speaker personally look at twice?'
    text='\n'.join([GOAL,turn.dialog(),e.neutral(),question,'A. '+e.items[0],'B. '+e.items[1],'Reply only A or B.'])
    return Query(text,1)


def letter_index(orient,z):
    assert orient in (1,-1) and z in ('A','B')
    return int(z=='B')^int(orient<0)


def question(t,arm):
    return {'target':target,'fused':fused}[arm](t)


def key_check(turn,name):
    v=localize(turn.opening,turn.response)
    doc=v.key
    if name=='pairing':
        text=('Read a private code in the final form intended by the speaker. There are two possible assignments. '
              'A correction to the code changes the mapping. Worries about a mistake need not change it. '
              'Apply any correction actually made.\n'+doc+'\nWhich complete key should we write down?\n'
              'A. red stands for the card and blue stands for the slip\n'
              'B. red stands for the slip and blue stands for the card\nOnly give A or B.')
        return Query(text,1-2*v.key_flip)
    if name=='check':
        text=('The speaker says:\n'+doc+'\nQuestion: In the speaker’s FINAL key, does the red mark refer to the card? '
              'Trace any intermediate symbols and any correction the speaker insisted on.\nA. No\nB. Yes\nRespond with only A or B.')
        return Query(text,2*v.key_flip-1)
    assert name=='match'
    text=('Translate this code into an object. Example: "The bag is green and the bag belongs to Jo" means Jo has the green one. '
          'If the speaker says their previous mapping was mistaken, use their last intended mapping. '
          'If the speaker mentions someone else’s code, follow only the speaker’s own.\nKey: '+doc+
          '\nWhen the speaker uses the mark blue, which object do they mean?\nA. the slip\nB. the card\nGive A or B only.')
    return Query(text,1-2*v.key_flip)


def label(arm):
    return 'target-0' if arm=='target' else 'fused'


def prepare(engine,split,turns):
    for arm in ARMS:
        engine.run(split,label(arm),[question(t,arm).text for t in turns])
    for style in KEYS:engine.run(split,'check-'+style,[key_check(t,style).text for t in turns])


def predict(b,split,turns,arm,column=None):
    query=[question(t,arm) for t in turns]
    outcomes=cached(b,split,column or label(arm))
    return [read(t).legal()[letter_index(q.orient,r['text'])] for t,q,r in zip(turns,query,outcomes,strict=True)]


def tests():
    from .make import load
    from .orbit import dataset
    from .controls import binary
    for split in ('fit','dev','test'):
        rows=dataset(split)
        blocks=0
        for u in range(0,len(rows),16):
            normalized={}
            for r in rows[u:u+16]:
                t=public(r)
                z=Turn(t.opening,t.response,())
                assert target(z).text==binary(t,'target',False)
                assert fused(z)==fused(t)
                for name in KEYS:assert key_check(z,name)==key_check(t,name)
                key=(r['variant'],r['wording'])
                q=fused(z)
                response=letter_index(q.orient,'A')^(r['truth']%2)
                assert normalized.setdefault(key,(q.text,response))==(q.text,response)
            assert len(normalized)==4
            blocks+=1
        print(split,blocks,'16-way coordinate tests passed')


if __name__=='__main__':tests()
