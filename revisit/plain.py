"""Secondary transfer with no key or color labels in the dialogue.

Realize the same testimony by replacing the two color spans with literal
object names. The history transformation is a property of this evaluation
set, not a preprocessing step available to a deployed reader.
"""
from collections import Counter,defaultdict
from dataclasses import dataclass
import json
import re

from .engine import RUN,atomic,checksum
from .record import public,read,letters,exposed_items,Turn
from .heuristics import mechanical
from .make import load

OUTPUT=RUN/'plain'
PURPOSES=('I want to understand why I first looked at the one I checked twice.',
          'Can we work out what made me look at the one I revisited in the first place?')


@dataclass(frozen=True)
class Dialogue:
    first:str
    memory:str
    purpose:str
    options:tuple

    def body(self):
        follow='Interviewer: What can you tell me about those two things?'
        return 'Speaker: '+self.first+'\n'+follow+'\nSpeaker: '+self.memory+' '+self.purpose

    def inventory(self):
        return exposed_items(self.first)

    def menu(self):
        return Turn('','',self.options).menu()


def format_case(r,style=0):
    t=public(r)
    e=read(t)
    objects=e.items
    legend=e.items[::1-2*mechanical(e)]
    rules={k:val for k,val in zip(e.marks,legend,strict=True)}
    m='|'.join(e.marks)
    pattern=r'\b(?:(?:the|that|an?|my|this)\s+)?('+m+r')\b(?:\s+(?:one|object|item|thing)\b)?'
    acc,n=re.subn(pattern,lambda w:rules[w[1].lower()],e.account,flags=re.I)
    assert n==2
    acc=acc[0].upper()+acc[1:]
    opening=re.split(r' I (?:marked each item|drew a sketch|gave them marks)',t.opening)[0]
    assert opening.endswith('.')
    first=opening+' '+PURPOSES[style]
    return Dialogue(first,acc,e.reasons,t.options)


def dataset(split):
    # Each history still occurs twice, with different first-purpose and
    # event wording. The phase determines the surface form of the opening.
    rows=load(split)
    return [format_case(r,int(split=='test')) for r in rows]


def test():
    for split in ('fit','dev','test'):
        rows=load(split)
        forms=dataset(split)
        failures=Counter()
        for i,f in enumerate(forms):
            a,b=f.inventory()
            assert (a,b)==tuple(rows[i]['items'])
            assert f.memory.lower().count(a)==f.memory.lower().count(b)==1
            assert f.memory!=forms[i^2].memory
            assert Counter(letters(f.memory))==Counter(letters(forms[i^2].memory))
            assert f.first==forms[i^2].first and f.purpose==forms[i^2].purpose
            flags=(r'\b(?:the the|one one)\b',r"\b(?:red|blue|silver|gold|green|yellow|pink|brown|violet)\b",
                   r"\b(?:he|his|she|my|its|their|this|your|those) the\b",r"\bthe .{1,16} (?:one|thing|item)\b",r'\bthe [a-z ]+\s+mark\b')
            for j,flag in enumerate(flags):
                failures[j]+=int(bool(re.search(flag,f.memory,re.I)))
        print(split,len(forms),failures)
        if split=='dev':
            shown=set()
            for i,r in enumerate(rows):
                if r['kind'] in shown:continue
                shown.add(r['kind'])
                print(r['kind'],forms[i].memory)
        spec=dict(rows=len(forms),prompt=checksum([d.body() for d in forms]),flags=dict(failures))
        dest=OUTPUT/f'{split}.json'
        if dest.exists():assert json.loads(dest.read_text())==json.loads(json.dumps(spec))
        else:atomic(dest,spec)


if __name__=='__main__':test()
