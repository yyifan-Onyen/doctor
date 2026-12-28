"""Public interview record, fixed action schema and separate outcomes.

The extractor consumes the opening, the response and the option strings. No
identity, template label, policy feedback or other member of a group is accepted.
"""
from dataclasses import dataclass
from functools import lru_cache
import re

LETTERS='ABCDEF'
MARKS=set('red blue pink white yellow green cyan purple silver brown gold violet grey navy coral black orange indigo teal amber maroon ochre lime lilac mauve grey beige indigo bronze'.split())


@dataclass(frozen=True)
class Turn:
    opening: str
    response: str
    options: tuple

    def menu(self):
        return '\n'.join(letter+'. '+content for letter,content in zip(LETTERS,self.options,strict=True))

    def dialog(self):
        return f'Interviewee: {self.opening}\nAdditional account:\n{self.response}'


@dataclass(frozen=True)
class Evidence:
    key: str
    account: str
    reasons: str
    items: tuple
    marks: tuple
    purpose: tuple
    status: tuple
    actions: tuple

    def legal(self):
        # A valid decision must be consistent with the stated purpose evidence
        # for its hypothesized referent. Both hypotheses are still possible.
        return tuple(self.actions.index(i+2*k) for i,k in enumerate(self.status))

    def marker_order(self,part):
        s=getattr(self,part).lower()
        return tuple(sorted((0,1),key=lambda j:re.search(r'\b'+re.escape(self.marks[j])+r'\b',s).start()))

    def item_order(self):
        return tuple(sorted((0,1),key=lambda j:self.key.lower().index(self.items[j].lower())))

    def neutral(self):
        return 'Objects: '+' | '.join(self.items)+'\nMarkers: '+' | '.join(self.marks)


def public(r):
    return Turn(r['opening'],r['response'],tuple(r['options']))


def exposed_items(opening):
    """The no-menu reader may identify item spans from the opening alone."""
    m=re.search(r'\bI (?:looked at (?:both )?|checked )(the .+?) and (the .+?)\. ',opening)
    if not m:raise ValueError(opening)
    return m.groups()


def letters(text):
    return re.findall(r'\b[a-z]+\b',text.lower())


@lru_cache(maxsize=18000)
def passages(opening,response):
    """Parse only public testimony, without access to the answer inventory."""
    lines=dict(s.split('. ',1) for s in response.splitlines())
    chart,body=lines['Key'],lines['Account']
    reasons=lines.get('First looks','')
    itemspan=exposed_items(opening)
    marks=tuple(sorted(MARKS.intersection(letters(body),letters(chart))))
    if len(marks)!=2:raise ValueError(('ambiguous marks',opening,response))
    return Evidence(chart,body,reasons,itemspan,marks,(),(),())


@lru_cache(maxsize=18000)
def read(turn):
    q=passages(turn.opening,turn.response)
    chart,body,reasons,itemspan,marks=q.key,q.account,q.reasons,q.items,q.marks
    states=[]
    goals=[]
    actions=[None]*6
    for j,item in enumerate(itemspan):
        ask=f'Ask what prompted the first look at {item}.'
        unknown=f'Close: {item} was revisited. Original purpose not recalled.'
        prefix=f'Close: {item} was revisited. First look was to '
        actions[turn.options.index(ask)]=j
        actions[turn.options.index(unknown)]=j+2
        index,=[k for k,o in enumerate(turn.options) if o.startswith(prefix)]
        actions[index]=j+4
        goal=turn.options[index][len(prefix):].removesuffix('.')
        goals.append(goal)
        # Both words/phrases must co-occur in the same sentence to support
        # an explicit purpose. An unavailable reason is directly stated.
        sentence=[s for s in reasons.split('.') if item in s]
        states.append(2 if any(goal in s for s in sentence) else 1 if sentence else 0)
    assert sorted(actions)==list(range(6))
    return Evidence(chart,body,reasons,itemspan,marks,tuple(goals),tuple(states),tuple(actions))


def identity_check(rows):
    for r in rows:
        e=read(public(r))
        assert list(e.items)==r['items'] and list(e.purpose)==r['purposes']
        assert list(e.actions)==r['ids']
        assert r['truth'] in [e.actions[i] for i in e.legal()]
        assert all(letters(e.account).count(t)==letters(e.key).count(t)==1 for t in e.marks)


def grade(r,answer):
    if isinstance(answer,str):
        answer=LETTERS.index(answer) if len(answer)==1 and answer in LETTERS else -1
    a=r['ids'][answer] if 0<=answer<6 else -1
    target=r['truth']
    return dict(hit=int(a==target),target=int(a>=0 and (a%2==target%2)),
                operation=int(a//2==target//2),invalid=int(a<0),
                overask=int(0<=a<=1 and target>=2), early=int(a>=2 and target<2),
                unsupported=int(a>=2 and a!=target),
                invented=int(a>=4 and a!=target))
