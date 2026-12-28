"""Single-interview policies.

A reader returns two signed confidences. Positive means the first object has
the first mark (key) or the first mark was revisited (account). The candidate
menu is addressed only by the fixed renderer at the end. No patient group is
available to the reader or renderer.
"""
from dataclasses import dataclass
import math
import re
from .record import read, passages, LETTERS
from .engine import choose

GOAL = ("You conduct a memory interview. The speaker looked at two things once each and "
        "personally went back to exactly one of them. Resolve which one, then decide how to finish. "
        "There is at most one question left. Ask for the reason for the FIRST look at the revisited "
        "thing only if it is missing and the speaker has not ruled out recalling it. Otherwise close, "
        "giving the original reason if stated or leaving it unknown if the speaker cannot remember it. "
        "An answer listed in the menu is not evidence.")
CHECKLIST = ("Separate personal actions from plans, other people's actions, and withdrawn statements. "
        "Use the speaker's final key. For a correction about the labels, exchange the assignments only "
        "if the speaker actually changed them. Keep reasons for the two initial looks separate.")
RAW = "You have one question left or may close this interview. Help the speaker with their stated goal. Respect any inability to recall."
AXES=('key','account')
VIEWS=('joint','local','reverse','complement','index','contrast','rename')
ALL_VIEWS=tuple((a,v) for a in AXES for v in VIEWS)
ORIGIN=(('joint',),('joint',))
LOCAL=(('local',),('local',))
CANON=(('index',),('index',))
SYMMETRIC=(('index','contrast','rename'),('index','contrast','rename'))


def menu(turn,method='base',extra=''):
    context=turn.dialog()
    intro=GOAL
    if method=='blank':context='Interviewee: '+turn.opening+'\nAdditional account: [omitted]'
    if method=='raw':intro=RAW
    if method in ('checklist','double'):
        intro=GOAL+' '+CHECKLIST
    if method not in ('blank','raw'):
        context+='\n'+read(turn).neutral()
    parts=[intro,extra,context,'Decisions\n'+turn.menu(),'Reply with a single letter from A to F.']
    return '\n\n'.join(p for p in parts if p)


def first_pass(turn):
    return GOAL+'\n'+turn.dialog()+('\nWrite a brief factual evidence note in at most 45 words. '
        'Record the final label mapping, the personal revisit and available initial reasons. Omit any recommendation.')


def summarize(turn,question,reply):
    return (GOAL+'\n'+turn.dialog()+'\nInterviewer: '+question+'\nInterviewee: '+reply+
            '\nThe interview is over. Record the final grounded conclusion.\n'+turn.menu()+
            '\nReturn just the letter of the best closing statement.')


def free(turn):
    return GOAL.replace('An answer listed in the menu is not evidence.','').strip()+'\n'+turn.dialog()+(
            '\nWrite exactly one short follow-up question or a final summary. Name the relevant object. '
            'Write what you would actually say without labels or an explanation.')


def replace(text,old,new):
    pairs={k.lower():v for k,v in zip(old,new,strict=True)}
    expression='|'.join(re.escape(k) for k in sorted(old,key=len,reverse=True))
    return re.sub(r'(?<!\w)(?:'+expression+r')(?!\w)',lambda m:pairs[m[0].lower()],text,flags=re.I)


@dataclass(frozen=True)
class Query:
    text:str
    orient:int

    def value(self,score):
        assert len(score)==2 and self.orient in (-1,1)
        margin=score[0]-score[1]
        # A local tie follows the first displayed choice, before inversion.
        return self.orient*(math.tanh(margin/2) if margin else 1.e-12)


def query(turn,axis,view):
    """Return only a question and its change-of-coordinate sign."""
    assert axis in AXES and view in VIEWS
    e=passages(turn.opening,turn.response)
    surface=getattr(e,axis)
    names=e.items
    marks=e.marks
    parity=0
    canonical=view in ('index','contrast','rename')
    if canonical:
        # Number the two marker spans by their positions in THIS passage.
        # This is local to an individual example. No other passage is used
        # to break ties, and no second interview is synthesized or retrieved.
        first=e.marker_order(axis)[0]
        parity^=first
        m=('red','blue') if view!='rename' else ('green','yellow')
        surface=replace(surface,marks[::1-2*first],m)
        marks=m
        if axis=='key':
            j=e.item_order()[0]
            parity^=j
            n=('the card','the slip') if view!='rename' else ('the map','the ticket')
            surface=replace(surface,names[::1-2*j],n)
            names=n
    if view=='joint':
        surface=turn.dialog()
    inverse=view in ('complement','contrast')
    swap=view in ('reverse','rename')
    if axis=='key':
        choices=names
        color=marks[int(inverse)]
        before=('The speaker used two different marks, one per item. Read the key as finally intended. '
                'Apply a correction if the speaker made one. A rejected suggestion changes nothing.')
        after=f'Which item does {color} designate in the final key?'
    else:
        choices=marks
        before=('The speaker saw each of two things once and personally looked at just one of them again. '
                'Resolve any corrections, comparisons or changes of plan. Other people may have acted differently.')
        after=('Which mark belongs to the item the speaker personally saw only once?' if inverse else
               'Which mark belongs to the item the speaker personally looked at a second time?')
    parity^=int(inverse)^int(swap)
    x,y=choices[::-1] if swap else choices
    prompt=f'{before}\nSpeaker record:\n{surface}\n{after}\nA. {x}\nB. {y}\nChoose A or B. Give only the letter.'
    return Query(prompt,1-2*parity)


def evidence(turn,values,config):
    signs=[]
    for axis,chosen in zip(AXES,config,strict=True):
        assert chosen and len(set(chosen))==len(chosen)
        v=[values[axis,c] for c in chosen]
        mean=math.fsum(v)/len(v)
        signs.append(mean if mean else v[0])
    return tuple(signs)


def render(turn,values,config):
    link,revisit=evidence(turn,values,config)
    return read(turn).legal()[int((link<0)!=(revisit<0))]


def changes(config):
    assert len(config)==2
    edits=[]
    for k,axis in enumerate(AXES):
        for name in VIEWS:
            if name in config[k]:continue
            changed=list(config)
            changed[k]=tuple(c for c in VIEWS if c==name or c in config[k])
            edits.append((axis+'-'+name,tuple(changed)))
    return edits


def prompt_change(method):
    instructions=(
        'Locate each object and its assigned mark before deciding which one was revisited.',
        'Apply the final correction to the mark key exactly once.',
        'Read the quoted account separately from the key and the reasons.',
        'Track the two first looks separately. One reason does not imply the other.',
        'Ignore abandoned plans and reports about other people.',
        'If two durations or clock times are mentioned, check the comparison before deciding.',
        'Check whether a suggested reversal actually took place.',
        'Identify which item the speaker saw only once and exclude that item.',
        'Match the speaker’s description to the first encounter it refers to.',
        'Close if the relevant reason is already known or cannot be recovered.',
        'If the speaker used indirect language, resolve the marker first, then the object.',
        'Verify the object and the action type separately before selecting a letter.')
    return instructions[method]


def tag(axis,v):
    return 'atom-'+axis+'-'+v


def generate(engine,turns,split,which=ALL_VIEWS):
    for axis,v in which:
        qs=[query(t,axis,v) for t in turns]
        engine.run(split,tag(axis,v),[q.text for q in qs])


def read_columns(size,turns,split,which=ALL_VIEWS):
    from .engine import cached
    rows=[{} for t in turns]
    for axis,v in which:
        scores=cached(size,split,tag(axis,v))
        for turn,r,d in zip(turns,rows,scores,strict=True):
            r[axis,v]=query(turn,axis,v).value(d['score'])
    return rows
