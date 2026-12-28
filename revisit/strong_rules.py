"""A deliberately strong surface grammar for the ablation table."""
import re
from .record import read
from .heuristics import lexical,mechanical,tagfirst,pattern


def comparative(e):
    s=e.account.lower()
    clocks=re.findall(r'\b(\d+):(\d{2})\b',s)
    if len(clocks)==2:
        numbers=[int(h)*60+int(m) for h,m in clocks]
    elif re.search(r'\b(?:seconds|secs?|minutes)\b',s):
        numbers=list(map(int,re.findall(r'\b\d+\b',s)))
    else:return None
    if len(numbers)!=2 or numbers[0]==numbers[1]:return None
    low=bool(re.search(r'\b(?:brief\w*|earlier|earliest|less|least|short\w*|few\w*|quick\w*|lowest)\b',s))
    high=bool(re.search(r'\b(?:later|latest|longer|longest|more|most|larger|great\w*|higher)\b',s))
    if low==high:return None
    return tagfirst(e)^int((numbers[0]<numbers[1])==high)


def concept(s):
    # Common equivalences in the publicly described types of recollection.
    forms=[('alone',r"alone|on my own|by myself|nobody.*with me|without company|no one"),
           ('company',r'friend|company|colleague|companion'),
           ('awake',r'light.*on|bright|well.lit'),
           ('dark',r'light.*off|dark|dim'),
           ('seated',r'seat|sit|sat'),
           ('standing',r'stand|feet|stood'),
           ('empty',r'empty|nothing in|no pen'),
           ('holding',r'holding|had a pen'),
           ('voice',r'voice|heard.*talk|talking|speaking|chatter'),
           ('quiet',r'silen|quiet|no sound'),
           ('sketch',r'sketch|drew|drawing'),
           ('photo',r'photo|picture|snapshot'),
           ('capital',r'caps|upper|capital'),
           ('paper',r'paper|notebook')]
    noise=set("and one I my the looked looking back at it for went red blue to of when with first saw me that on had then each during was but by came where while took second again from return in returned revisited this time recorded".lower().split())
    w=set(re.findall('[a-z]{3,}',s))-noise
    return w|{name for name,expr in forms if re.search(expr,s)}


def referential(e):
    s=e.account.lower()
    # Score a final relative description against the two preceding mentions.
    cue=re.search(r'(?:went back|returned|looked again|revisited|another look|second look)(.*)$',s)
    if not cue or any(re.search(r'\b'+m+r'\b',cue[1]) for m in e.marks):return None
    spans=[re.search(r'\b'+e.marks[j]+r'\b',s) for j in e.marker_order('account')]
    mid=s[spans[0].end():spans[1].start()]
    left=s[:spans[0].start()]+mid
    right=s[spans[1].end():cue.start()]
    target=concept(cue[1])
    overlap=[len(concept(t)&target) for t in (left,right)]
    if max(overlap)==0 or overlap[0]==overlap[1]:return None
    return tagfirst(e)^int(overlap[1]>overlap[0])


def program(e):
    j=comparative(e)
    if j is None and not re.search(r'\b(?:twice|once|wrong|mistaken|colleague|imagined|companion|mistake|intended)\b',e.account,re.I):
        j=referential(e)
    return lexical(e) if j is None else j


def answer(turn):
    e=read(turn)
    return e.legal()[mechanical(e)^program(e)]
