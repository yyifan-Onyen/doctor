"""Conditional language checks for a partial decision list. No private labels."""
import re
from functools import lru_cache

from . import attachment as attach
from . import experts as ex
from . import contrast_terms as ct

# Quoting what the speaker "meant to say" can introduce a correction.
POSSIBLE=ex.MENTAL.replace("|meant|","|")
SPEECH=r"said|say|told|mention\w*|report\w*|claim\w*"
CAVEAT="|".join([POSSIBLE,ex.OTHER,ex.ERROR,ex.DENY,ex.DROP,SPEECH])
NAMES=(*attach.LABELS, "detached", "possible", "other-subject", "own-count",
       "uncorrected", "reported", "own-visit", "own-action",
       *("mention-"+x for x in ex.NAMES), *("contrast-"+x for x in ct.NAMES))


@lru_cache(maxsize=30000)
def masked(text):
    assert text.count("#")==2
    q=attach.cues(text)
    clean=not ex.has(CAVEAT,text)
    detached=ct.only(q[1:3]) if q[0] is None and q[3] is None else None
    possible=attach.modifier(text,POSSIBLE,negative=True)
    # Preserve a dashing interjection as part of its sentence for the subject.
    subject=attach.modifier(text.replace("—"," "),ex.OTHER,negative=True)
    direct=q[6] if clean else None
    stated=q[9] if clean else None
    a,b,_=text.split("#")
    speech=ex.sole((a,b),SPEECH,True)
    individual=ex.sole((a,b),ex.OTHER,True) if q[0] is None else None
    valid=attach.modifier(text,ex.ASSERTED+"|"+ex.BACK,negative=False) if not ex.has(POSSIBLE,text) else None
    more=(detached,possible,subject,direct,stated,speech,individual,valid)
    votes=(*q,*more,*ex.votes(text),*ct.cues(text))
    assert len(votes)==len(NAMES)==len(set(NAMES))
    return votes


def observe(record):
    positions=record.marker_order("account")
    text=ct.anonymize(record)
    return tuple(positions[i] if i is not None else None for i in masked(text))


def check():
    # Verify that only the order of the marks is visible.
    from dataclasses import replace
    from .make import load
    from .record import public,read
    attach.tests()
    for row in load("fit"):
        e=read(public(row))
        v=observe(e)
        a,b=e.marks
        pattern=r"\b(?:"+a+"|"+b+r")\b"
        opposite=re.sub(pattern,lambda m:b if m[0]==a else a,e.account,flags=re.I)
        changed=observe(replace(e,account=opposite))
        assert tuple(1-j if j is not None else None for j in v)==changed
    print("Checked all 1,280 fitting turns under mark exchange",len(NAMES))
