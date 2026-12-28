"""Surface-quality control, registered after inspecting generated strings.

Keep the same 88 item, purpose, and paraphrase triples and the original
reader definitions. Replace only the placeholder frames. Assignment depends
solely on a permutation of source keys. These are researcher-written forms.
"""
from collections import Counter
from . import motive, motive_text, seal
from .engine import checksum,identity
from .infer import key

ROOT=motive_text.ROOT/"fixed"
FRAMES=(
   "The purpose of KNOWN was CAUSE. The reason for LOST escapes me.",
   "As for LOST, I can't recall why. The point of KNOWN was CAUSE.",
   "I went there CAUSE on KNOWN. I no longer recall what prompted LOST.",
   "Why LOST? I really couldn't tell you. On KNOWN I wanted CAUSE.",
   "I know what I was trying to do on KNOWN, which was CAUSE. I wish I could say the same for LOST.",
   "I draw a blank when I think about LOST. I do remember the purpose of KNOWN. It was CAUSE.",
   "My plan was CAUSE. That's what brought about KNOWN. I can't explain LOST.",
   "All I remember about LOST is that it happened. I can explain KNOWN. I wanted CAUSE.",
   "I can give you one reason, CAUSE. That was the reason for KNOWN. I forget what prompted LOST.",
   "I can't tell you what led to LOST, but I was hoping CAUSE on KNOWN.",
   "There were two occasions. I can account for KNOWN, when I wanted CAUSE. I've forgotten what prompted LOST.",
   "I remember both KNOWN and LOST. I only remember the purpose of the former. It was CAUSE.",
   "I remember both LOST and KNOWN. It's only the latter I can explain. My aim was CAUSE.",
   "I was hoping CAUSE. That explains KNOWN. I've lost track of what prompted LOST.",
   "Whatever my reason for LOST was, I can't recall it now. The reason for KNOWN was CAUSE.",
   "The only purpose I remember was CAUSE. That explains KNOWN. What prompted LOST is still a mystery to me.",
)


def bank():
    source=seal.read(motive_text.ROOT/"corpus.json")
    rows=source["rows"]
    by_id=sorted(range(len(rows)),key=lambda j:key("purpose-register",rows[j]["source"]))
    dest=[None]*len(rows)
    for rank,j in enumerate(by_id):
        f=FRAMES[rank%len(FRAMES)]
        assert all(f.count(x)==1 for x in ("KNOWN","LOST","CAUSE"))
        dest[j]=dict(rows[j],frame=f)
        assert len(list(motive_text.variants(dest[j])))==8
    assert [d["source"] for d in dest]==[r["source"] for r in rows]
    return dict(rows=dest,source=checksum(source),design=checksum(motive.definition()),
                code=identity(__file__),frames=len(FRAMES),prompts=checksum(motive.prompts(dest)))


def register():
    d=bank()
    seal.commit(ROOT/"corpus.json",d)
    distribution=Counter(x["frame"] for x in d["rows"])
    print("Fixed forms",checksum(d),len(d["rows"]),len(distribution),min(distribution.values()),max(distribution.values()))


if __name__=="__main__":register()
