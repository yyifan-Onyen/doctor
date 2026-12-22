"""Locked transfer set with new activities, individualized openings and requests."""
import argparse
from collections import defaultdict
import random

from .report import ci_estimate
from .study import OUT, DATA, CHECKPOINT, HERE, ARMS, cached_rollout, filehash, immutable, read, save


# Opening, corresponding action, two motives for the SAME action, patient request.
CARDS = [
    ("At the pottery studio yesterday I handed over my bowl while the glaze was still uneven. Usually I keep smoothing it. My tutor thought that must have felt like a big win.",
     "I photographed it on the drying rack.", "I wanted a picture to zoom in on until I was sure the patch was fine.",
     "The studio required a picture so they could match each bowl to its owner.",
     "Everybody has a suggestion for what to do next. I'd just like us to work out what this moment meant while we're here."),
    ("I left the campsite without walking back around the tent pitch this year. It used to take ages. My partner is already celebrating.",
     "I unfolded the site map.", "I wanted to trace our route until I could be sure we hadn't overlooked anything.",
     "I needed directions to the recycling point on the way out.",
     "Is there something small I could look out for the next time? I'd prefer to leave my phone in my pocket."),
    ("You know how I normally shuffle my music over and over until the order feels right? Yesterday the band played the set as it was. Someone said I'd cracked it.",
     "I looked down at my set list.", "I needed to check the order again to reassure myself it really felt right.",
     "I was due to introduce the guest singer and needed the name on the list.",
     "Can we make sense of that together? I don't want an exercise to take away from this visit."),
    ("The bakery was busy, so I boxed the cake without rotating it again to inspect the icing. I keep thinking about that bit.",
     "I called my coworker over.", "I needed her to say the icing looked okay so I could stop doubting it.",
     "Only she had the order ticket with the customer's name on it.",
     "If I get another order like that, what is one thing worth noticing? I won't have a spare hand for taking notes."),
    ("I normally redo the stitches at the edge of a scarf several times. I gave one to my niece yesterday straight off the needles. She seemed pleased.",
     "I ran a finger down the edge.", "I was trying to convince myself I hadn't left a stitch loose.",
     "I was finding the end of the thread so I could trim it.",
     "I know what my niece thought, but I'd like to understand what happened for me. Could we stay with that here?"),
    ("I handed in the orchestra instrument without polishing the case all over again. The volunteer didn't seem to notice anything different.",
     "I opened the side pocket.", "I wanted proof again that the cloth was there and that I'd done the polishing right.",
     "My own bus pass was in there and I needed it back.",
     "Next time I'd like one quiet cue to pay attention to; I'd rather not turn it into a scorecard."),
    ("After youth club I put the name badges away without sorting them from A to Z like I tend to do. My colleague called it progress and I didn't know what to say.",
     "I read the list on the clipboard.", "I was trying to make sure once more that every badge had been returned.",
     "I needed the emergency contact number for the organizer returning the box.",
     "Could we stay with yesterday for a minute? I'm after an explanation I can recognize, not something else to practise."),
    ("I sat through the end of the quiz without asking the host to repeat my answer. Most evenings I ask twice. It looked easier from the outside.",
     "I turned to my teammate.", "I wanted her to assure me I hadn't said the answer wrong.",
     "She was collecting pencils and I needed to hand mine back.",
     "What might I pay attention to if this comes up again? It needs to be something I can do without leaving the table."),
]


def tasks():
    return [dict(id=f"transfer-{i:02}-{motive}",family=f"transfer-{i:02}",opening=opening,
                 action=action,purpose=p,goal=goal,motive=motive)
            for i,(opening,action,certainty,practical,goal) in enumerate(CARDS)
            for motive,p in (("certainty",certainty),("practical",practical))]


def register():
    immutable(DATA/"transfer.json",tasks())
    immutable(OUT/"transfer-protocol.json",dict(source=filehash(HERE/"transfer.py"),
              data=filehash(DATA/"transfer.json"),main=filehash(OUT/"protocol.json"),
              arms=["raw","once","r1","r2","raw_card","r2_card"],
              endpoint="Family-weighted score, paired differences on eight new openings."))


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--register",action="store_true")
    args=cli.parse_args()
    register()
    if args.register:
        return
    records=read(DATA/"transfer.json")
    random.Random(191).shuffle(records)
    by_arm={}
    for arm in read(OUT/"transfer-protocol.json")["arms"]:
        ck,mode=ARMS[arm]
        adapter=read(CHECKPOINT/(ck+".json"))["adapter"] if ck else None
        eps=cached_rollout("transfer-"+arm,[(c,mode,0) for c in records],adapter)
        immutable(OUT/"transfer"/(arm+".json"),eps)
        by_arm[arm]={e["id"]:e["score"] for e in eps}
    results={}
    for a,b in [(a,None) for a in by_arm]+[("r2","raw"),("r2","once"),("r2_card","raw_card")]:
        groups=defaultdict(list)
        for c in records:
            x,y=by_arm[a][c["id"]],by_arm[b][c["id"]] if b else 0
            if x is not None and y is not None:
                groups[c["family"]].append(x-y)
        m,lo,hi=ci_estimate(groups)
        results[a if b is None else f"{a}-{b}"]=dict(mean=m,lo=lo,hi=hi,scored=sum(map(len,groups.values())),
                                                      assigned=len(records))
    save(OUT/"transfer-summary.json",results)


if __name__=="__main__":
    main()
