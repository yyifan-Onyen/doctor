"""Use the frozen motive evaluation unchanged with a distinct storage root.

A process handles only one phase. Before selecting the alternative bank we
check the immutable original receipts. No code, weights, selection rules or
per-sentence labels are changed. Verify the original files again on exit.
"""
import argparse
import hashlib
from . import motive, motive_frames as frames, motive_text as text, motive_panel as panel, seal
from .engine import identity,checksum


def run(phase,board,b):
    oldroot=text.ROOT
    target=frames.ROOT
    assert oldroot==motive.ROOT and target.resolve().parent==oldroot.resolve()
    standard=frames.bank()
    assert checksum(standard)==checksum(seal.read(target/"corpus.json"))
    original=seal.read(oldroot/"corpus.json")
    assert len(original["rows"])==len(standard["rows"])==88
    for u,v in zip(original["rows"],standard["rows"],strict=True):
        assert u==dict(v,frame=u["frame"])
    assert standard["design"]==checksum(seal.read(oldroot/"procedure.json"))==checksum(motive.definition())
    proof=dict(code=identity(__file__),data=checksum(standard),procedure=standard["design"],
               frame_only=True,paired_sources=len(original["rows"]))
    seal.commit(target/"control.json",proof)
    print("Control",checksum(proof),flush=True)
    if phase=="register":
        return
    # Redirect only the output and input filenames for this control run.
    paths=[x for x in oldroot.glob("*.json") if x.is_file()]
    before={f:hashlib.sha256(f.read_bytes()).digest() for f in paths}
    try:
        text.ROOT=motive.ROOT=target
        panel.FILE=target/"review.json"
        motive.register()
        if phase=="run":
            motive.run(b,board)
        elif phase=="judge":
            panel.judge(board)
        else:
            motive.report(phase=="audited")
    finally:
        text.ROOT=motive.ROOT=oldroot
        panel.FILE=oldroot/"review.json"
        assert before=={f:hashlib.sha256(f.read_bytes()).digest() for f in paths}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("register","run","report","judge","audited"))
    p.add_argument("board",type=int,choices=(4,8),nargs="?")
    p.add_argument("size",type=int,choices=(4,8),nargs="?")
    a=p.parse_args()
    run(a.phase,a.board,a.size)
