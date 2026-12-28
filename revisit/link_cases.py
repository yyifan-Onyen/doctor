"""Counterfactual keys with an uninformative order of both endpoints.

The natural two-object keys are a special case. Each local bit exchanges
only two middle names inside one sentence, preserving the multiset. Even
parity preserves the intended association and odd parity reverses it.
"""
from collections import Counter
from dataclasses import replace
from itertools import product
import re

from .make import load
from .record import public, read

DEPTH = dict(shapes=2, nonce=2, codes=3, exclusions=3, rejected=2)


def exchanges(kind):
    return tuple(product(range(2),repeat=DEPTH[kind]))


def render(obj, colors, variant, kind, bits):
    assert len(bits) == DEPTH[kind] and variant in (0,1)
    x,y = obj
    u,v = colors
    names = ("dax", "zib") if kind == "nonce" else ("star", "ring")
    a,b = names[::1-2*bits[0]]
    first = (f"I put a {a} by {x} and a {b} by {y}." if not variant else
             f"The {u} symbol is a {a}, the {v} symbol a {b}.")
    middle = []
    if len(bits)==3:
        a,b = names[::1-2*bits[1]]
        names = ("kite","leaf")
        if kind=="codes":
            middle = [f"In my one-to-one code, the {a} went with the kite and the {b} went with the leaf."]
        if kind=="exclusions":
            # Negating both edges of a bijection of size two gives the
            # opposite correspondence. Invert the reference ordering too.
            middle = [f"In my one-to-one code, the {a} did not go with the leaf and the {b} did not go with the kite."]
    c,d = names[::1-2*bits[-1]]
    if kind=="rejected":
        # A deliberate violation of within-sentence parallel alignment.
        last = (f"I considered the {c} but chose the {d} for {u}, leaving {v} for the other symbol."
                if not variant else
                f"I considered the {c} but chose the {d} for {x}, leaving the other symbol for {y}.")
    else:
        last = (f"The {d} is {u} and the {c} is {v}." if not variant else
                f"I gave {x} the {d} and {y} the {c}.")
    return " ".join([first, *middle, last])


def rewrite(turn, variant, kind, bits):
    e=read(turn)
    obj = tuple(e.items[i] for i in e.item_order())
    colors = tuple(e.marks[i] for i in e.marker_order("key"))
    k=render(obj, colors, variant, kind, bits)
    assert turn.response.count("Key. "+e.key) == 1
    return replace(turn,response=turn.response.replace("Key. "+e.key,"Key. "+k))


def matched(part):
    assert part in ("dev","test")
    rows=load(part)
    ix=[i for i,r in enumerate(rows) if r["level"]==2]
    assert len(ix)==len(rows)//4
    for j in range(0,len(ix),4):
        group=[rows[i] for i in ix[j:j+4]]
        assert [(r["world"],r["variant"]) for r in group]==[(0,0),(0,1),(1,0),(1,1)]
        assert len({r["source"] for r in group})==1
        assert len({tuple(r["options"]) for r in group})==1
    return rows,ix


def interventions(rows,i,kind,part):
    r=rows[i]
    orig=public(r)
    old=read(orig)
    freq=None
    texts=set()
    for bits in exchanges(kind):
        t=rewrite(orig,r["variant"],kind,bits)
        if part=="test" and kind=="shapes" and not any(bits):
            assert t==orig
        new=read(t)
        assert replace(new,key=old.key)==old
        assert old.marker_order("key")==new.marker_order("key") and old.item_order()==new.item_order()
        bag=Counter(re.findall(r"\w+|[^\w\s]",new.key))
        if freq is None:
            freq=bag
        assert bag==freq and new.key not in texts
        texts.add(new.key)
        # The reason, if unavailable or already supplied, must follow
        # the actual referent. Reuse the other genuine action, incl. stop.
        peer=rows[i^(2*(sum(bits)%2))]
        assert r["source"]==peer["source"] and r["variant"]==peer["variant"]
        truth=peer["truth"]
        assert new.actions[new.legal()[peer["world"]]]==truth
        yield bits,t,dict(r,truth=truth,world=peer["world"],response=t.response)

