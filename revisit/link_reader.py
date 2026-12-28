"""An order-equivariant reader of binary chains in the public key.

The input to the link procedure is a single utterance. No grammar level,
intervention, split, example partner, outcome or correct action is passed.
Pairs of repeated names identify an undirected edge between two sentences.
A complete path joins the item spans to the mark spans. Missing links,
extra nodes, and competing chains return None. A successful parse does
not certify that a natural-language sentence has the assumed meaning.
"""
from collections import Counter
import re

from .policy import replace
from .heuristics import mechanical

FUNCTION = frozenset("a an the of in is are was were has that i my each at to by for with on as from and or then "
                     "but it those this these both me put gave two had did not match matches matched go went".split())
ITEMS = ("itemslotzero", "itemslotone")
MARKS = ("markslotzero", "markslotone")


def next_pair(row, pair):
    """Positions in this sentence measured from the canonical endpoint order."""
    if not all(row.count(w) == 1 for w in pair):
        return None
    return int(row.index(pair[0]) > row.index(pair[1]))


def graph(key, items, marks, signed=True):
    # Erase entire spans first. A word repeated inside an object description
    # is not a link. Periods in a description need not be delimiters.
    if any(x in key.lower() for x in ITEMS + MARKS):
        return None
    s = replace(replace(key, items, ITEMS), marks, MARKS).lower()
    nodes = [re.findall(r"\b[a-z]+\b", a) for a in re.split(r"[.!?]+", s) if a.strip()]
    if len(nodes) < 2:
        return None
    start = [i for i, row in enumerate(nodes) if next_pair(row, ITEMS) is not None]
    end = [i for i, row in enumerate(nodes) if next_pair(row, MARKS) is not None]
    if len(start) != 1 or len(end) != 1 or start == end:
        return None
    vocab = Counter(w for row in nodes for w in row if w not in FUNCTION)
    sets = [{w for w in row if vocab[w] == 2 and row.count(w) == 1} for row in nodes]
    here = start[0]
    seen = set()
    pairs = ITEMS
    result = 0
    while here not in seen:
        seen.add(here)
        row = nodes[here]
        edge = next_pair(row, pairs)
        if edge is None or row.count("not") not in (0, 2):
            return None
        result ^= edge ^ int(signed and row.count("not") == 2)
        if here == end[0]:
            if len(seen) != len(nodes):
                return None
            return result ^ next_pair(row, MARKS)
        candidates = [(i, tuple(sorted(sets[here] & words)))
                      for i, words in enumerate(sets) if i not in seen and sets[here] & words]
        if len(candidates) != 1 or len(candidates[0][1]) != 2:
            return None
        here, pairs = candidates[0]
        result ^= next_pair(row, pairs)
    return None


def links(e, signed=True):
    return graph(e.key, e.items, e.marks, signed)


def resolve(e, signed=True):
    x = links(e, signed)
    return mechanical(e) if x is None else x

