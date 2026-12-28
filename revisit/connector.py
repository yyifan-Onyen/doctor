"""Find two intermediate names from two sentences and endpoint spans.

The algorithm needs no candidate vocabulary for the middle pair. It is
blind to the identity of the original key, other cases and model outputs.
For an accepted pair it checks that exchanging its words in either or
both sentences leads to the same selected pair. This check guarantees an
action change for the selected exchange, not recovery of the intended link.
"""
from collections import Counter
from dataclasses import dataclass
from itertools import combinations, product
import re

from .link_join import IGNORE
from .policy import replace

SLOTS = ("endpointzero", "endpointone")
CHANGES = tuple(product((0, 1), repeat=2))


@dataclass(frozen=True)
class Clause:
    # Coordinates count a whole endpoint, even a multiword noun, as one unit.
    position: tuple
    words: dict

    def distance(self, pair):
        left = sorted(self.position)
        right = sorted(self.words[x] for x in pair)
        return sum((p - q) ** 2 for p, q in zip(left, right, strict=True))

    def direction(self, pair):
        return int((self.position[0] < self.position[1]) != (self.words[pair[0]] < self.words[pair[1]]))

    def exchange(self, names):
        a, b = names
        d = dict(self.words)
        d[a], d[b] = d[b], d[a]
        return Clause(self.position, d)


def clause(text, pair, stop):
    if any(x in text.lower() for x in SLOTS):
        return
    t = replace(text.lower(), pair, SLOTS)
    words = re.findall(r"\b[a-z]+\b", t)
    counts = Counter(words)
    if any(counts[a] != 1 for a in SLOTS):
        return
    pos = tuple(words.index(a) for a in SLOTS)
    terms = {w: i for i, w in enumerate(words) if counts[w] == 1 and w not in stop and w not in SLOTS}
    return Clause(pos, terms)


def prepare(key, items, marks, filtered=True):
    parts = key.lower().rstrip(".").split(". ")
    if len(parts) != 2:
        return
    result = []
    for order in (parts, parts[::-1]):
        a, b = (clause(s, t, IGNORE if filtered else frozenset())
                for s, t in zip(order, (items, marks), strict=True))
        if a and b:
            result.append((a, b))
    if len(result) == 1:
        return result[0]


def choose(edges, scheme):
    assert scheme in ("unique", "short", "agree")
    a, b = edges
    pairs = list(combinations(sorted(set(a.words) & set(b.words)), 2))
    if not pairs:
        return
    if len(pairs) == 1:
        return pairs[0]
    if scheme == "unique":
        return
    distances = [[c.distance(pair) for pair in pairs] for c in edges]
    total = [sum(z) for z in zip(*distances, strict=True)]
    if total.count(min(total)) != 1:
        return
    j = total.index(min(total))
    if scheme == "agree" and any(x[j] != min(x) or x.count(min(x)) != 1 for x in distances):
        return
    return pairs[j]


def act(edges, pair):
    a, b = edges
    return a.direction(pair) ^ b.direction(pair)


def swap(edges, pair, bits):
    return tuple(c.exchange(pair) if flag else c for c, flag in zip(edges, bits, strict=True))


def identify(edges, scheme="short", check=True):
    if not edges:
        return
    pair = choose(edges, scheme)
    if not pair:
        return
    guess = act(edges, pair)
    if check:
        for bits in CHANGES[1:]:
            changed = swap(edges, pair, bits)
            if choose(changed, scheme) != pair:
                return
            assert act(changed, pair) == guess ^ bits[0] ^ bits[1]
    return pair, guess


def decode(key, items, marks, scheme="short", check=True, filtered=True):
    """Return None for an abstention, else an unordered pair and its implied bit."""
    return identify(prepare(key, items, marks, filtered), scheme, check)
