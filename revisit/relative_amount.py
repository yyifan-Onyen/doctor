"""Prediction features for learning a comparison from action feedback.

Use the ordering of two numbers without assigning a direction to any word.
E.g., the feature for 'longer' is positive when the alphabetically first
mark was mentioned with the larger number, negative when it was mentioned
with the smaller, and missing if there is no unambiguous pair of numbers.
Nothing here consumes labels, a menu, a section of reasons or a key.
"""
from collections import Counter
from dataclasses import dataclass
import re

import numpy as np

from . import local_vote

NUM = re.compile(r"(?<!\w)(\d+)(?::(\d{2}))?(?!\w)")
DESIGNS = {
    # Account features. Every training run also uses the fixed three
    # account questions once to obtain the original single reward.
    "span": ("window", "model"),
    "words": ("window", "rank"),
    "rank": ("window", "model", "rank"),
    "abs": ("window", "model", "unsigned"),
}


def words(text, marks):
    masked = re.sub(r"\b(?:"+"|".join(re.escape(x) for x in marks)+r")\b", "@", text.lower())
    assert masked.count("@") == 2
    digits = NUM.findall(masked)
    if len(digits) != 2 or len({bool(m) for _,m in digits}) != 1:
        return {}
    (p, m), (q, n) = digits
    a = int(p) * 60 + int(m or 0)
    b = int(q) * 60 + int(n or 0)
    if a == b or m and (int(m) >= 60 or int(n) >= 60):
        return {}
    lex = tuple(re.findall(r"[a-z]+|[.,;!?@#]", NUM.sub("#", masked)))
    positions = [re.search(r"\b"+re.escape(x)+r"\b", text.lower()).start() for x in marks]
    direction = 1 if positions[0] < positions[1] else -1
    result = {k:direction * count for k,count in Counter(local_vote.ngrams(lex)).items()}
    return {k:(v if a > b else -v) for k,v in result.items()}


@dataclass(frozen=True)
class Input:
    order: int
    scores: tuple
    window: dict
    rank: dict

    def __post_init__(self):
        assert self.order in (0, 1) and len(self.scores) == 3
        assert all(0 < abs(z) <= 1 for z in self.scores)


def sample(account, marks, scores):
    order = int(re.search(r"\b"+re.escape(marks[0])+r"\b", account.lower()).start() >
                re.search(r"\b"+re.escape(marks[1])+r"\b", account.lower()).start())
    window = local_vote.words(account, marks)[0]
    return Input(order, tuple(scores), window, words(account, marks))


def kernels(reference, observations):
    n = len(reference)
    def gram(feature):
        rows = local_vote.l2_features([feature(z) for group in (reference, observations) for z in group])
        return (rows[n:] @ rows[:n].T).toarray()
    def scores(x):
        return np.asarray([z.scores for z in x])
    # The ablation removes the magnitude ordering while keeping the
    # indicator of a numerical input, with the sign of the first mention.
    def unsigned(x):
        return {k:(1 - 2*x.order) * abs(v) for k,v in x.rank.items()}
    return {"model": scores(observations) @ scores(reference).T,
            "window": 9 * gram(lambda x:x.window),
            "rank": 16 * gram(lambda x:x.rank), "unsigned": 16 * gram(unsigned)}


def combine(matrix, name):
    return sum(matrix[k] for k in DESIGNS[name])


def choose(z, order):
    if abs(z) <= 1.e-10:
        return order
    return int(z < 0)


def decode(matrix, model, examples):
    beta = np.asarray(model["dual"])
    scores = combine(matrix, model["name"]) @ beta
    return [choose(v, x.order) for v,x in zip(scores, examples, strict=True)]


def test():
    marks = ("blue", "red")
    scores = (1.,-.5,.2)
    examples = [
        "I spent 78 seconds on blue and 8 on red. I revisited the one that got more time.",
        "I spent 2 seconds on blue and 17 on red. I revisited the one that got more time.",
        "I first saw blue at 8:55 and red at 9:01. I chose the later one.",
        "There was no quantity for blue. I chose red.",
        "I saw red at 9:36 but I did not see blue a second time.",
        "The numbers were 9 and 9, for blue and red.",
    ]
    xs = [sample(z, marks, scores) for z in examples]
    assert [bool(x.rank) for x in xs] == [True, True, True, False, False, False]
    assert all(xs[1].rank[k] == -v for k,v in xs[0].rank.items())
    assert all(a < 0 for a in xs[2].rank.values())
    flip = lambda x:x.replace("red","other").replace("blue","red").replace("other","blue")
    ys = [sample(flip(z), marks, [-t for t in scores]) for z in examples]
    for x,y in zip(xs,ys,strict=True):
        assert x.order != y.order
        for a,b in ((x.window,y.window),(x.rank,y.rank)):
            assert a == {k:-v for k,v in b.items()}
    original = kernels(xs,xs)
    swapped = kernels(xs,ys)
    rng = np.random.default_rng(741)
    for method in DESIGNS:
        g = combine(original,method)
        assert np.allclose(g,g.T) and np.linalg.eigvalsh(g).min() > -1.e-12
        assert np.allclose(-g,combine(swapped,method))
        for coefs in (np.zeros(len(xs)), *rng.normal(size=(12,len(xs)))):
            m = dict(dual=coefs, name=method)
            assert decode(original,m,xs) == [1-x for x in decode(swapped,m,ys)]
    print("Checked clock and duration rankings, missing numbers, exchange, ties and kernels")


if __name__ == "__main__":
    test()
