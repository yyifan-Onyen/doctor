"""Two-token ShARC targets, always supervising the observed decision first.

An opposite label is appended iff the training prefix has a unique recorded
decision for each reply. Omitting it is implemented by ending the supervised
sequence, never by an end token. The student cannot see which evaluation
turns have a partner.
"""
from collections import Counter
from functools import lru_cache
from . import sharc as data, sharc_code as original
from .engine import checksum

ROOT = data.ROOT / "continuation"
TRUE = "observed"
PERM = "relinked"
ARMS = (TRUE, PERM)
N = 21890
ALTERNATIVES = 6670
LETTERS = data.LETTERS
MORE = LETTERS[:3]
SUFFIX = ("Return the action letter for the actual dialogue first. "
          "An optional second letter after a space gives the action if just "
          "the last reply had been the opposite.")


def prompt(turn):
    assert type(turn) is data.Turn
    if not turn.history:
        return original.prompt(turn, original.SINGLE)
    return original.DIRECTIONS + "\n\n" + original.body(turn, False) + "\n\n" + SUFFIX


def token_strings():
    return tuple(LETTERS) + tuple(" " + c for c in MORE)


@lru_cache(None)
def training(arm, trial):
    assert arm in ARMS and trial in data.TRIALS
    source = original.training(original.PAIRED if arm == TRUE else original.RANDOM, trial)
    out = []
    for row, ref in zip(data.records("train"), source, strict=True):
        turn = row.turn
        output = LETTERS[row.outcome]
        if turn.history:
            assert row.outcome < 3 and ref.role == turn.observed()
            pair = original.CELLS[original.ALPHABET.index(ref.output)]
            assert pair[ref.role] == row.outcome
            if ref.observations == 2:
                output += " " + MORE[pair[1-ref.role]]
            else:
                assert pair[1-ref.role] is None
        assert len(output.split()) == ref.observations
        out.append(original.Example(prompt(turn),output,ref.observations,ref.role))
    assert len(out) == N and sum(x.observations for x in out) == N+ALTERNATIVES
    return tuple(out)


def inventory(t):
    x,y = (training(a,t) for a in ARMS)
    for u,v in zip(x,y,strict=True):
        assert (u.output[0], u.role, u.observations, u.text) == (v.output[0], v.role, v.observations, v.text)
    assert Counter((u.output,u.role) for u in x)==Counter((v.output,v.role) for v in y)
    assert Counter((u.role,u.output[0]) for u in x if len(u.output)>1).keys()=={
        (side,c) for side in (0,1) for c in MORE
    }
    changed=sum(u.output!=v.output for u,v in zip(x,y,strict=True))
    assert 0<changed<ALTERNATIVES
    def collisions(rows):
        counts=Counter((r.text,r.output) for r in rows)
        frequency=Counter(r.text for r in rows)
        best=Counter()
        for (key,_),n in counts.items():
            best[key]=max(n,best[key])
        return sum(frequency.values())-sum(best.values())
    return dict(prompt=checksum([z.text for z in x]), distinct=len({z.text for z in x}),
                first=checksum([z.output[0] for z in x]), counts=dict(Counter(z.output for z in x)),
                labels=[checksum([r.output for r in z]) for z in (x,y)],changed=changed,
                complete=[collisions(z) for z in (x,y)])


if __name__ == "__main__":
    for t in data.TRIALS:
        z=inventory(t)
        print(t, z["distinct"], z["changed"], z["complete"], checksum(z))
