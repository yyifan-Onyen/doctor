"""Exhaustive small-sentence checks. All inputs use anonymous term names."""
from itertools import permutations
from . import connector as c


def tests():
    assert c.decode("red before blue.", ("the list", "the book"), ("red", "blue")) is None
    left, right = ("the ticket", "the clock"), ("pink", "yellow")
    key = "The clock has dove, the ticket has sky. The sky is pink and the dove is yellow."
    assert c.decode(key, left, right) == (("dove", "sky"), 0)
    assert c.decode(key, left[::-1], right) == (("dove", "sky"), 1)
    assert c.decode(key, left, right[::-1]) == (("dove", "sky"), 1)
    assert c.decode(key, left[::-1], right[::-1]) == (("dove", "sky"), 0)
    assert c.decode(key + " More.", left, right) is None
    attempts = checked = conflicts = 0
    for u in permutations(range(5)):
        a = c.Clause(u[:2], dict(zip("xyz", u[2:], strict=True)))
        for v in permutations(range(5)):
            b = c.Clause(v[:2], dict(zip("xyz", v[2:], strict=True)))
            edges = (a, b)
            for mode in ("short", "agree"):
                attempts += 1
                base = c.identify(edges, mode, False)
                ok = c.identify(edges, mode)
                if not ok:
                    if base:
                        conflicts += 1
                        p, _ = base
                        assert any(c.choose(c.swap(edges, p, bits), mode) != p for bits in c.CHANGES)
                    continue
                checked += 1
                assert base == ok
                p, value = ok
                for bits in c.CHANGES:
                    changed = c.swap(edges, p, bits)
                    expected = (p, value ^ bits[0] ^ bits[1])
                    assert c.identify(changed, mode) == expected
                    assert c.identify(changed[::-1], mode) == expected
    assert checked > 0 and conflicts > 0
    print(attempts, "possible decisions", checked, "stable", conflicts, "excluded by the check")


if __name__ == "__main__":
    tests()
