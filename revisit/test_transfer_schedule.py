"""CPU-only schedule proof for the unmarked data. Does not write columns."""

import json

from drsi.scope import unmarked_schedule, validate
from . import actor_control, margins, plain, seal, transfer
from .engine import MODELS, cached, checksum, column, identity, weights


class Schedule:
    def __init__(self, b):
        self.b = b
        self.calls = {}
        self.matches = {}
        self.plan = seal.axes(b, margins.selections(b))["test-plain"]
        self.policies = transfer.settings(b)

    def run(self, split, tag, prompts, alphabet='AB', adapter=None, limit=80, temp=0, trial=0):
        assert split == "dev-plain" and tag in self.plan and tag not in self.calls
        assert adapter == self.policies.get(tag)
        assert self.plan[tag] == (tag if adapter else None)
        assert len(prompts) == 768
        spec = dict(model=str(MODELS[self.b]), alphabet=alphabet, limit=1 if alphabet else limit,
                    temperature=temp, trial=trial, adapter=weights(adapter), digest=checksum(prompts),
                    renderer=identity('drsi/chat.py'), engine=identity('revisit/engine.py'), n=len(prompts),
                    unique=len(set(prompts)) if temp == 0 else len(prompts))
        self.calls[tag] = spec
        p = column(self.b, split, tag)
        if p.exists():
            assert spec == json.loads(p.with_suffix(".json").read_text())
            assert len(cached(self.b, split, tag)) == 768
            self.matches[tag] = identity(str(p))


def audit(b):
    validate()
    engine = Schedule(b)
    original = transfer.collect
    with unmarked_schedule():
        transfer.collect(engine, "dev", list(map(transfer.visible, plain.dataset("dev"))))
    assert original is transfer.collect
    assert set(engine.calls) | set(actor_control.names(b)) == set(engine.plan)
    assert set(engine.calls).isdisjoint(actor_control.names(b))
    assert list(engine.calls)[:7] == ["base", *engine.policies]
    print(b, len(engine.calls), len(engine.plan), "matching cached columns", list(engine.matches),
          "schedule", checksum(engine.calls), flush=True)
    return engine


def restoration():
    first = transfer.collect
    try:
        with unmarked_schedule():
            assert first is not transfer.collect
            raise ValueError("exercise restoration")
    except ValueError as e:
        assert str(e) == "exercise restoration"
    assert first is transfer.collect


if __name__ == "__main__":
    restoration()
    for size in (4, 8):
        audit(size)
