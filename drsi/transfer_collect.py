"""Versioned fix for unmarked interview inference, before either main seal.

The original reader is part of several other receipts and remains byte
identical. Only its inference schedule needs a correction. Group the two
dictionaries before asking for their items. Verify that the replacement is
otherwise byte-identical, including every prompt, checkpoint and argument.
The context covers one single-threaded command and restores the module when
it returns or raises. It does not wrap the engine, trainer, scoring or seals.
"""

from contextlib import contextmanager
import inspect
import itertools

from revisit import transfer
from revisit.transfer import LETTERS, Turn, local, margins, menu, policy, resolve, settings


def collect(engine,part,inputs):
    tag=part+'-plain'
    for name,weights_path in ({'base':None}|settings(engine.b)).items():
        engine.run(tag,name,[menu(t) for t in inputs],LETTERS,adapter=weights_path)
    engine.run(tag,'checklist',[menu(t).replace(policy.GOAL,policy.GOAL+' '+policy.CHECKLIST) for t in inputs],LETTERS)
    engine.run(tag,'target',[resolve(t,'target') for t in inputs])
    for i in (0,1):engine.run(tag,f'purpose-{i}',[resolve(t,i) for t in inputs],'ABC')
    selected=margins.selections(engine.b)
    need=set(margins.ANCHOR)|set(itertools.chain.from_iterable(selected.values()))
    markers=list(map(local,inputs))
    margins.generate(engine,tag,markers,need)
    # The one-turn free control never receives a menu.
    engine.run(tag,'speak',[policy.free(Turn(t.opening,t.response,())) for t in inputs],None,limit=100)


@contextmanager
def schedule():
    original = transfer.collect
    source = inspect.getsource(original)
    line = "{'base':None}|settings(engine.b)"
    assert source.count(line) == 1
    assert source.replace(line, "(" + line + ")") == inspect.getsource(collect)
    for key in collect.__code__.co_names:
        if key in globals():
            assert original.__globals__[key] is globals()[key]
    transfer.collect = collect
    try:
        yield
    finally:
        transfer.collect = original
