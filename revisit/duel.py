"""Single-pass object controls with and without updating the base."""
from itertools import product
import json
from . import fusion
from .engine import RUN,weights,column
from .make import load
from .record import public
from .search import SEEDS

METHODS=('grpo','sft')


def names(b):
    for arm,method,t in product(fusion.ARMS,METHODS,SEEDS):
        yield arm,f'{method}-{b}-{t}-{arm}'


def generate(engine,part):
    from .orbit import dataset
    for data,split in [(load(part),part),(dataset(part),part+'-orbit')]:
        turns=list(map(public,data))
        for arm,name in names(engine.b):
            f=RUN/'adaptation'/name/'done.json'
            if part!='test' and not f.is_file():
                print('Missing control',name,flush=True)
                continue
            stamp=json.loads(f.read_text())
            adapter=stamp['adapter']
            assert stamp['weights']==weights(adapter)
            engine.run(split,name,[fusion.question(t,arm).text for t in turns],adapter=adapter)


def predictions(b,split,turns):
    out={}
    for arm,name in names(b):
        if not column(b,split,name).is_file():continue
        method,_,seed,_=name.split('-')
        out[f'{arm}-{method}-{seed}']=fusion.predict(b,split,turns,arm,name)
    return out


def add_to(out,b,split,turns):
    from . import robust
    if column(b,split,'check-match').is_file() and all(
            (robust.ROOT/str(b)/f'{m}-{t}.json').is_file() for m,t in product(robust.OBJECTIVES,SEEDS)):
        learned=robust.predict(b,split,turns)
        if 'target' in out:assert out['target']==learned['target']
        out.update(learned)
    out.update(predictions(b,split,turns))
