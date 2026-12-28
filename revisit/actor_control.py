"""The PPO menu control uses the same three displays as SFT and GRPO."""
import json

from . import fixed, plain, policy, transfer, orbit
from .engine import RUN, weights
from .make import load
from .record import LETTERS, public
from .search import SEEDS


def names(b):
    return [f'ppo-{b}-{t}' for t in SEEDS]


def generate(engine,split):
    rows=load(split)
    turns=list(map(public,rows))
    cases=[policy.menu(public(x),'base') for x in orbit.dataset(split)]
    alternative=[transfer.menu(transfer.visible(x)) for x in plain.dataset(split)]
    for tag in names(engine.b):
        folder=RUN/'adaptation'/tag
        training=json.loads((folder/'done.json').read_text())
        assert training['feedback']==32768 and training['optimizer_updates']==256
        adapter=training['adapter']
        assert training['weights']==weights(adapter)
        fixed.pre(engine,split,turns,'base','',path=adapter,tag=tag)
        fixed.post(engine,split,turns,adapter,tag='end-'+tag)
        engine.run(split+'-orbit',tag,cases,LETTERS,adapter=adapter)
        engine.run(split+'-plain',tag,alternative,LETTERS,adapter=adapter)
