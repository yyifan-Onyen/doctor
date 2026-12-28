"""Development-only menu, reasoning and intervention probes."""
from . import margins,long_read


def run(engine,names):
    if 'margins' in names:
        from .closing import prepare as closing
        margins.run(engine)
        closing(engine,'dev')
        from . import induction
        induction.prepare(engine,'dev')
        induction.report(engine.b,'dev')
    if set(names)&{'notes','thinking'}:long_read.run(engine,names)
    if 'open' in names:
        from .open_interview import run as open_run
        open_run(engine,'dev')
    if 'transfer' in names:
        from .transfer import run as transfer
        transfer(engine,'dev')
    if 'orbit' in names:
        from .orbit import prepare
        prepare(engine,'dev')
    if 'duel' in names:
        from .duel import generate
        generate(engine,'dev')
    if 'robust' in names:
        from .orbit import dataset
        from .record import public
        from .robust import run as robust
        margins.generate(engine,'dev-orbit',list(map(public,dataset('dev'))))
        robust(engine,'dev')
    assert names and all(n in {'margins','notes','thinking','open','transfer','robust','orbit','duel'} for n in names)
