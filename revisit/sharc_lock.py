"""Public ShARC test barrier.

The branch design is already locked before any training. The final seal
also requires every trial, all 76 development columns, the full analysis,
and the separately specified calibration baselines. The two studies have
distinct inputs and artifacts. No synthetic test records are read here.
"""
import argparse
from functools import lru_cache
from itertools import product

from drsi import sharc_eval as ev, sharc_sft as sft
from . import sharc as data, sharc_plan as plan, sharc_code as code, sharc_results as results
from .engine import checksum, identity
from .seal import commit, read

TARGET = data.ROOT / 'sealed.json'


def paths(b,t,m):
    run, weight = sft.paths(b,t,m)
    return run/'begun.json', run/'done.json', weight/'trainer_state.json'


def complete():
    keys = {}
    for b, t, m in product(data.SIZES, data.TRIALS, code.ARMS):
        begin, done, hist = paths(b,t,m)
        v = read(begin)
        assert v['board'] in {4,5,6,7} and len(v['uuid']) >= 32
        train = read(done)
        spec = sft.run_spec(b,t,m,10 if b==4 else 5)
        assert v['info'] == spec and train['start']==checksum(v)
        assert train['history']==identity(hist)
        adapter = ev.adapter(b,t,m)
        keys[sft.name(b,t,m)] = dict(begin=identity(begin), done=identity(done),
                                     weights=train['weights'], history=train['history'],
                                     config=identity(adapter/'adapter_config.json'))
    assert len(keys)==24
    return keys


def fixed():
    claim = plan.check()
    trainings = complete()
    columns = {}
    for b, m, t, view in results.jobs():
        _, _, sig = ev.columns(b,'dev',m,t,view)
        columns[results.index(b,m,t,view)] = sig
    report = read(results.file("dev"))
    assert len(columns)==76 and not report["sanity"]
    assert {k:v['columns'] for k,v in report['receipt'].items()}==columns
    assert checksum(report['registered'])==checksum(results.registry())
    assert report['part']=='dev' and len(report['signals'])==92
    from . import sharc_calibration as plus
    extra = plus.verify()
    return dict(core=claim, additions=extra, weights=trainings, dev=columns,
                development=identity(results.file("dev")), barrier=identity(__file__),
                spec=checksum(results.registry()),
                methods=list(plan.policy.NAMES), seeds=list(data.TRIALS))


def register():
    assert not TARGET.exists()
    assert not (data.ROOT/'scores'/'test').exists()
    assert not (plan.surface.ROOT/'test').exists()
    assert not results.file('test').exists()
    record = fixed()
    commit(TARGET,record)
    return verify()


@lru_cache(None)
def verify():
    if not TARGET.is_file():
        raise PermissionError("The ShARC analysis plan, all weights and all development inputs must be pinned.")
    obj = fixed()
    assert checksum(read(TARGET))==checksum(obj)
    return checksum(obj)


def test():
    assert not TARGET.exists()
    for deliver in (lambda: data.records('test'), lambda: ev.inputs("test", "direct", "ordinary")):
        try:
            deliver()
        except PermissionError:
            continue
        raise AssertionError('missing test barrier')
    print('Closed', plan.check(),len(list(results.jobs())),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("test","register","verify"))
    args=parser.parse_args()
    if args.action=="test":
        test()
    else:
        print({"register":register,"verify":verify}[args.action]())
