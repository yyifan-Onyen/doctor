"""Read the replay receipts without importing a GPU framework."""
import argparse
import json
from .engine import RUN, identity
from .seal import commit


def load(path):
    return json.loads(path.read_text())


def check(b):
    expected = {"micro": 8 if b == 4 else 4, "forward":64}
    folder=RUN/"ppo-check"
    ck = folder/f"idx3-{b}.json"
    standard=load(folder/f"c-{b}.json")
    z=load(ck)
    assert z["n"]==192 and z["replay_samples"]==64
    assert all(z[k]==v for k,v in expected.items())
    assert all(identity(k)==v for k,v in z["program"].items())
    assert z["parity"]==[[0.,0.,0]]*8
    roots=[RUN/"adaptation"/f"ppo-{b}-27-checkidx3-{s}" for s in ("full","resume")]
    x,y=[load(p/"done.json") for p in roots]
    assert x["initial"]==y["initial"] and x["policy"]==y["policy"]==z["match"]
    assert all(x["policy"][k]!=x["initial"][k] for k in ("policy","value"))
    assert x["optimizer_updates"]==y["optimizer_updates"]==6 and y["restored"]==2
    assert identity(roots[0]/"draw-002.json")==identity(roots[1]/"draw-002.json")==z["episode"]
    clipped=[float(r["policy/clipfrac_avg"]) for r in x["history"]]
    assert 0 < max(clipped) <= 1
    raw = dict(receipt=identity(ck),size=b,positive=z["reward_sum"],
               last_samples=z["replay_samples"],max_clipped=max(clipped),peak_gib=z["peak"],
               elapsed=z["elapsed"],dense=standard["elapsed"],**expected)
    print(raw)
    commit(folder/f"one-action-{b}.json",raw)


def details(folder,spec,done,b):
    note = load(RUN/"ppo-check"/f"idx3-{b}.json")
    assert spec['parameters']['program']==note['program']
    assert all(identity(p)==v for p,v in note['program'].items())
    assert all(spec['parameters'][k]==note[k] for k in ('micro','forward'))
    assert done['optimizer_updates']==256 and done['steps']==128
    index=[load(p) for p in folder.glob('index-*.json')]
    memo=[load(p) for p in folder.glob('memo-*.json')]
    assert memo and index and all(v['prompts']==1280 for v in index)
    assert all(0<z["unique_prefix_and_width"]<=z["lookups"] for z in memo)
    return dict(prefix_table_seconds=sum(z['seconds'] for z in index),
                restored=done["restored"],attempts=len(index),frozen_features=memo)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument("sizes",type=int,nargs="+",choices=(4,8))
    for size in p.parse_args().sizes:
        check(size)
