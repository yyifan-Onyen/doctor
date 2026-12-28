"""Verify the sensitivity analysis against the original local receipts.

The portable replay needs only close_bounds.py, close_margin.py and the
original analysis archive. This second audit verifies additional local files.
"""
import argparse
from pathlib import Path
import os
import tempfile
import subprocess
import zipfile

import numpy as np

from . import close_margin as audit, close_bounds as solver, fixed, measure, seal, engine

ROOT = Path(os.environ['OUT']) / 'closing-sensitivity'
ORIGIN = Path(os.environ['OUT']) / 'replication' / 'test' / audit.ORIGINAL
ARCHIVE = ORIGIN / 'LastQuestion-analysis.zip'
STAMP = "db388c7ee0ca79301010f429e03e16035ccddb8689e9312c963bd15e0ab6b023"


class Intercept:
    def __init__(self, b):
        self.b = b

    def run(self, part, tag, prompts, alphabet, adapter):
        assert part == 'test' and tag == 'end' and adapter is None
        path = engine.column(self.b,part,tag).with_suffix('.json')
        spec = seal.read(path)
        assert spec['digest'] == engine.checksum(prompts)
        assert spec['alphabet'] == alphabet == audit.LETTERS
        assert spec['n'] == len(prompts)
        return prompts


def verify():
    solver.tests()
    assert tuple(measure.SEEDS) == (27,37,47)
    assert all(seal.finished(b) for b in audit.SIZES)
    status, = ORIGIN.glob("offline-*.json")
    report = seal.read(status)
    assert report["clean"] and report["integrity_rejection"] and report["package"] == audit.ORIGINAL
    data, posts, readers = audit.load(ARCHIVE)
    rows = measure.load("test")
    assert len(data) == len(rows) == 4096
    for i, (a,r) in enumerate(zip(data, rows, strict=True)):
        assert a == {k: r[k] if k != "source" else i//4 for k in a}
    output = audit.results(ARCHIVE)
    assert audit.fingerprint(output) == STAMP
    for b in audit.SIZES:
        obj = output["models"][str(b)]
        prompts = fixed.post(Intercept(b),'test',list(map(fixed.public,rows)))
        required = [prompts[2*t+r["truth"]] for t,r in enumerate(rows) if r['truth']<2]
        assert len(set(required)) == len(required) == obj["questions"]
        post = engine.cached(b,"test","end")
        assert posts[b] == [a["text"] for a in post]
        trial = []
        for arm in audit.ARMS:
            hits = []
            for seed, packed in zip(measure.SEEDS,readers[b][arm],strict=True):
                file = engine.RUN/"analysis"/"test"/str(b)/f"{arm}-{seed}.json"
                archive = seal.read(file)
                preds = archive["decisions"]
                summary = measure.summarize(rows,preds,post)
                assert summary == archive
                assert packed["letters"] == "".join(audit.LETTERS[x] if 0<=x<6 else "-" for x in preds)
                hits.append([g['joint'] for g in summary['groups']])
            trial.append(np.asarray(hits))
        d = np.asarray(obj['input']['d'])
        m = np.asarray(obj['input']['needed'])
        assert np.array_equal((trial[0]-trial[1]).sum(0),d)
        # No restriction on the closing error count. Includes k=0 and k=M.
        fixed_sum = int(d[m==0].sum())
        lower = fixed_sum+int(np.minimum(d[m>0],0).sum())
        upper = fixed_sum+int(np.maximum(d[m>0],0).sum())
        assert lower == min(obj["low"]) and upper == max(obj["high"])
        # Exhibit policies attaining each endpoint through the original grader.
        for side, mask in enumerate(((m>0)&(d>0), (m>0)&(d<0))):
            answers = list(post)
            for i,r in enumerate(rows):
                g = r["truth"]
                if g<2:
                    action = g+4 if not mask[i//4] else g+2
                    answers[2*i+g] = {"text":audit.LETTERS[r["ids"].index(action)]}
            net = 0
            for sign, name in zip((1,-1),audit.ARMS,strict=True):
                for one in readers[b][name]:
                    pred = [audit.LETTERS.find(x) for x in one["letters"]]
                    scores = measure.summarize(rows,pred,answers)
                    net += sign*sum(g["full"] for g in scores["groups"])
            assert net == (lower,upper)[side]
        print(b,len(required),"distinct prompts, sharp limits",lower,upper,"archive",STAMP)
    seal.commit(ROOT/"audit.json",output)
    audit.summarize(output)


def package():
    import sys
    assert audit.fingerprint(seal.read(ROOT/"audit.json")) == STAMP
    body = f"""# Common final policy

Run with Python 3.11 and NumPy. No GPU, model, prompt service or training files are needed.
Place the original LastQuestion-analysis.zip in this directory. Its SHA-256 is
{audit.ORIGINAL}.

    python close_bounds.py
    python close_margin.py LastQuestion-analysis.zip --expect {STAMP}

Do not disable assertions. The script reads recorded decisions, recomputes
source scores and checks the extremal allocations. Rates and bounds are
percentage point differences, whole-set ranking minus individual ranking.
The table gives sharp finite-sample ranges, not sampling intervals. The
random column is a reference mean given uniformly placed mistakes. The
original ZIP is read as data only. No member of it is executed or extracted.
"""
    sources = {name: (Path(__file__).parent/name).read_bytes()
               for name in ("close_bounds.py","close_margin.py")}
    sources["README.md"] = body.encode("utf8")
    with tempfile.TemporaryDirectory(dir=ROOT) as work:
        out = Path(work)/"downstream.zip"
        with zipfile.ZipFile(out,"w") as z:
            for name, data in sorted(sources.items()):
                file = zipfile.ZipInfo(name, (2025,1,1,0,0,0))
                file.external_attr = 0o100644 << 16
                z.writestr(file, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        with zipfile.ZipFile(out) as z:
            assert sorted(z.namelist()) == sorted(sources) and z.testzip() is None
            for name in sources:
                assert z.read(name) == sources[name]
                (Path(work)/name).write_bytes(z.read(name))
        env = dict(os.environ)
        env.pop("PYTHONPATH",None)
        env.update(PYTHONDONTWRITEBYTECODE="1",CUDA_VISIBLE_DEVICES="")
        check = subprocess.run([sys.executable,"close_margin.py",str(ARCHIVE),"--expect",STAMP],
                               cwd=work,env=env,capture_output=True,text=True,check=True)
        assert check.stdout.splitlines()[-1] == STAMP
        digest = engine.identity(out)
        dest = ROOT/f"downstream-{digest}.zip"
        if not dest.exists():
            os.link(out,dest)
        assert engine.identity(dest) == digest
        print("Portable audit passed",dest.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step",choices=["verify","package"])
    args = parser.parse_args()
    (verify if args.step == "verify" else package)()

