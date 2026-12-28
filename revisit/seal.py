"""Freeze development choices and enforce the scope of the last-question test.

Two independent size records, no selection on test. The same fixed list is
required at both sizes. The final analysis reads only complete test blocks.
A lock or completion receipt is published by link, never overwritten.
"""
import argparse
from functools import lru_cache
import itertools
import json
import os
from pathlib import Path
from . import baselines, duel, fixed, fusion, long_read, margins, open_interview
from . import orbit, policy, robust, transfer, actor_control, closing
from .engine import RUN, MODELS, column, identity, weights, checksum
from .make import load, RESULTS
from .record import public, LETTERS
from .search import SEEDS, LIMIT, SIZES

ROOT = RUN / "registry"
CODE = ("drsi/chat drsi/scope drsi/last_question drsi/binary_scope drsi/interview_panel "
        "drsi/ppo_callbacks drsi/ppo_blocks drsi/ppo_control drsi/ppo_replay drsi/ppo_assess drsi/decision_state drsi/ppo_state").split()
READERS = ("make engine record policy fixed controls heuristics strong_rules screen search "
           "baselines playbook open_interview panel panel_result long_read margins "
           "orbit fusion robust duel plain transfer measure cancellation seal actor_control "
           "lineage stability validation probe product human ballot experts cover closing expenditure frontier timing aggregate induction bounded sensitivity ppo_evidence rankings rank_range").split()


def read(path):
    return json.loads(path.read_text())


def commit(path, record):
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(record, sort_keys=True, ensure_ascii=False, indent=2) + "\n")
        try:
            os.link(tmp, path)
        except FileExistsError:
            pass
        finally:
            tmp.unlink()
    if checksum(read(path)) != checksum(record):
        raise RuntimeError(f"Registered file differs: {path}")


def digest(paths):
    return {str(p): identity(str(p)) for p in sorted(paths)}


def checkpoint(model):
    files = sorted(p for p in model.iterdir() if p.is_file() and
                   p.suffix in ('.json', '.safetensors', '.txt', '.model'))
    assert files and any(p.suffix == '.safetensors' for p in files)
    return {p.name: dict(size=p.stat().st_size, mtime=p.stat().st_mtime_ns,
                         sha256=identity(str(p))) for p in files}


def save_models():
    from .panel import MODELS as reviewers
    for name, model in list(MODELS.items()) + [
        (k, MODELS[4].parent / v) for k, v in reviewers.items()
    ]:
        m = checkpoint(model)
        commit(ROOT / f"checkpoint-{name}.json", m)
        print(name, sum(v['size'] for v in m.values()), checksum(m), flush=True)


def attest(name):
    from .panel import MODELS as reviewers
    model = MODELS[name] if name in MODELS else MODELS[4].parent / reviewers[name]
    stamp = ROOT / f"checkpoint-{name}.json"
    for fname, info in read(stamp).items():
        p = model / fname
        if (p.stat().st_size, p.stat().st_mtime_ns) != (info["size"], info["mtime"]):
            raise RuntimeError(f"Checkpoint changed since initial read: {p}")
    return stamp


def core(b):
    return [f"{m}-{b}-{s}" for m, s in itertools.product(("sft", "grpo"), SEEDS)]


def outputs(b):
    from . import lineage, stability, validation, product, cover, aggregate, induction
    yield stability.filename(b)
    yield RUN / "bounded" / "dev.json"
    yield induction.filename(b)
    yield induction.ROOT / "dev" / f"{b}.json"
    for branch, mode, trial in itertools.product(aggregate.ARMS, aggregate.OBJECTIVES, SEEDS):
        yield aggregate.filename(b, branch, mode, trial)
    for branch in aggregate.ARMS:
        yield aggregate.ROOT / "dev" / str(b) / f"{branch}.json"
    for branch, mode, trial in itertools.product(cover.BRANCHES, cover.MODES, SEEDS):
        yield cover.output(b, branch, mode, trial)
    yield cover.ROOT / "dev" / f"{b}.json"
    yield closing.FOLDER / "dev" / f"{b}.json"
    yield RUN / "frontier" / f"stopping-{b}.json"
    yield validation.filename(b)
    yield validation.ROOT / f"{b}-original.json"
    for phase in ("fit", "screen", "confirm", "dev", "test", "overlap"):
        yield lineage.HERE / f"{phase}.json"
    for name in ("entry.json", "plain/test.json", "diagnostics/positions.json", "ranks/design.json"):
        yield RUN / name
    for s in SEEDS:
        for method in ("evidence-paired", "evidence-hidden", "prompt-paired"):
            yield RUN / "search" / str(b) / f"{method}-{s}.json"
        for method in baselines.OPTIMIZERS:
            yield baselines.ROOT / str(b) / f"{method}-{s}" / "result.json"
        for method in ("paired", "hidden"):
            yield margins.ROOT / str(b) / f"{method}-{s}.json"
        for method in robust.OBJECTIVES:
            yield robust.ROOT / str(b) / f"{method}-{s}.json"
        for objective in product.MODES:
            yield product.filename(b, objective, s)
    yield RUN / "search" / str(b) / "single.json"
    for size in SIZES:
        for version in ("c", "idx3", "one-action"):
            yield RUN / "ppo-check" / f"{version}-{size}.json"
    for name in core(b) + actor_control.names(b) + [stem for _, stem in duel.names(b)]:
        yield RUN / "adaptation" / name / "spec.json"
        yield RUN / "adaptation" / name / "done.json"
    yield column(b, "fit", "base")
    yield column(b, "fit", "base").with_suffix(".json")


def axes(b, selected):
    """Every evaluation column and its training run, if any."""
    from . import induction
    hints = set(itertools.chain.from_iterable(selected.values()))
    strict = {margins.name(j) for j in hints | set(margins.ANCHOR)}
    common = {"base", "checklist"} | {policy.tag(*x) for x in policy.ALL_VIEWS}
    common |= {fusion.label(x) for x in fusion.ARMS} | {"check-" + a for a in fusion.KEYS}
    full_readings = {margins.name(i) for i in range(margins.COUNT)}
    full = common | full_readings | set(fixed.DIRECT) | {
        "note", "open-base", "open-cue-0", "open-cue-1", "final-cue-0", "final-cue-1",
        "final-base", "end", "thinking", "legal-0", "legal-1", "target-1"
    }
    full |= set(closing.TAGS)
    full |= {induction.EXPLANATION} | {name for _, _, name in induction.tags()}
    full |= {f"rotate-{i}" for i in range(1, 6)}
    full |= {f"{s}-{i}" for i in long_read.REPEATS for s in ("reason-long", "reason-choice")}
    full |= {f"{s}-{i}" for i in SEEDS for s in ("bm25", "prompt", *baselines.OPTIMIZERS)}
    plain = {"base", "checklist", "target", "speak", "purpose-0", "purpose-1"} | strict
    blank = dict.fromkeys
    plan = {
        "test": blank(full),
        "test-orbit": blank(common | full_readings),
        "test-plain": blank(plain)
    }
    for name in core(b):
        for split in plan:
            plan[split][name] = name
        for prefix in ("end-", "open-", "final-"):
            plan["test"][prefix + name] = name
    for name in actor_control.names(b):
        for split in plan:
            plan[split][name] = name
        plan["test"]["end-" + name] = name
    for _, name in duel.names(b):
        for split in ("test", "test-orbit"):
            plan[split][name] = name
    return plan


def code():
    files = [Path(x + ".py") for x in CODE] + [Path("revisit") / (x + ".py") for x in READERS]
    files.append(Path("drsi/ppo_batch.sh"))
    return digest(files)


def audit(b):
    from drsi.scope import validate
    validate()
    assert __debug__ and b in SIZES
    plan = axes(b, margins.selections(b))
    files = [RESULTS / 'manifest.json', attest(b), attest('mistral'), attest('oss120')]
    adapters = {}
    for f in outputs(b):
        files.append(f)
        if f.suffix != ".json":
            continue
        a = read(f)
        if 'feedback' in a:
            assert 0 < a['feedback'] <= LIMIT, f
        if f.name == "done.json":
            assert a["steps"] == 128 and a["feedback"] == LIMIT, f
            assert weights(a["adapter"]) == a["weights"], f
            adapters[f.parent.name] = {k: a[k] for k in ("adapter", "weights")}
    assert len(adapters) == 21
    # The developer cannot open a new test condition without an earlier
    # completed development column using the same model and decoding.
    templates = {}
    for split, tags in plan.items():
        templates[split] = {}
        for tag, name in tags.items():
            p = column(b, split.replace("test", "dev"), tag)
            m = p.with_suffix(".json")
            row = read(m)
            assert p.is_file() and sum(1 for _ in p.open()) == row['n'], p
            assert row.get('adapter', 'base') == (adapters[name]['weights'] if name else 'base'), p
            files.extend([m, p])
            templates[split][tag] = {k: v for k, v in row.items()
                                      if k not in ("n", "digest", "unique")}
    return dict(code=code(), data=digest(files), plan=plan, models=adapters,
                templates=templates, size=b, seeds=SEEDS, budget=LIMIT,
                primary=["paired", "hidden", "joint", "full", "unsupported"])


def register(b):
    path = ROOT / f"seal-{b}.json"
    if not path.exists():
        assert not any((RUN / "columns" / str(b)).glob("test*/*")), "Existing test outputs"
    record = audit(b)
    commit(path, record)
    print(b, "sealed", checksum(record), {s: len(x) for s, x in record["plan"].items()})


@lru_cache(maxsize=2)
def registry(b):
    obj = read(ROOT / f"seal-{b}.json")
    assert __debug__ and checksum(audit(b)) == checksum(obj)
    return obj


def authorize(b, split, tag, adapter):
    obj = registry(b)
    name = obj["plan"][split][tag]
    if name is None:
        assert adapter is None
    else:
        spec = obj["models"][name]
        assert str(adapter) == spec["adapter"] and weights(adapter) == spec["weights"]


def receipt(b):
    obj = registry(b)
    n = len(load("test"))
    assert n == 4096
    follow = sum(x["truth"] < 2 for x in load("test"))
    files = []
    for split, tags in obj["plan"].items():
        products = {p.stem for p in column(b, split, "base").parent.glob("*.jsonl")}
        assert products == set(tags), (split, products ^ set(tags))
        for tag in tags:
            p = column(b, split, tag)
            meta = p.with_suffix(".json")
            spec = read(meta)
            assert all(spec[k] == v for k, v in obj["templates"][split][tag].items()), p
            count = follow if tag.startswith("final-") else n * (4 if split == "test-orbit" else
                        2 if tag == "end" or tag.startswith("end-") else 1)
            if tag in closing.TAGS:
                assert split == "test"
                count = len(closing.tasks(split))
            assert spec["n"] == count == sum(1 for _ in p.open()), p
            files.extend([p, meta])
    return dict(seal=checksum(obj), files=digest(files))


@lru_cache(maxsize=2)
def finished(b):
    doc = read(ROOT / f"complete-{b}.json")
    if checksum(receipt(b)) != checksum(doc):
        raise ValueError("Completed evaluation differs from sealed record")
    return True


def authorize_panel(model, phases):
    assert phases and set(phases) <= {"source", "review"}
    assert model in ("mistral", "oss120")
    attest(model)
    for b in SIZES:
        finished(b)


def run(engine):
    from drsi.scope import selected
    from . import induction
    b = engine.b
    assert registry(b)["size"] == b and engine.window >= 4096
    split = "test"
    turns = list(map(public, load(split)))
    fixed.prepare(engine, split)
    for name in fixed.DIRECT:
        fixed.pre(engine, split, turns, name)
    selected(engine, split)
    for name, adapter in open_interview.settings(b).items():
        fixed.pre(engine, split, turns, "base", "", path=adapter, tag=name)
        fixed.post(engine, split, turns, adapter, tag="end-" + name)
        engine.run(split, "open-" + name, [policy.free(t) for t in turns],
                   None, adapter=adapter, limit=100)
    for method, seed in itertools.product(baselines.OPTIMIZERS, SEEDS):
        tag = f"{method}-{seed}"
        result = read(baselines.ROOT / str(b) / tag / "result.json")
        engine.run(split, tag, baselines.prompts(turns, method, result["note"]), LETTERS)
    margins.generate(engine, split, turns)
    orbit.prepare(engine, split)
    margins.generate(engine, split+"-orbit", list(map(public, orbit.dataset(split))))
    robust.run(engine, split)
    duel.generate(engine, split)
    actor_control.generate(engine, split)
    open_interview.run(engine, split)
    transfer.run(engine, split)
    closing.prepare(engine, split)
    induction.prepare(engine, split)
    long_read.run(engine, ["notes", "thinking"], split)
    commit(ROOT / f"complete-{b}.json", receipt(b))
    assert finished(b)
    print("Complete", b, flush=True)
    from .timing import benchmark
    benchmark(engine)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("inventory", "lock", "check", "plan"))
    p.add_argument("sizes", type=int, nargs="*", default=SIZES)
    a = p.parse_args()
    if a.phase == "inventory":
        save_models()
    elif a.phase == "plan":
        print(len(code()), "program files")
        for size in a.sizes:
            x = axes(size, {"sample": range(margins.COUNT)})
            print(size, {s:len(v) for s,v in x.items()})
    else:
        for size in a.sizes:
            if a.phase == "lock":
                register(size)
            else:
                print(size, finished(size))
