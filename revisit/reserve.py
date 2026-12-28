"""Fresh interviews for a follow-up prompted by the 4B test error analysis.

The 1,024 original test sources are never recycled here. Search is confined
to the unallocated, double-screened source and account pools. The interface
and some latent proposition families do recur. We record those explicitly.
"""
from collections import Counter
from dataclasses import replace
import json
import random

from . import assembly as a, corpus as c, make as m, second as s
from .engine import identity, checksum
from .record import public, read as extract, identity_check
from .heuristics import mechanical
from .policy import replace as substitute
from .seal import commit, read as get
from .swap_state import ROOT, canon

HERE = ROOT / 'fresh'
ALLOCATION = {0: 96, 1: 96, 3: 96, 5: 96, 8: 160, 9: 32, 10: 64, 11: 128}
N = sum(ALLOCATION.values())
assert N == 768 and all(n % 16 == 0 for n in ALLOCATION.values())


def older():
    for part, _ in m.SPLITS:
        path = a.RESULTS / f'{part}-audit.jsonl'
        assert identity(str(path)) == get(a.RESULTS / 'manifest.json')[part]['provenance']
        yield from map(json.loads, path.read_text().splitlines())


def inventory():
    skip, names, origins, deeds = set(), set(), set(), []
    near = a.Similarity()
    for row in older():
        deeds.append(row['event'])
        for v in row['voices']:
            near.add(a.content(v))
            alt = s.flip(v['text'], 'red', 'blue')
            near.add(a.content(dict(text=alt)))
            skip.update((a.normal(v['text']), a.normal(alt)))
            names.add(v['id'])
            if 'latent' in v:
                skip.add(v['latent'])
            if 'origin' in v:
                origins.add(v['origin'])
    assert len(deeds) == 2560 and len(names) == 5120
    return deeds, near, skip, names, origins


def design():
    rng = random.Random(a.key("additional", "matrix"))
    batches = []
    for k, n in ALLOCATION.items():
        # Cross every key with every availability pattern in each 16-source
        # batch. Within kind use both variant orders and extremes equally.
        for j in range(n//16):
            patterns = [(r//2 % 2, r % 2) for r in range(16)]
            rng.shuffle(patterns)
            batches.append([(k, h, t) for h, t in patterns])
    rng.shuffle(batches)
    return [item for b in batches for item in b]


def build():
    deeds, near, skip, names, origins = inventory()
    bank = a.usable_events('q32-events', 'q32')
    available = iter(a.select_events(bank, deeds))
    pool = c.Reservoir('test', near, skip)
    data, records = [], []
    for i, (kind, side, choice) in enumerate(design()):
        event = next(available)
        while True:
            try:
                pair = pool.take(kind, side, choice)
            except ValueError:
                print('slots exhausted', i, Counter(v['kind'] for v in data[::4]))
                raise
            if any(v['id'] in names or v.get('origin') in origins for v in pair):
                continue
            break
        for v in pair:
            names.add(v['id'])
            skip.add(a.normal(s.flip(v['text'], 'red', 'blue')))
            if 'origin' in v:
                origins.add(v['origin'])
        records.append(dict(event=event, voices=pair))
        data.extend(s.four(event, pair, i, 'shift'))
    collisions = validate(data, records)
    HERE.mkdir(exist_ok=True, parents=True)
    commit(HERE / 'manifest.json',
           dict(n=N, allocation={str(k): v for k, v in ALLOCATION.items()}, origin=identity(str(a.RESULTS / 'manifest.json')),
                generator=identity(__file__), rows=m.save(HERE / 'interviews.jsonl', data),
                audit=m.save(HERE / 'sources.jsonl', records),
                family=counts(records), key_conflicts=collisions, contrast=checksum(design())))
    print(get(HERE / 'manifest.json'))


def counts(records):
    def by(v):
        return str(v['kind'])+'-'+str(c.family_id(v)) if v['kind'] >= 10 else str(v['kind'])
    return dict(Counter(by(r['voices'][0]) for r in records))


def validate(data, records):
    assert len(data) == N*4 and len(records) == N
    s.check(data)
    identity_check(data)
    c.check_parity(data)
    old, near, _, names, origins = inventory()
    fresh, seen, raw = [], set(), set()
    collisions = Counter()
    specs = design()
    for j, record in enumerate(records):
        kind, side, choice = specs[j]
        voices = record['voices']
        event = record['event']
        assert event['writer'] == "q32" and all(v['writer'] == 'oss' for v in voices)
        assert [v['first'] for v in voices] == ['red', 'blue'][::1-2*side]
        assert all(v['kind'] == kind for v in voices)
        if kind >= 8:
            assert voices[0]['latent'] == voices[1]['latent']
            assert all(v['choice'] == choice for v in voices)
        if kind >= 10:
            assert c.family_id(voices[0]) == c.family_id(voices[1])
        assert list(s.four(event, voices, j, 'shift')) == data[4*j:4*j+4]
        fresh.append(event)
        for v in voices:
            assert v['id'] not in names and v.get('origin') not in origins
            assert not near.close(a.content(v), .57)
            assert a.normal(v['text']) not in raw
            raw.update((a.normal(v['text']), a.normal(s.flip(v['text'], 'red', 'blue'))))
            names.add(v['id'])
        for r in data[4*j:4*j+4]:
            e = extract(public(r))
            match = voices[r['variant']]
            first = e.marker_order('account')[0]
            # Verify the *rendering*. The existing parser scans literal
            # item text for operations and can misread e.g. a numbered label.
            # Keep such rows. Never condition inclusion on parser accuracy.
            items = ('the item alpha', 'the item beta')
            key = substitute(e.key, e.items, items)
            needed = r['world'] ^ first ^ int(match['first'] == 'blue')
            assert mechanical(replace(e, items=items, key=key)) == needed
            if mechanical(e) != needed:
                collisions[str(event['id'])] += 1
            seen.add(canon(public(r)))
    assert len(seen) == N*2
    assert list(a.select_events(fresh, old)) == fresh
    counts_ = Counter((v['kind'], v['level'], v['status']) for v in data[::4])
    assert counts_ == {(k, a_, b): n//16 for k, n in ALLOCATION.items()
                       for a_ in range(4) for b in range(4)}
    return dict(collisions)


def read():
    manifest = get(HERE / 'manifest.json')
    assert manifest['generator'] == identity(__file__)
    assert manifest['origin'] == identity(str(a.RESULTS / 'manifest.json'))
    assert manifest['contrast'] == checksum(design())
    path = HERE / 'interviews.jsonl'
    assert identity(str(path)) == manifest['rows']
    return list(map(json.loads, path.read_text().splitlines()))


if __name__ == "__main__":
    build()
    assert len(read()) == 4*N
