"""Frozen iteration pools hrsi-pools-v1 (2026-12-02) for harness RSI, carved out of hbench-split-v1 (GOAL §2.2, §4.2).

  python -m hbench.pools_v1            # write <RAID>/data/hrsi-pools-v1/ (refuses to change existing pools)
  python -m hbench.pools_v1 --verify   # recompute in memory, compare with the files on disk, re-check all invariants

Every random draw uses random.Random(f"20261202:pools:{label}") (split_v1's stratified sampler with labels prefixed
by "pools:"); strata are source x specialty (MAQuE) or theme (HealthBench), visited in sorted order.

MAQuE (iteration pool = split train 1,178 + val 785):
  quarantine  4 cases whose (answer, candidate set) equals that of a test case: 613, 1945 (train), 1745, 2749 (val)
              (twins of test cases 592, 1111, 720, 2644). Recomputed here and checked; excluded from every pool.
  ref         400 of train (reflection pool T_ref: the only content the reflector sees; experience bank source)
  scr         376 of train (screening pool T_scr: summary statistics only)
  conf        the other 400 of train + the 683 val cases outside the pilot (confirmation pool V_conf, 1,083)
  calib       the 100 pilot cases of split v1 (calibration set; never used for acceptance)
HealthBench (iteration pool = split train 1,800 + val 1,200):
  ref 600 / scr 600 / conf 600 of train + the 1,000 val examples outside the pilot (1,600) / calib = pilot 200.
Also written:
  <bench>_conf_order_s<seed>.ids   fixed order in which iteration <seed> (6221, 1731, 9083) consumes V_conf
  <bench>_gepa_val.ids             the fixed GEPA valset drawn from T_scr (150 MAQuE / 300 HealthBench)
  <bench>_ngram8.npy, _ngram12.npy V4 hash sets: sorted unique uint64 hashes of the word 8- and 12-grams of all
                                   non-T_ref text (MAQuE: task, choices, case information, atomic facts of every
                                   case outside T_ref, test included; HealthBench: prompt messages, rubric criteria
                                   and ideal completions of every example outside T_ref), minus the n-grams that also
                                   occur in T_ref text (which the reflector legitimately sees). Tokens: lowercase
                                   [a-z0-9]+ runs; n-grams never cross a field boundary; hash = blake2b-64 of the
                                   space-joined n-gram, little endian (hrsi.edits.ngram_hashes uses the same).
  POOLS.json, SHA256SUMS, CREATED.
"""
from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import io
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

from . import split_v1

RAID = split_v1.RAID
SPLIT = RAID / "data" / "hbench-split-v1"
OUT = RAID / "data" / "hrsi-pools-v1"
SEEDS = (6221, 1731, 9083)
QUARANTINE = {613: 592, 1945: 1111, 1745: 720, 2749: 2644}  # pool case -> its test twin (GOAL §2.2)
MQ_REF, MQ_SCR, MQ_CONF_TRAIN = 400, 376, 400
HB_REF, HB_SCR, HB_CONF_TRAIN = 600, 600, 600
GEPA_VAL = {"maque": 150, "healthbench": 300}
TOKEN_RE = re.compile(r"[a-z0-9]+")


def rng_label(label: str) -> str:
    return f"pools:{label}"  # split_v1.stratified_sample seeds random.Random(f"20261202:{label}")


def read_ids(name: str) -> list:
    return [x.strip() for x in (SPLIT / name).read_text().splitlines() if x.strip()]


# ----------------------------------------------------------------------------------------------- n-gram hashes
def tokens(text: str) -> list:
    return TOKEN_RE.findall(str(text).lower())


def ngram_hashes(text: str, n: int) -> set:
    toks = tokens(text)
    return {int.from_bytes(hashlib.blake2b(" ".join(toks[i:i + n]).encode("utf-8"), digest_size=8).digest(), "little")
            for i in range(len(toks) - n + 1)}


def flatten_text(obj) -> list:
    """All string leaves of a JSON value (MAQuE `information` is a string or a nested dict)."""
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        return [s for k, v in obj.items() for s in flatten_text(v)]
    if isinstance(obj, (list, tuple)):
        return [s for v in obj for s in flatten_text(v)]
    return [str(obj)] if obj is not None else []


def maque_fields(case: dict) -> list:
    return [case["task"], *case["choices"], *flatten_text(case["information"]), *case["atomized_information"]]


def hb_fields(row: dict) -> list:
    out = [m["content"] for m in row["prompt"]] + [r["criterion"] for r in row["rubrics"]]
    for d in row.get("ideal_completions_data") or []:
        out += flatten_text(d)
    return out


def hash_block(rows: list, fields_fn, ref_ids: set, id_fn) -> dict:
    out = {}
    for n in (8, 12):
        ref, other = set(), set()
        for r in rows:
            target = ref if id_fn(r) in ref_ids else other
            for f in fields_fn(r):
                target |= ngram_hashes(f, n)
        out[n] = (np.array(sorted(other - ref), dtype=np.uint64), len(other), len(other & ref))
    return out


def npy_bytes(arr) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return buf.getvalue()


# ----------------------------------------------------------------------------------------------- build
def build() -> dict:
    """Return {file name: bytes} for the pool directory (except SHA256SUMS and CREATED)."""
    if split_v1.main(["--verify"]) != 0:
        raise SystemExit("hbench-split-v1 does not verify")
    files: dict = {}
    summary: dict = {"name": "hrsi-pools-v1", "rng": "random.Random('20261202:pools:<label>')", "seeds": list(SEEDS)}

    # ------------------------------------------------------------------ MAQuE
    cases = split_v1.read_jsonl(split_v1.MAQUE)
    by_id = {int(r["case_id"]): r for r in cases}
    man = {x["case_id"]: x for x in map(json.loads, (SPLIT / "maque_manifest.jsonl").read_text().splitlines())}
    test = {int(i) for i in read_ids("maque_test.ids") + read_ids("maque_test_xsource.ids")}
    key = lambda r: (r["answer"], frozenset(r["choices"]))  # noqa: E731
    test_keys = collections.defaultdict(list)
    for c in sorted(test):
        test_keys[key(by_id[c])].append(c)
    twins = {c: test_keys[key(r)] for c, r in by_id.items() if c not in test and key(r) in test_keys}
    if {c: v[0] for c, v in twins.items()} != QUARANTINE or any(len(v) != 1 for v in twins.values()):
        raise SystemExit(f"test twins in the iteration pool differ from the quarantine list: {twins}")
    train = [by_id[int(i)] for i in read_ids("maque_train.ids") if int(i) not in QUARANTINE]
    val = [by_id[int(i)] for i in read_ids("maque_val.ids") if int(i) not in QUARANTINE]
    pilot = {int(i) for i in read_ids("maque_pilot.ids")}
    cid = lambda r: int(r["case_id"])  # noqa: E731
    strat = lambda r: (r["dataset"], r["category"])  # noqa: E731
    ref = split_v1.stratified_sample(train, strat, MQ_REF, rng_label("maque:ref"), cid)
    ref_ids = {cid(r) for r in ref}
    rest = [r for r in train if cid(r) not in ref_ids]
    scr = split_v1.stratified_sample(rest, strat, MQ_SCR, rng_label("maque:scr"), cid)
    scr_ids = {cid(r) for r in scr}
    conf_train = [r for r in rest if cid(r) not in scr_ids]
    conf_val = [r for r in val if cid(r) not in pilot]
    if len(conf_train) != MQ_CONF_TRAIN:
        raise SystemExit(f"MAQuE conf from train: {len(conf_train)} != {MQ_CONF_TRAIN}")
    mq_pools = {"ref": sorted(ref_ids), "scr": sorted(scr_ids), "conf": sorted(cid(r) for r in conf_train + conf_val),
                "calib": sorted(pilot), "quarantine": sorted(QUARANTINE)}
    gepa = split_v1.stratified_sample(scr, strat, GEPA_VAL["maque"], rng_label("maque:gepa_val"), cid)
    mq_pools["gepa_val"] = sorted(cid(r) for r in gepa)
    for name, ids in mq_pools.items():
        files[f"maque_{name}.ids"] = "".join(f"{i}\n" for i in ids)
    for seed in SEEDS:
        order = list(mq_pools["conf"])
        random.Random(f"20261202:{rng_label(f'maque:conf_order:s{seed}')}").shuffle(order)
        files[f"maque_conf_order_s{seed}.ids"] = "".join(f"{i}\n" for i in order)
    pool_of = {i: p for p, ids in mq_pools.items() if p != "gepa_val" for i in ids}
    groups = collections.defaultdict(list)
    for c, r in by_id.items():
        if c in pool_of:
            groups[key(r)].append(c)
    within = [{"cases": v, "pools": [pool_of[c] for c in v]} for v in groups.values() if len(v) > 1]
    blk = hash_block(cases, maque_fields, ref_ids, cid)
    for n, (arr, n_other, n_shared) in blk.items():
        files[f"maque_ngram{n}.npy"] = npy_bytes(arr)
    summary["maque"] = {
        "sizes": {k: len(v) for k, v in mq_pools.items()},
        "conf_composition": {"train": len(conf_train), "val": len(conf_val)},
        "quarantine_twins_of_test": {str(k): v for k, v in sorted(QUARANTINE.items())},
        "within_pool_same_answer_and_choices": within,
        "by_source": {p: dict(sorted(collections.Counter(by_id[i]["dataset"] for i in mq_pools[p]).items()))
                      for p in ("ref", "scr", "conf", "calib")},
        "ngram_v4": {str(n): {"blocked": int(len(arr)), "non_ref_total": n_other, "also_in_ref_allowed": n_shared}
                     for n, (arr, n_other, n_shared) in blk.items()},
    }

    # ------------------------------------------------------------------ HealthBench
    main = split_v1.read_jsonl(split_v1.HB_DIR / split_v1.HB_FILES["main"])
    hb_by = {r["prompt_id"]: r for r in main}
    hb_train = [hb_by[i] for i in read_ids("healthbench_train.ids")]
    hb_val = [hb_by[i] for i in read_ids("healthbench_val.ids")]
    hb_pilot = set(read_ids("healthbench_pilot.ids"))
    pid = lambda r: r["prompt_id"]  # noqa: E731
    href = split_v1.stratified_sample(hb_train, split_v1.hb_theme, HB_REF, rng_label("hb:ref"), pid)
    href_ids = {pid(r) for r in href}
    hrest = [r for r in hb_train if pid(r) not in href_ids]
    hscr = split_v1.stratified_sample(hrest, split_v1.hb_theme, HB_SCR, rng_label("hb:scr"), pid)
    hscr_ids = {pid(r) for r in hscr}
    hconf_train = [r for r in hrest if pid(r) not in hscr_ids]
    hconf_val = [r for r in hb_val if pid(r) not in hb_pilot]
    if len(hconf_train) != HB_CONF_TRAIN:
        raise SystemExit(f"HealthBench conf from train: {len(hconf_train)} != {HB_CONF_TRAIN}")
    hb_pools = {"ref": sorted(href_ids), "scr": sorted(hscr_ids), "conf": sorted(pid(r) for r in hconf_train + hconf_val),
                "calib": sorted(hb_pilot), "quarantine": []}
    hgepa = split_v1.stratified_sample(hscr, split_v1.hb_theme, GEPA_VAL["healthbench"], rng_label("hb:gepa_val"), pid)
    hb_pools["gepa_val"] = sorted(pid(r) for r in hgepa)
    for name, ids in hb_pools.items():
        files[f"healthbench_{name}.ids"] = "".join(f"{i}\n" for i in ids)
    for seed in SEEDS:
        order = list(hb_pools["conf"])
        random.Random(f"20261202:{rng_label(f'hb:conf_order:s{seed}')}").shuffle(order)
        files[f"healthbench_conf_order_s{seed}.ids"] = "".join(f"{i}\n" for i in order)
    hblk = hash_block(main, hb_fields, href_ids, pid)
    for n, (arr, n_other, n_shared) in hblk.items():
        files[f"healthbench_ngram{n}.npy"] = npy_bytes(arr)
    summary["healthbench"] = {
        "sizes": {k: len(v) for k, v in hb_pools.items()},
        "conf_composition": {"train": len(hconf_train), "val": len(hconf_val)},
        "by_theme": {p: dict(sorted(collections.Counter(split_v1.hb_theme(hb_by[i]) for i in hb_pools[p]).items()))
                     for p in ("ref", "scr", "conf", "calib")},
        "ngram_v4": {str(n): {"blocked": int(len(arr)), "non_ref_total": n_other, "also_in_ref_allowed": n_shared}
                     for n, (arr, n_other, n_shared) in hblk.items()},
    }
    script = Path(__file__).resolve()
    summary["script"] = str(script)
    summary["script_sha256"] = split_v1.sha256_file(script)
    summary["split_v1_sha256sums"] = hashlib.sha256((SPLIT / "SHA256SUMS").read_bytes()).hexdigest()
    files["POOLS.json"] = json.dumps(summary, indent=2) + "\n"
    return {k: (v.encode("utf-8") if isinstance(v, str) else v) for k, v in files.items()}


# ----------------------------------------------------------------------------------------------- checks
def check_invariants(files: dict) -> list:
    """Return a list of violated invariants (empty = all good)."""
    errs = []
    ids = lambda name: [x for x in files[name].decode().splitlines() if x]  # noqa: E731
    for bench, test_names, sizes in (
        ("maque", ["maque_test.ids", "maque_test_xsource.ids"], {"ref": 400, "scr": 376, "conf": 1083, "calib": 100, "quarantine": 4}),
        ("healthbench", ["healthbench_test_hard.ids", "healthbench_test_main.ids"], {"ref": 600, "scr": 600, "conf": 1600, "calib": 200, "quarantine": 0}),
    ):
        pools = {p: set(ids(f"{bench}_{p}.ids")) for p in sizes}
        for p, n in sizes.items():
            if len(pools[p]) != n or len(ids(f"{bench}_{p}.ids")) != n:
                errs.append(f"{bench}: pool {p} has {len(pools[p])} ids, expected {n}")
        names = sorted(pools)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                if pools[a] & pools[b]:
                    errs.append(f"{bench}: pools {a} and {b} overlap ({len(pools[a] & pools[b])})")
        test = set().union(*(set(read_ids(t)) for t in test_names))
        for p, s in pools.items():
            if s & test:
                errs.append(f"{bench}: pool {p} overlaps the test sets ({sorted(s & test)[:5]})")
        it = set(read_ids(f"{bench}_train.ids")) | set(read_ids(f"{bench}_val.ids"))
        if set().union(*pools.values()) != it:
            errs.append(f"{bench}: pools do not partition train + val")
        if pools["calib"] != set(read_ids(f"{bench}_pilot.ids")):
            errs.append(f"{bench}: calib != split-v1 pilot")
        if not set(ids(f"{bench}_gepa_val.ids")) <= pools["scr"]:
            errs.append(f"{bench}: gepa_val not inside scr")
        for seed in SEEDS:
            order = ids(f"{bench}_conf_order_s{seed}.ids")
            if sorted(order) != sorted(pools["conf"]) or len(order) != len(set(order)):
                errs.append(f"{bench}: conf order s{seed} is not a permutation of conf")
    q = {str(c) for c in QUARANTINE}
    for p in ("ref", "scr", "conf", "calib", "gepa_val"):
        if q & set(ids(f"maque_{p}.ids")):
            errs.append(f"maque: quarantined cases in pool {p}")
    return errs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args(argv)
    files = build()
    errs = check_invariants(files)
    for e in errs:
        print("INVARIANT FAILED:", e)
    sums = "".join(f"{hashlib.sha256(v).hexdigest()}  {k}\n" for k, v in sorted(files.items()))
    if OUT.exists():
        on_disk = {p.name: p.read_bytes() for p in OUT.iterdir() if p.is_file() and p.name not in ("SHA256SUMS", "CREATED")}
        disk_errs = check_invariants(on_disk) if set(files) <= set(on_disk) else ["files missing on disk"]
        same = on_disk == files and (OUT / "SHA256SUMS").read_text() == sums and not disk_errs
        print(("verified: " if same and not errs else "MISMATCH: ") + str(OUT))
        for e in disk_errs:
            print("ON-DISK INVARIANT FAILED:", e)
        return 0 if same and not errs else 1
    if args.verify:
        print(f"{OUT} does not exist")
        return 1
    if errs:
        return 1
    OUT.mkdir(parents=True)
    for name, data in files.items():
        (OUT / name).write_bytes(data)
    (OUT / "SHA256SUMS").write_text(sums)
    (OUT / "CREATED").write_text(datetime.datetime.now().astimezone().isoformat(timespec="seconds") + "\n")
    for p in OUT.iterdir():
        p.chmod(0o444)
    s = json.loads(files["POOLS.json"])
    print(f"wrote {len(files) + 2} files to {OUT}")
    print(json.dumps({"maque": s["maque"]["sizes"], "healthbench": s["healthbench"]["sizes"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
