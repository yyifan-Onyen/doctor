"""Frozen data split hbench-split-v1 (2026-12-02) for the harness-RSI study: MAQuE and HealthBench.

  python -m hbench.split_v1            # write <RAID>/data/hbench-split-v1/ (refuses to change an existing split)
  python -m hbench.split_v1 --verify   # recompute in memory and compare with the files on disk

Seeded (SEED below) and deterministic: every random draw uses random.Random(f"{SEED}:{label}") and strata are
visited in sorted order; stratum quotas use largest-remainder rounding with seeded tie-breaks.

MAQuE (2,880 cases, gonglinlu/MAQuE @ 78590f86):
  test_xsource  all 417 Patient-Zero cases: one whole source held out for cross-source generalization. Chosen
                because it has enough cases for a usable CI (417), covers all 21 specialties evenly (20 each, 17
                psychiatry) so the shift is one of source style rather than specialty, uses a distinct format
                (synthetic structured patient records, 36 atomic facts per case, vs exam vignettes or case
                reports), and has 5 options like MedQA. Not chosen: DiagnosisArena (915, 32% of the data and
                4 options: removing it would leave the in-distribution sets mostly MedQA), dermatology (199, a
                single specialty), AgentClinic-NEJM (92, too small).
  test          500 of the remaining 2,463, stratified by source x specialty.
  train / val   the remaining 1,963 (the iteration pool), 60/40 stratified by source x specialty.
  pilot         100 of val, stratified by source x specialty (never test; never seen by the reflector).
  psychiatric   flag (category == Psychiatry) for separate reporting; psychiatric cases stay in their strata.
HealthBench (simple-evals @ 652c89d0; Hard and Consensus are subsets of Main with identical rows):
  test_hard     the official Hard 1,000.
  test_main     1,000 of Main minus Hard (4,000), stratified by theme.
  train / val   the remaining 3,000 (the iteration pool), 60/40 stratified by theme.
  pilot         200 of val, stratified by theme.
  Consensus rows share prompt ids with Main: iteration may use consensus rubrics only for train/val prompt ids.
"""
from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import json
import math
import random
import sys
from pathlib import Path

RAID = Path("/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor")
OUT = RAID / "data" / "hbench-split-v1"
SEED = 20261202
MAQUE = RAID / "downloads/MAQuE/data/profiles/maque_patients.jsonl"
HB_DIR = RAID / "data/healthbench"
HB_FILES = {"main": "2025-05-07-06-14-12_oss_eval.jsonl", "hard": "hard_2025-05-08-21-00-10.jsonl",
            "consensus": "consensus_2025-05-09-20-00-46.jsonl"}
EXPECTED_SHA256 = {
    "maque": "e6197e9f9899f564e5856af7c97e3307ec8e78ef2a1328d753b37b13ab425970",
    "main": "e99dd3c6372c10d6fcc5e385c5fae69d0dd40392dae56836ef9493ae324ecd2f",
    "hard": "b0320430e5cd974e746585594c1dd10b5a3fc2aff9c72b26106c2c4a069d74e9",
    "consensus": "fabe37553327238928b05357d8b309737b5d426d6dee432a3376da618d0969d6",
}
MAQUE_HOLDOUT_SOURCE = "Patient-Zero"
MAQUE_TEST_N, MAQUE_VAL_FRAC, MAQUE_PILOT_N = 500, 0.4, 100
HB_TEST_MAIN_N, HB_VAL_FRAC, HB_PILOT_N = 1000, 0.4, 200


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path: Path) -> list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def allocate(sizes: dict, total: int, rng: random.Random) -> dict:
    """Largest-remainder proportional allocation of `total` over strata of the given sizes (seeded tie-breaks)."""
    n = sum(sizes.values())
    if not 0 <= total <= n:
        raise ValueError(f"cannot draw {total} of {n}")
    keys = sorted(sizes)
    tiebreak = {k: rng.random() for k in keys}
    quota = {k: total * sizes[k] / n for k in keys}
    alloc = {k: min(sizes[k], math.floor(quota[k])) for k in keys}
    order = sorted(keys, key=lambda k: (-(quota[k] - math.floor(quota[k])), tiebreak[k]))
    rest = total - sum(alloc.values())
    while rest > 0:
        for k in order:
            if rest == 0:
                break
            if alloc[k] < sizes[k]:
                alloc[k] += 1
                rest -= 1
    return alloc


def stratified_sample(items: list, stratum, total: int, label: str, id_fn) -> list:
    rng = random.Random(f"{SEED}:{label}")
    strata = collections.defaultdict(list)
    for it in sorted(items, key=id_fn):
        strata[stratum(it)].append(it)
    alloc = allocate({k: len(v) for k, v in strata.items()}, total, rng)
    chosen = []
    for k in sorted(strata):
        chosen.extend(rng.sample(strata[k], alloc[k]))
    return chosen


def hb_theme(row: dict) -> str:
    themes = [t for t in row["example_tags"] if t.startswith("theme:")]
    if len(themes) != 1:
        raise ValueError(f"{row['prompt_id']}: expected one theme tag, got {themes}")
    return themes[0].split(":", 1)[1]


def build() -> dict:
    """Return {file name: bytes} for the whole split directory (except SHA256SUMS)."""
    for name, path in [("maque", MAQUE)] + [(k, HB_DIR / v) for k, v in HB_FILES.items()]:
        digest = sha256_file(path)
        if digest != EXPECTED_SHA256[name]:
            raise SystemExit(f"{path}: sha256 {digest} != pinned {EXPECTED_SHA256[name]}")
    files: dict = {}

    # ------------------------------------------------------------------ MAQuE
    cases = read_jsonl(MAQUE)
    cid = lambda r: int(r["case_id"])  # noqa: E731
    src_spec = lambda r: (r["dataset"], r["category"])  # noqa: E731
    holdout = [r for r in cases if r["dataset"] == MAQUE_HOLDOUT_SOURCE]
    rest = [r for r in cases if r["dataset"] != MAQUE_HOLDOUT_SOURCE]
    test = stratified_sample(rest, src_spec, MAQUE_TEST_N, "maque:test", cid)
    test_ids = {cid(r) for r in test}
    pool = [r for r in rest if cid(r) not in test_ids]
    val = stratified_sample(pool, src_spec, round(MAQUE_VAL_FRAC * len(pool)), "maque:val", cid)
    val_ids = {cid(r) for r in val}
    pilot_ids = {cid(r) for r in stratified_sample(val, src_spec, MAQUE_PILOT_N, "maque:pilot", cid)}
    split_of = {}
    for r in cases:
        c = cid(r)
        split_of[c] = ("test_xsource" if r["dataset"] == MAQUE_HOLDOUT_SOURCE else "test" if c in test_ids
                       else "val" if c in val_ids else "train")
    mq_rows = [{"case_id": cid(r), "dataset": r["dataset"], "category": r["category"], "n_choices": len(r["choices"]),
                "n_atoms": len(r["atomized_information"]), "psychiatric": r["category"] == "Psychiatry",
                "split": split_of[cid(r)], "pilot": cid(r) in pilot_ids} for r in sorted(cases, key=cid)]
    files["maque_manifest.jsonl"] = "".join(json.dumps(x) + "\n" for x in mq_rows)
    for name in ("test", "test_xsource", "train", "val"):
        ids = [x["case_id"] for x in mq_rows if x["split"] == name]
        files[f"maque_{name}.ids"] = "".join(f"{i}\n" for i in ids)
        files[f"maque_{name}_psychiatric.ids"] = "".join(f"{x['case_id']}\n" for x in mq_rows
                                                         if x["split"] == name and x["psychiatric"])
    files["maque_pilot.ids"] = "".join(f"{x['case_id']}\n" for x in mq_rows if x["pilot"])

    # ------------------------------------------------------------------ HealthBench
    main = read_jsonl(HB_DIR / HB_FILES["main"])
    hard_ids = {r["prompt_id"] for r in read_jsonl(HB_DIR / HB_FILES["hard"])}
    cons_ids = {r["prompt_id"] for r in read_jsonl(HB_DIR / HB_FILES["consensus"])}
    pid = lambda r: r["prompt_id"]  # noqa: E731
    if not hard_ids <= {pid(r) for r in main}:
        raise SystemExit("HealthBench Hard is not a subset of Main")
    main_minus_hard = [r for r in main if pid(r) not in hard_ids]
    test_main = stratified_sample(main_minus_hard, hb_theme, HB_TEST_MAIN_N, "hb:test_main", pid)
    test_main_ids = {pid(r) for r in test_main}
    hb_pool = [r for r in main_minus_hard if pid(r) not in test_main_ids]
    hb_val = stratified_sample(hb_pool, hb_theme, round(HB_VAL_FRAC * len(hb_pool)), "hb:val", pid)
    hb_val_ids = {pid(r) for r in hb_val}
    hb_pilot_ids = {pid(r) for r in stratified_sample(hb_val, hb_theme, HB_PILOT_N, "hb:pilot", pid)}
    hb_rows = []
    for r in sorted(main, key=pid):
        p = pid(r)
        split = ("test_hard" if p in hard_ids else "test_main" if p in test_main_ids else "val" if p in hb_val_ids
                 else "train")
        hb_rows.append({"prompt_id": p, "theme": hb_theme(r), "in_hard": p in hard_ids, "in_consensus": p in cons_ids,
                        "n_rubrics": len(r["rubrics"]), "n_messages": len(r["prompt"]), "split": split,
                        "pilot": p in hb_pilot_ids})
    files["healthbench_manifest.jsonl"] = "".join(json.dumps(x) + "\n" for x in hb_rows)
    for name in ("test_hard", "test_main", "train", "val"):
        files[f"healthbench_{name}.ids"] = "".join(f"{x['prompt_id']}\n" for x in hb_rows if x["split"] == name)
    files["healthbench_pilot.ids"] = "".join(f"{x['prompt_id']}\n" for x in hb_rows if x["pilot"])

    # ------------------------------------------------------------------ summary
    def counts(rows, keys, flag=None):
        out: dict = collections.defaultdict(lambda: collections.Counter())
        for x in rows:
            grp = "pilot" if flag == "pilot" else x["split"]
            if flag == "pilot" and not x["pilot"]:
                continue
            out[grp]["|".join(str(x[k]) for k in keys)] += 1
        return {g: dict(sorted(c.items())) for g, c in sorted(out.items())}

    script = Path(__file__).resolve()
    summary = {
        "name": "hbench-split-v1",
        "seed": SEED,
        "script": str(script),
        "script_sha256": sha256_file(script),
        "inputs": {"maque": {"path": str(MAQUE), "sha256": EXPECTED_SHA256["maque"], "rows": len(cases)},
                   **{k: {"path": str(HB_DIR / v), "sha256": EXPECTED_SHA256[k]} for k, v in HB_FILES.items()}},
        "maque": {
            "holdout_source": MAQUE_HOLDOUT_SOURCE,
            "sizes": dict(collections.Counter(x["split"] for x in mq_rows)) | {"pilot": len(pilot_ids)},
            "psychiatric": {s: sum(1 for x in mq_rows if x["split"] == s and x["psychiatric"])
                            for s in ("test", "test_xsource", "train", "val")}
                           | {"pilot": sum(1 for x in mq_rows if x["pilot"] and x["psychiatric"])},
            "by_source": counts(mq_rows, ["dataset"]),
            "pilot_by_source": counts(mq_rows, ["dataset"], "pilot"),
            "by_specialty": counts(mq_rows, ["category"]),
            "pilot_by_specialty": counts(mq_rows, ["category"], "pilot"),
        },
        "healthbench": {
            "sizes": dict(collections.Counter(x["split"] for x in hb_rows)) | {"pilot": len(hb_pilot_ids)},
            "by_theme": counts(hb_rows, ["theme"]),
            "pilot_by_theme": counts(hb_rows, ["theme"], "pilot"),
            "consensus_prompt_ids_by_split": dict(collections.Counter(x["split"] for x in hb_rows if x["in_consensus"])),
            "rubric_items_by_split": {s: sum(x["n_rubrics"] for x in hb_rows if x["split"] == s)
                                      for s in ("test_hard", "test_main", "train", "val")}
                                     | {"pilot": sum(x["n_rubrics"] for x in hb_rows if x["pilot"])},
        },
    }
    files["SPLIT.json"] = json.dumps(summary, indent=2) + "\n"
    return {k: v.encode("utf-8") for k, v in files.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args(argv)
    files = build()
    sums = "".join(f"{hashlib.sha256(v).hexdigest()}  {k}\n" for k, v in sorted(files.items()))
    if OUT.exists():
        on_disk = {p.name: p.read_bytes() for p in OUT.iterdir() if p.is_file() and p.name not in ("SHA256SUMS", "CREATED")}
        same = on_disk == files and (OUT / "SHA256SUMS").read_text() == sums
        print(("verified: " if same else "MISMATCH: ") + str(OUT))
        return 0 if same else 1
    if args.verify:
        print(f"{OUT} does not exist")
        return 1
    OUT.mkdir(parents=True)
    for name, data in files.items():
        (OUT / name).write_bytes(data)
    (OUT / "SHA256SUMS").write_text(sums)
    (OUT / "CREATED").write_text(datetime.datetime.now().astimezone().isoformat(timespec="seconds") + "\n")
    for p in OUT.iterdir():
        p.chmod(0o444)
    print(f"wrote {len(files) + 2} files to {OUT}")
    print(json.dumps(json.loads(files["SPLIT.json"])["maque"]["sizes"]), json.dumps(json.loads(files["SPLIT.json"])["healthbench"]["sizes"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
