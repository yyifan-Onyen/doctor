"""Rows 5-6: experience retrieval only (GOAL §4.3). Row 5: Qwen3-8B; row 6: Doctor-R1 (rebuilt experience retrieval,
approximating the full Doctor-R1 of the paper).

  python -m hrsi.baselines er --bench maque|healthbench --doctor qwen3-8b|doctor-r1 [--k 4] [--seed 6221]

1. The doctor's own rollouts under stack L on every T_ref case, K = 4 each (MAQuE 400 x 4 = 1,600 consultations,
   HealthBench 600 x 4 = 2,400 replies), with its fixed prompt and no bank: Qwen3-8B the official prompt (H_0),
   Doctor-R1 the prompt chosen by pilot decision D3 (runs/hrsi/pilot/d3/d3_<bench>.json).
2. Keep the top 30% of those rollouts by L utility u (ties by rollout key).
3. Bank: MAQuE one (state, action) entry per doctor turn of each kept consultation (hrsi.harness.maque_bank_entries,
   which drops turns that state a diagnosis); HealthBench one (conversation, reply) entry per kept reply
   (hrsi.harness.hb_bank_entry). Retrieval is the harness's E: BM25, top 2 per turn, rendered in the system message.
4. The tested system is H_0 with this bank (row 5) or Doctor-R1's prompt with its bank (row 6): runs/hrsi/<bench>-er-
   <doctor>/harness/v000.json and frozen.json. One bank per doctor and benchmark (the learning budget "T_ref x 4" is
   spent once); the three test seeds of rows 5-6 re-sample the doctor.
"""
from __future__ import annotations

import json
import math

from hbench import core

from .. import harness as hz
from .. import rollout
from . import common

DOCTORS = {"qwen3-8b": None, "doctor-r1": "hbench/configs/stack_L/doctor.doctor-r1.yaml"}
TOP_FRAC = 0.30
D3 = core.RAID / "runs" / "hrsi" / "pilot" / "d3"


def doctor_prompt(bench: str, doctor: str) -> str:
    if doctor == "qwen3-8b":
        return hz.initial(bench)["S"]
    d3 = json.loads((D3 / f"d3_{bench}.json").read_text())
    if not d3.get("row3_overlay"):
        return hz.initial(bench)["S"]
    cfg = core.load_config([core.REPO / d3["row3_overlay"]])
    return core.resolve_path(cfg["roles"]["doctor"]["harness"]).read_text(encoding="utf-8")


def select_top(recs: list, frac: float = TOP_FRAC) -> list:
    ok = [r for r in recs if not r.get("failed_case")]
    ok.sort(key=lambda r: (-float(r["u"]), r["key"]))
    return ok[: math.ceil(frac * len(recs))]


def build_bank(bench: str, kept: list) -> list:
    data = rollout.items(bench)
    bank = []
    for r in kept:
        x = data[r["item_id"]]
        if bench == "maque":
            entries = hz.maque_bank_entries(r, x["choices"])
        else:
            e = hz.hb_bank_entry(x["prompt"], r.get("reply") or "")
            entries = [e] if e else []
        for e in entries:
            bank.append({"id": f"er-{len(bank) + 1:06d}", **e, "source": {"item_id": r["item_id"], "k": r["k"], "u": r["u"]}})
    return bank


def run(bench: str, doctor: str, k: int = 4, seed: int = 6221, run_name: str | None = None, stack=None, concurrency: int = 48, log=None) -> dict:
    run_dir = common.RUNS / (run_name or f"{bench}-er-{doctor}")
    run_dir.mkdir(parents=True, exist_ok=True)
    log = log or core.RunLog(run_dir)
    stack = stack or common.l_stack(bench, [DOCTORS[doctor]] if DOCTORS[doctor] else ())
    s_text = doctor_prompt(bench, doctor)
    h0 = common.harness_with_s(bench, s_text)
    meta = {"bench": bench, "doctor": doctor, "k": k, "seed": seed, "top_frac": TOP_FRAC, "prompt_sha256": core.sha256_bytes(s_text.encode()),
            "stack": stack.describe}
    if not (run_dir / "run.json").exists():
        common.write_json(run_dir / "run.json", {"written_at": core.now_iso(), **meta})
    ids = common.pool(bench, "ref")
    jobs = [common.job(h0, i, f"er:{i}:{j}", rollout.item_seed("er", seed, doctor, i, j), j) for i in ids for j in range(k)]
    log(f"er {bench} {doctor}: {len(jobs)} rollouts on T_ref ({len(ids)} x {k})")
    recs = common.Rollouts(run_dir, stack, log, concurrency).run(jobs, "bank")
    kept = select_top(recs)
    bank = build_bank(bench, kept)
    h = common.harness_with_s(bench, s_text, bank)
    data = h.save(run_dir, 0)
    info = {"finished_at": core.now_iso(), "rollouts": len(recs), "failed_cases": sum(1 for r in recs if r.get("failed_case")),
            "kept": len(kept), "u_threshold": float(kept[-1]["u"]) if kept else None, "mean_u_all": sum(float(r["u"]) for r in recs) / len(recs),
            "mean_u_kept": sum(float(r["u"]) for r in kept) / max(1, len(kept)), "bank_entries": len(bank), "harness_sha256": data["sha256"]}
    common.write_json(run_dir / "final.json", info)
    common.write_frozen(run_dir, bench, seed, data, f"er-{doctor}")
    log(f"er done: {json.dumps(info)}")
    return info

