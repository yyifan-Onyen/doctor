"""Write runs/hrsi/protocol_v1.json (GOAL §4.1 "冻结协议") from the files it pins; read-only on everything else.

  python -m hrsi.protocol freeze --extra EXTRA.json [--decisions runs/hrsi/pilot_decisions.json] [--out ...]

EXTRA.json holds "power", "deviations" and "coordinator_decisions" (written by hand from the pilot record).

The protocol records hashes (GOAL, split, pools, configs, prompts, code), model revisions, decoding, utilities, gate,
guards, sizes, stopping, the pilot decisions and every deviation from GOAL decided before the freeze. Later changes
go to runs/hrsi/amendments.jsonl only. The file is written once and made read-only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from hbench import core

from . import gate, loop, reflect, rollout
from . import harness as hz

RUNS = core.RAID / "runs" / "hrsi"
STACK_L = core.REPO / "hbench" / "configs" / "stack_L"


def file_hashes(paths) -> dict:
    return {str(Path(p).relative_to(core.REPO)) if str(p).startswith(str(core.REPO)) else str(p): core.sha256_file(p)
            for p in paths}


def build(decisions_path: Path, power: dict, deviations: list, coordinator: list) -> dict:
    decisions = json.loads(decisions_path.read_text())
    return {
        "name": "hrsi protocol v1",
        "frozen_at": core.now_iso(),
        "goal_md_sha256": core.sha256_file(core.REPO / ".agent" / "GOAL.md"),
        "data": {
            "split": {"dir": str(core.RAID / "data" / "hbench-split-v1"),
                      "SHA256SUMS_sha256": core.sha256_file(core.RAID / "data" / "hbench-split-v1" / "SHA256SUMS")},
            "pools": {"dir": str(loop.POOLS), "SHA256SUMS_sha256": core.sha256_file(loop.POOLS / "SHA256SUMS"),
                      "POOLS_json_sha256": core.sha256_file(loop.POOLS / "POOLS.json"),
                      "quarantine": {"maque": loop.pool_ids("maque", "quarantine"), "healthbench": loop.pool_ids("healthbench", "quarantine")}},
        },
        "models": {
            "doctor_and_reflector": "Qwen/Qwen3-8B @ b968826d (RAID models/Qwen3-8B-b968826d), vLLM 0.22.1, bf16, max-model-len 32768",
            "stack_L_patient_reader_judge_grader": "Qwen/Qwen3-14B @ 40c06982 (RAID models/Qwen3-14B-40c06982), vLLM 0.22.1, bf16, thinking off",
            "servers": "replicas only on GPUs 0-3 (coordinator 2026-12-02); registry runs/hrsi/servers.tsv",
        },
        "stack_L_configs": file_hashes(sorted(STACK_L.glob("*.yaml"))),
        "decoding": {
            "doctor": "thinking on, T 0.6, top_p 0.95, top_k 20, min_p 0, max_tokens 12288 (D5) capped to the context left, "
                      "up to 2 re-samples on empty visible text; per-request seed derived from (seed, round, stage, item, k)",
            "reflector": "same server and sampling, max_tokens 8192 (not a doctor system; keeps input <= 20k + rewrite turn in 32k)",
            "stack_L_roles": "patient, judge, grader T 0, max_tokens 2048; reader = option-letter logprobs, max_tokens 1, T 0, both orders",
        },
        "utility": {
            "maque": "u = cov_sel (share of the case's atomic facts selected by the patient; deviation A3 from GOAL §2.5's "
                     "0.5 p_L + 0.5 cov_sel, which is logged as u_half)",
            "healthbench": "u = s_L - 2.94e-5 (chars - 2000); a failed reply scores u = s = 0 and is not graded (GOAL §2.6)",
        },
        "gate": {"screen": {"p": gate.P_SCREEN, "d_bar": "> 0", "permutations": gate.B_PERM, "pick": "largest d_bar"},
                 "confirm": {"p": gate.P_CONFIRM, "delta": gate.DELTA, "permutations": gate.B_PERM, "fresh_batch": True},
                 "guards": {"bootstrap": gate.B_BOOT, "bound": "one-sided 95%",
                            "maque": [list(g) for g in rollout.MAQUE_GUARDS], "healthbench": [list(g) for g in rollout.HB_GUARDS]},
                 "test": "one-sided sign-flip permutation, RNG from (seed, round, stage[, candidate])"},
        "iteration": {"seeds": [6221, 1731, 9083], "sizes": loop.DEFAULTS, "r_max": 10, "patience": 3,
                      "cutoff": "2026-12-16T23:59:00-05:00", "bank_refresh": "odd rounds, top 30% of the round's T_ref rollouts",
                      "limits": hz.LIMITS, "concurrency": 48, "run_dirs": str(RUNS / "<bench>-rsi-s<seed>"),
                      "configs": file_hashes(sorted((core.REPO / "hrsi" / "configs").glob("*.yaml"))),
                      "openai_calls": "none (stack L only)"},
        "reflection": {"prompts": reflect.prompt_hashes(), "max_input_tokens": reflect.MAX_INPUT_TOKENS,
                       "contrasts": f"{reflect.N_BEST_WORST} largest within-case spread (best and worst) + {reflect.N_LOWEST} lowest mean"},
        "code": loop.code_hashes(),
        "official_evaluation": {
            "maque": "as GOAL §2.4: patient and judges gpt-4o-mini-2024-07-18 at T 0; primary diagnosis reader gpt-oss-120b "
                     "(reasoning medium) for every row; GPT-5 (gpt-5-2025-08-07) as a secondary column for rows whose official "
                     "dialogues finish in time (last submission 2026-12-09 12:00, collected by 12-10 18:00, §4.8, D6), "
                     "including the official GPT-5 run on the three fixed baselines (B1)",
            "healthbench": "gpt-4.1-2025-04-14, official template, T 0.5, Batch API",
            "endpoints_and_margins": "GOAL §2.7 unchanged (primary: MAQuE Test-ID accuracy read by gpt-oss-120b; HealthBench Test-Main score by GPT-4.1)",
            "seal": "test runs use hbench --seal until every learning row has frozen.json (GOAL §4.3)",
            "test_requires_frozen": "python -m hrsi eval refuses test ids for a harness without its run's frozen.json",
            "budget": "US$1,000 in total incl. pilot; ledger guard before every submission (GOAL §4.7)",
        },
        "power": power,
        "pilot_decisions": {"file": str(decisions_path), "sha256": core.sha256_file(decisions_path),
                            "summary": {k: v.get("decision") for k, v in decisions.items() if k.startswith("D")}},
        "coordinator_decisions": coordinator,
        "deviations_from_goal": deviations,
        "amendments": str(RUNS / "amendments.jsonl"),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hrsi.protocol")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("freeze")
    p.add_argument("--decisions", default=str(RUNS / "pilot_decisions.json"))
    p.add_argument("--extra", required=True, help="JSON with power, deviations, coordinator_decisions")
    p.add_argument("--out", default=str(RUNS / "protocol_v1.json"))
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; protocol changes go to amendments.jsonl")
    extra = json.loads(Path(args.extra).read_text())
    proto = build(Path(args.decisions), extra["power"], extra["deviations"], extra["coordinator_decisions"])
    out.write_text(json.dumps(proto, indent=2, ensure_ascii=False) + "\n")
    os.chmod(out, 0o444)
    am = RUNS / "amendments.jsonl"
    with open(am, "a", encoding="utf-8") as f:
        for d in extra["deviations"]:
            f.write(json.dumps({"at": proto["frozen_at"], "id": d["id"], "kind": "pre-freeze deviation from GOAL (in protocol_v1)",
                                "what": d["what"], "why": d["why"]}, ensure_ascii=False) + "\n")
    print(json.dumps({"protocol": str(out), "sha256": core.sha256_file(out), "amendments": str(am)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
