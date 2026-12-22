"""Row 7: Qwen3-8B + GEPA (GOAL §4.3), with the authors' `gepa` package 0.1.4 (vendored unmodified, vendor/README.md).

  python -m hrsi.baselines gepa --bench maque|healthbench --seed S [--budget N] [--run-name NAME]

- One text component, the doctor's system prompt S ("system_prompt"); the rest of the harness is H_0 (no rules, empty
  bank, modules off), so a candidate is H_0 with S replaced. S <= 6,000 tokens; on MAQuE S must contain {choices}: a
  proposal without it gets the official sentence " The diagnosis must be one of the following choices: {choices}."
  appended (recorded per candidate); a proposal over 6,000 tokens scores 0 on its minibatch without rollouts.
- trainset = T_ref, valset = the frozen gepa_val pool (150 / 300 cases drawn from T_scr), metric = the stack-L utility u
  of one rollout (MAQuE cov_sel, HealthBench s - length penalty), feedback = the §3.4 view of the rollout
  (common.split_view), reflection LM = the Qwen3-8B reflector (stack_L/reflector.yaml, thinking on).
- max_metric_calls = row 9's mean actual rollouts on the benchmark (common.row9_rollouts), one metric call = one
  rollout; candidate selection Pareto; every other argument is the package default (minibatch 3, no merge, ...).
- GEPA's own state (run_dir/gepa) makes the run resumable; rollouts are cached per (candidate, items) call.
Output: runs/hrsi/<bench>-gepa-s<seed>/ with gepa/ (package state), rollouts/, candidates.jsonl, final.json (best
candidate by mean valset score, as GEPAResult.best_candidate) and frozen.json (the harness to test, hrsi harness JSON).
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

from hbench import core

from .. import rollout
from . import common

VENDOR = Path(__file__).resolve().parent / "vendor"
COMPONENT = "system_prompt"


def _gepa():
    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))
    import gepa  # noqa: PLC0415

    return gepa


class DoctorPromptAdapter:
    """gepa.GEPAAdapter for the doctor's system prompt under stack L."""

    def __init__(self, bench: str, seed: int, rolls: common.Rollouts, run_dir: Path, log):
        self.bench, self.seed, self.rolls, self.dir, self.log = bench, seed, rolls, run_dir, log
        self.data = rollout.items(bench)
        self.seen: set = set()
        self.propose_new_texts = None  # use GEPA's default proposer (reflection_lm)

    def _harness(self, candidate: dict):
        text, repaired = common.repair_s(self.bench, candidate[COMPONENT])
        h = common.harness_with_s(self.bench, text)
        sha = h.sha256()
        if sha not in self.seen:
            self.seen.add(sha)
            common.append_jsonl(self.dir / "candidates.jsonl", {"at": core.now_iso(), "harness_sha256": sha, "repaired_choices": repaired,
                                                                 "tokens": common.hz.n_tokens(text), "ok": common.s_ok(text), "S": text})
        return h, common.s_ok(text)

    def evaluate(self, batch, candidate, capture_traces=False):
        gepa = _gepa()
        h, ok = self._harness(candidate)
        if not ok:  # over the 6,000-token cap: not run, scored 0, no metric calls
            out = [{"item_id": str(i), "invalid": "S over 6000 tokens"} for i in batch]
            traj = [{"item_id": str(i), "record": None} for i in batch] if capture_traces else None
            return gepa.EvaluationBatch(outputs=out, scores=[0.0] * len(batch), trajectories=traj, num_metric_calls=0)
        sha = h.sha256()
        jobs = [common.job(h, i, f"gepa:{sha[:16]}:{i}", rollout.item_seed("gepa", self.seed, sha, i)) for i in batch]
        recs = self.rolls.run(jobs, "eval")
        scores = [float(r["u"]) for r in recs]
        out = [{"item_id": r["item_id"], "u": r["u"]} for r in recs]
        traj = [{"item_id": r["item_id"], "record": r} for r in recs] if capture_traces else None
        return gepa.EvaluationBatch(outputs=out, scores=scores, trajectories=traj)

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        rows = []
        for t in eval_batch.trajectories or []:
            if t["record"] is None:
                rows.append({"Inputs": "(not run)", "Generated Outputs": "(none)",
                             "Feedback": "The instruction is longer than the 6,000-token limit; it was not tried."})
            else:
                rows.append(common.split_view(self.bench, t["record"], self.data[t["item_id"]]))
        return {c: rows for c in components_to_update}


class FileLogger:
    """GEPA LoggerProtocol: the package's progress messages go to <run_dir>/gepa.log instead of stdout."""

    def __init__(self, path: Path):
        self.path = path

    def log(self, message: str) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(f"[{core.now_iso()}] {message}\n")


class ReflectionLM:
    """GEPA LanguageModel: the stack-L reflector (Qwen3-8B, thinking), visible text only, every call logged."""

    def __init__(self, client: core.RoleClient, run_dir: Path, seed: int):
        self.client, self.path, self.seed = client, run_dir / "reflection_calls.jsonl", seed
        self.n = len(core.read_jsonl(self.path)) if self.path.exists() else 0

    def __call__(self, prompt) -> str:
        msgs = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        self.n += 1
        client = copy.copy(self.client)
        client.sampling_seed = rollout.item_seed(self.seed, "gepa-reflect", self.n)
        try:
            out = client.chat(msgs, calls=[], purpose="gepa_reflect")
        except core.CallFailed as e:  # e.g. thinking ran out of tokens: GEPA's proposer then finds no ``` block and skips
            out = {"visible": "", "usage_all_attempts": (e.record or {}).get("usage_all_attempts"), "error": str(e)[:300]}
        common.append_jsonl(self.path, {"at": core.now_iso(), "n": self.n, "prompt_sha256": core.sha256_json(msgs),
                                        "visible": out["visible"], "usage": out.get("usage_all_attempts"), "error": out.get("error")})
        return out["visible"]


def run(bench: str, seed: int, budget: int | None = None, run_name: str | None = None, stack=None, refl=None,
        concurrency: int = 48, log=None) -> dict:
    gepa = _gepa()
    run_dir = common.RUNS / (run_name or f"{bench}-gepa-s{seed}")
    run_dir.mkdir(parents=True, exist_ok=True)
    log = log or core.RunLog(run_dir)
    b9 = None if budget else common.row9_rollouts(bench)
    budget = int(budget or b9["mean"])
    stack = stack or common.l_stack(bench)
    refl = refl or common.reflector(bench)
    meta = {"bench": bench, "seed": seed, "max_metric_calls": budget, "row9": b9, "gepa_version": "0.1.4",
            "trainset": "T_ref", "valset": "gepa_val", "component": COMPONENT, "stack": stack.describe, "reflector": refl.describe()}
    if not (run_dir / "run.json").exists():
        common.write_json(run_dir / "run.json", {"written_at": core.now_iso(), **meta})
    elif json.loads((run_dir / "run.json").read_text())["max_metric_calls"] != budget:
        raise SystemExit(f"{run_dir}: budget differs from the recorded one")
    rolls = common.Rollouts(run_dir, stack, log, concurrency)
    adapter = DoctorPromptAdapter(bench, seed, rolls, run_dir, log)
    seed_text = common.hz.initial(bench)["S"]
    log(f"gepa {bench} seed {seed}: max_metric_calls {budget}, |T_ref| {len(common.pool(bench, 'ref'))}, |val| {len(common.pool(bench, 'gepa_val'))}")
    t0 = time.time()
    res = gepa.optimize(seed_candidate={COMPONENT: seed_text}, trainset=common.pool(bench, "ref"), valset=common.pool(bench, "gepa_val"),
                        adapter=adapter, reflection_lm=ReflectionLM(refl, run_dir, seed), candidate_selection_strategy="pareto",
                        max_metric_calls=budget, run_dir=str(run_dir / "gepa"), seed=seed, display_progress_bar=False,
                        logger=FileLogger(run_dir / "gepa.log"))
    best = res.best_candidate
    text, repaired = common.repair_s(bench, best[COMPONENT])
    h = common.harness_with_s(bench, text)
    final = {"finished_at": core.now_iso(), "wall_s": round(time.time() - t0, 1), "best_idx": res.best_idx,
             "val_score": res.val_aggregate_scores[res.best_idx], "n_candidates": len(res.candidates),
             "total_metric_calls": res.total_metric_calls, "rollouts_run": rolls.count, "repaired_choices": repaired,
             "harness_sha256": h.sha256()}
    common.write_json(run_dir / "final.json", final)
    data = h.save(run_dir, 0)
    common.write_frozen(run_dir, bench, seed, data, "gepa", **{k: final[k] for k in ("val_score", "total_metric_calls")})
    log(f"gepa done: {json.dumps(final)}")
    return final
