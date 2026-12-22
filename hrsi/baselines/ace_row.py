"""Row 8: Qwen3-8B + ACE (GOAL §4.3), on the authors' code (github.com/ace-agent/ace @ 82709de0, vendored unmodified
in vendor/ace; vendor/README.md).

  python -m hrsi.baselines ace --bench maque|healthbench --seed S [--budget N] [--run-name NAME]

What is the authors' code and what is ported:
- Reflector and Curator are the authors' classes (ace.core.reflector / ace.core.curator: their prompts, JSON parsing,
  ADD-only operations, ComBEE proposal + LLM reducer) and the playbook functions of playbook_utils (bullet format,
  helpful / harmful counters, apply_curator_operations). Their LLM calls go through `ChatShim`, an OpenAI-client
  stand-in that sends the prompt to the Qwen3-8B reflector of stack L (thinking on, its sampling and max_tokens; the
  authors' temperature 0 and max_tokens are not used because GOAL §4.3 makes all three ACE roles the same Qwen3-8B).
- The training loop is a port of ACEBatch._offline_train / _train_batch (ace/ace_batch.py): per mini-batch, phase 1
  (generate; for a failed sample up to max_num_rounds = 3 reflect -> re-generate with the reflection; for a correct
  sample one tagging reflection), phase 2 (tag counts applied once; reflections duplicated x2 and shuffled; floor(sqrt
  n) curator groups propose ADD operations from the same playbook; the reducer merges them; applied once), periodic
  validation keeping the best playbook (strictly higher score). Phase 3 (post-curation re-generation) only records
  accuracy and does not change the playbook, so it is skipped and the aligned rollout budget goes to learning.
- The Generator is the doctor itself: a harness rollout (hrsi.rollout) of H_0 whose system prompt is the official
  prompt followed by the playbook (and, when re-generating, the reflection). The doctor does not cite bullet ids, so
  the reflector is shown every bullet of the playbook.
Settings (decided 2026-12-03, runs/hrsi/amendments.jsonl): batch size = the harness-RSI batch b (24 MAQuE, 32
HealthBench); correctness = the stack-L reader's argmax is the true diagnosis (MAQuE) or the criteria share s >= 0.5
(HealthBench, which has no single answer); feedback text = the §3.4 view (common.split_view); MAQuE uses the
ground-truth prompts (true diagnosis), HealthBench the no-ground-truth ones (the rubric is in the feedback); playbook
token budget 6,000 (curator prompt and hard cap: operations that would exceed it are dropped, last first);
validation on the gepa_val pool after every >= 100 training samples (eval_steps 100) and at the end; epochs over T_ref
repeat until the doctor-rollout budget (row 9's mean, including validation rollouts) is spent (training stops once
the rollouts so far plus one validation pass reach it; the last batch may overshoot by its re-generations); the authors' defaults
otherwise (no bullet-point de-duplication, augmented shuffling x2, initial playbook sections).
Output: runs/hrsi/<bench>-ace-s<seed>/ with state.json (resumable at batch boundaries), batches.jsonl, playbooks/,
llm_calls.jsonl, rollouts/, frozen.json (+ harness/v000.json with the best playbook in S).
"""
from __future__ import annotations

import concurrent.futures
import copy
import json
import random
import sys
import time
import types
from pathlib import Path

from hbench import core

from .. import rollout
from . import common

VENDOR = Path(__file__).resolve().parent / "vendor" / "ace"
BATCH = {"maque": 24, "healthbench": 32}
MAX_NUM_ROUNDS = 3
EVAL_STEPS = 100
AUG_FACTOR = 2
TOKEN_BUDGET = 6000
HB_CORRECT_S = 0.5
PLAYBOOK_HEADER = ("## Playbook (curated strategies and insights from past consultations; read it carefully, apply the relevant "
                   "strategies, and avoid the common mistakes it lists)")
REFLECTION_HEADER = "## Reflection on your previous attempt at this case"


def _ace():
    """Import the vendored authors' modules. python-dotenv is stubbed so that their utils.py cannot load the project .env
    (and its API key) into this process."""
    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))
    sys.modules.setdefault("dotenv", types.SimpleNamespace(load_dotenv=lambda *a, **k: False))
    import playbook_utils  # noqa: PLC0415
    from ace.core.curator import Curator  # noqa: PLC0415
    from ace.core.reflector import Reflector  # noqa: PLC0415
    from ace.ace_batch import ACEBatch  # noqa: PLC0415

    return types.SimpleNamespace(pu=playbook_utils, Reflector=Reflector, Curator=Curator,
                                 empty_playbook=ACEBatch._initialize_empty_playbook(None))  # noqa: SLF001


class ChatShim:
    """OpenAI-client stand-in for the authors' timed_llm_call: client.chat.completions.create(**params). The prompt goes
    to the stack-L reflector (its own sampling, a per-call seed); a failed call returns empty text, which their parsers
    treat as no tags / no operations."""

    def __init__(self, client: core.RoleClient, run_dir: Path, seed: int):
        self.client, self.path, self.seed = client, run_dir / "llm_calls.jsonl", seed
        self.n = len(core.read_jsonl(self.path)) if self.path.exists() else 0
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create))

    def create(self, model=None, messages=None, **_ignored):
        self.n += 1
        client = copy.copy(self.client)
        client.sampling_seed = rollout.item_seed(self.seed, "ace-llm", self.n)
        try:
            rec = client.chat(messages, calls=[], purpose=f"ace:{model}")
            text, usage, err = rec["visible"], rec.get("usage_all_attempts") or {}, None
        except core.CallFailed as e:
            text, usage, err = "", (e.record or {}).get("usage_all_attempts") or {}, str(e)[:300]
        common.append_jsonl(self.path, {"at": core.now_iso(), "n": self.n, "role": model, "prompt_sha256": core.sha256_json(messages),
                                        "visible": text, "usage": usage, "error": err})
        msg = types.SimpleNamespace(content=text)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)],
                                     usage=types.SimpleNamespace(prompt_tokens=usage.get("prompt_tokens") or 0,
                                                                 completion_tokens=usage.get("completion_tokens") or 0))


class AceRun:
    def __init__(self, bench: str, seed: int, budget: int, run_dir: Path, stack, refl, log, concurrency: int = 48):
        self.bench, self.seed, self.budget, self.dir, self.log = bench, seed, budget, run_dir, log
        self.A = _ace()
        shim = ChatShim(refl, run_dir, seed)
        self.reflector = self.A.Reflector(shim, "hrsi", "reflector")
        self.curator = self.A.Curator(shim, "hrsi", "curator")
        self.rolls = common.Rollouts(run_dir, stack, log, concurrency)
        self.data = rollout.items(bench)
        self.s0 = common.hz.initial(bench)["S"]
        self.train = common.pool(bench, "ref")
        self.val = common.pool(bench, "gepa_val")
        (run_dir / "playbooks").mkdir(exist_ok=True)
        self.state_path = run_dir / "state.json"
        self.st = json.loads(self.state_path.read_text()) if self.state_path.exists() else {
            "playbook": self.A.empty_playbook, "next_global_id": 1, "epoch": 1, "cursor": 0, "samples": 0, "batches": 0,
            "last_val_samples": 0, "best_val": 0.0, "best_playbook": self.A.empty_playbook, "best_at": None, "vals": [], "done": False}

    # ------------------------------------------------------------------------- generator = doctor rollouts
    def harness(self, playbook: str, reflection: str | None = None):
        s = self.s0 + ("\n\n" if self.s0.strip() else "") + PLAYBOOK_HEADER + "\n" + playbook.strip()
        if reflection:
            s += "\n\n" + REFLECTION_HEADER + "\n" + reflection.strip()
        return common.harness_with_s(self.bench, s)

    def generate(self, items: list, playbooks: list, reflections: list, tag: str) -> list:
        jobs = []
        for i, pb, rf in zip(items, playbooks, reflections):
            h = self.harness(pb, rf)
            sha = h.sha256()
            jobs.append(common.job(h, i, f"ace:{tag}:{i}:{sha[:12]}", rollout.item_seed("ace", self.seed, tag, i, sha)))
        return self.rolls.run(jobs, tag.split(":")[0])

    def correct(self, r: dict) -> bool:
        return bool(r.get("correct")) if self.bench == "maque" else float(r.get("s") or 0.0) >= HB_CORRECT_S

    def reflect_inputs(self, r: dict) -> dict:
        x = self.data[r["item_id"]]
        v = common.split_view(self.bench, r, x)
        if self.bench == "maque":
            q = f"Case ({x['category']}). Candidates: {'; '.join(x['choices'])}."
            pred = (r.get("reader") or {}).get("argmax") or "(none)"
            return {"question": q, "reasoning_trace": v["Generated Outputs"], "predicted_answer": pred, "ground_truth": x["answer"],
                    "environment_feedback": v["Feedback"], "context": q}
        return {"question": v["Inputs"], "reasoning_trace": v["Generated Outputs"], "predicted_answer": v["Generated Outputs"],
                "ground_truth": None, "environment_feedback": v["Feedback"], "context": v["Inputs"]}

    def reflect(self, r: dict, playbook: str, call_id: str) -> tuple:
        a = self.reflect_inputs(r)
        bullets = self.A.pu.extract_playbook_bullets(playbook, self.bullet_ids(playbook))
        content, tags, _ = self.reflector.reflect(question=a["question"], reasoning_trace=a["reasoning_trace"],
                                                  predicted_answer=a["predicted_answer"], ground_truth=a["ground_truth"],
                                                  environment_feedback=a["environment_feedback"], bullets_used=bullets,
                                                  use_ground_truth=a["ground_truth"] is not None, call_id=call_id)
        return content, tags or []

    def bullet_ids(self, playbook: str) -> list:
        return [p["id"] for p in (self.A.pu.parse_playbook_line(line) for line in playbook.split("\n")) if p]

    # ------------------------------------------------------------------------- one mini-batch (ACEBatch._train_batch)
    def train_batch(self, items: list, step0: int, total: int) -> dict:
        pb0 = self.st["playbook"]
        n = len(items)
        res = [{"item": i, "local": pb0, "tags": [], "reflection": "(empty)", "rounds": 0} for i in items]
        recs = self.generate(items, [pb0] * n, [None] * n, f"gen:e{self.st['epoch']}:s{step0}")
        pre = [self.correct(r) for r in recs]
        pending = list(range(n))
        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
            # correct samples: one tagging reflection; wrong samples: rounds of reflect -> re-generate
            futs = {ex.submit(self.reflect, recs[k], pb0, f"train_s{step0 + k}_reflect_on_correct"): k for k in range(n) if pre[k]}
            for f in concurrent.futures.as_completed(futs):
                k = futs[f]
                res[k]["reflection"], res[k]["tags"] = f.result()
            pending = [k for k in range(n) if not pre[k]]
            cur = {k: recs[k] for k in pending}
            for rnd in range(MAX_NUM_ROUNDS):
                if not pending:
                    break
                futs = {ex.submit(self.reflect, cur[k], res[k]["local"], f"train_s{step0 + k}_round_{rnd}"): k for k in pending}
                for f in concurrent.futures.as_completed(futs):
                    k = futs[f]
                    content, tags = f.result()
                    res[k]["reflection"] = content
                    res[k]["tags"] += tags
                    res[k]["rounds"] = rnd + 1
                    if tags:
                        res[k]["local"] = self.A.pu.update_bullet_counts(res[k]["local"], tags)
                if self.rolls.count >= self.budget:
                    break
                regen = self.generate([items[k] for k in pending], [res[k]["local"] for k in pending],
                                      [res[k]["reflection"] for k in pending], f"regen:e{self.st['epoch']}:s{step0}:r{rnd}")
                for k, r in zip(pending, regen):
                    cur[k] = r
                pending = [k for k in pending if not self.correct(cur[k])]
        # phase 2: tags once, ComBEE groups, reducer, apply once
        all_tags = [t for x in res for t in x["tags"]]
        playbook = self.A.pu.update_bullet_counts(pb0, all_tags) if all_tags else pb0
        records = [{"sample_number": step0 + k, "reflection": x["reflection"], "context": self.reflect_inputs(recs[k])["context"]}
                   for k, x in enumerate(res)]
        n_orig = len(records)
        records = [r for r in records for _ in range(AUG_FACTOR)]
        random.Random(rollout.item_seed(self.seed, "ace-shuffle", step0, self.st["epoch"])).shuffle(records)
        groups = self.split_groups(records, max(1, min(int(n_orig ** 0.5), len(records))))
        last_step = step0 + n - 1
        stats = self.A.pu.get_playbook_stats(playbook)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(groups)) as ex:
            futs = [ex.submit(self.propose, g, playbook, last_step, total, stats, gi + 1) for gi, g in enumerate(groups)]
            op_groups = [f.result() for f in futs]
        op_groups = [g for g in op_groups if g["operations"]]
        ops = []
        if op_groups:
            ops, _ = self.curator.aggregate_operations(current_playbook=playbook, operation_groups=op_groups, current_step=last_step,
                                                       total_samples=total, token_budget=TOKEN_BUDGET, playbook_stats=stats,
                                                       call_id=f"train_s{last_step}_reducer")
        new_pb, next_id, applied, dropped = self.apply_capped(playbook, ops or [])
        self.st["playbook"], self.st["next_global_id"] = new_pb, next_id
        return {"items": items, "pre_correct": sum(pre), "rounds": [x["rounds"] for x in res], "n_tags": len(all_tags),
                "groups": len(groups), "proposed": sum(len(g["operations"]) for g in op_groups), "applied": applied, "dropped_over_cap": dropped,
                "playbook_tokens": common.hz.n_tokens(new_pb)}

    @staticmethod
    def split_groups(records: list, k: int) -> list:
        base, rem = divmod(len(records), k)
        out, off = [], 0
        for g in range(k):
            size = base + (1 if g < rem else 0)
            if size:
                out.append(records[off: off + size])
            off += size
        return out

    def propose(self, group: list, playbook: str, step: int, total: int, stats: dict, gid: int) -> dict:
        refl = "\n\n---\n\n".join(f"[Sample {r['sample_number']}] {r['reflection']}" for r in group if r["reflection"] != "(empty)") or "(empty)"
        ctx = "\n\n---\n\n".join(f"[Sample {r['sample_number']}] {r['context']}" for r in group if r["context"])
        ops, _ = self.curator.propose_operations(current_playbook=playbook, recent_reflection=refl, question_context=ctx, current_step=step,
                                                 total_samples=total, token_budget=TOKEN_BUDGET, playbook_stats=stats,
                                                 use_ground_truth=self.bench == "maque", call_id=f"train_s{step}_group_{gid}")
        return {"group_id": gid, "sample_numbers": [r["sample_number"] for r in group], "operations": ops}

    def apply_capped(self, playbook: str, ops: list) -> tuple:
        """apply_curator_operations, dropping operations from the end while the result exceeds TOKEN_BUDGET tokens."""
        for keep in range(len(ops), -1, -1):
            new_pb, next_id = self.A.pu.apply_curator_operations(playbook, ops[:keep], self.st["next_global_id"])
            if common.hz.n_tokens(new_pb) <= TOKEN_BUDGET or keep == 0:
                return new_pb, next_id, keep, len(ops) - keep
        return playbook, self.st["next_global_id"], 0, len(ops)

    # ------------------------------------------------------------------------- validation and driver
    def validate(self, playbook: str) -> float:
        h = self.harness(playbook)
        sha = h.sha256()
        jobs = [common.job(h, i, f"ace:val:{sha[:16]}:{i}", rollout.item_seed("ace-val", self.seed, sha, i)) for i in self.val]
        recs = self.rolls.run(jobs, "val")
        return sum(float(r["u"]) for r in recs) / len(recs)

    def save(self) -> None:
        self.st["rollouts"] = self.rolls.count
        self.st["updated_at"] = core.now_iso()
        common.write_json(self.state_path, self.st)

    def maybe_validate(self, force: bool = False) -> None:
        if not force and self.st["samples"] - self.st["last_val_samples"] < EVAL_STEPS:
            return
        score = self.validate(self.st["playbook"])
        self.st["vals"].append({"samples": self.st["samples"], "score": score, "rollouts": self.rolls.count,
                                "playbook_sha256": core.sha256_bytes(self.st["playbook"].encode())})
        self.st["last_val_samples"] = self.st["samples"]
        if score > self.st["best_val"]:
            self.st["best_val"], self.st["best_playbook"], self.st["best_at"] = score, self.st["playbook"], self.st["samples"]
        self.log(f"ace val after {self.st['samples']} samples: {score:.4f} (best {self.st['best_val']:.4f}), rollouts {self.rolls.count}")

    def run(self) -> dict:
        b = BATCH[self.bench]
        total = len(self.train)
        while not self.st["done"]:
            if self.rolls.count + len(self.val) >= self.budget:  # keep room for the final validation
                break
            if self.st["cursor"] >= total:
                self.st["epoch"] += 1
                self.st["cursor"] = 0
            items = self.train[self.st["cursor"]: self.st["cursor"] + b]
            t0 = time.time()
            info = self.train_batch(items, self.st["cursor"] + 1, total)
            self.st["cursor"] += len(items)
            self.st["samples"] += len(items)
            self.st["batches"] += 1
            (self.dir / "playbooks" / f"b{self.st['batches']:04d}.txt").write_text(self.st["playbook"], encoding="utf-8")
            common.append_jsonl(self.dir / "batches.jsonl", {"at": core.now_iso(), "epoch": self.st["epoch"], "batch": self.st["batches"],
                                                             "wall_s": round(time.time() - t0, 1), "rollouts": self.rolls.count, **info})
            self.log(f"ace batch {self.st['batches']} (epoch {self.st['epoch']}): pre-correct {info['pre_correct']}/{len(items)}, "
                     f"+{info['applied']} bullets, playbook {info['playbook_tokens']} tokens, rollouts {self.rolls.count}/{self.budget}")
            if self.rolls.count + len(self.val) < self.budget:
                self.maybe_validate()
            self.save()
        if not self.st["done"]:
            if self.st["last_val_samples"] != self.st["samples"]:
                self.maybe_validate(force=True)
            self.st["done"] = True
            self.save()
        return self.st


def run(bench: str, seed: int, budget: int | None = None, run_name: str | None = None, stack=None, refl=None,
        concurrency: int = 48, log=None) -> dict:
    run_dir = common.RUNS / (run_name or f"{bench}-ace-s{seed}")
    run_dir.mkdir(parents=True, exist_ok=True)
    log = log or core.RunLog(run_dir)
    b9 = None if budget else common.row9_rollouts(bench)
    budget = int(budget or b9["mean"])
    stack = stack or common.l_stack(bench)
    refl = refl or common.reflector(bench)
    meta = {"bench": bench, "seed": seed, "rollout_budget": budget, "row9": b9, "ace_commit": (VENDOR / "COMMIT").read_text().strip(),
            "batch_size": BATCH[bench], "max_num_rounds": MAX_NUM_ROUNDS, "eval_steps": EVAL_STEPS, "augmented_shuffling_factor": AUG_FACTOR,
            "playbook_token_budget": TOKEN_BUDGET, "hb_correct_s": HB_CORRECT_S, "stack": stack.describe, "reflector": refl.describe()}
    if not (run_dir / "run.json").exists():
        common.write_json(run_dir / "run.json", {"written_at": core.now_iso(), **meta})
    elif json.loads((run_dir / "run.json").read_text())["rollout_budget"] != budget:
        raise SystemExit(f"{run_dir}: budget differs from the recorded one")
    log(f"ace {bench} seed {seed}: rollout budget {budget}, batch {BATCH[bench]}")
    ace = AceRun(bench, seed, budget, run_dir, stack, refl, log, concurrency)
    st = ace.run()
    h = ace.harness(st["best_playbook"])
    data = h.save(run_dir, 0)
    final = {"finished_at": core.now_iso(), "best_val": st["best_val"], "best_at_samples": st["best_at"], "samples": st["samples"],
             "epochs": st["epoch"], "rollouts_run": ace.rolls.count, "playbook_tokens": common.hz.n_tokens(st["best_playbook"]),
             "harness_sha256": data["sha256"]}
    common.write_json(run_dir / "final.json", final)
    common.write_frozen(run_dir, bench, seed, data, "ace", best_val=st["best_val"])
    log(f"ace done: {json.dumps(final)}")
    return final

