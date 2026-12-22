"""GRPO learner with TRL's official GRPOTrainer (trl 1.17.1), one process per seed.

Runs in the doctor project's own runtime env (drsi/setup_runtime.sh), started by ``grpo.py fit``.
GOAL 2.4 trains two token types with two rewards: the question letters with the group-normalised
structured score S, the English reply with the group-normalised reader score Q; the structured choice
is never trained. TRL assigns one scalar advantage per completion, so every training configuration
enters the dataset twice and each row is its own GRPO group of G interviews:

* ``ask|<case>`` rows: the completion is the doctor's two letters with the patient's first answer between
  them (env_mask 0 on the answer and the chat markup). The structured form is then filled (not trained)
  and the reward is S.
* ``reply|<case>`` rows: the prompt is a freshly sampled two-question history and the completion is the
  English reply. The 20B reader decodes it and the reward is Q (0 for an empty or truncated reply).

Every interview is sampled with the trainer's colocated vLLM engine, which TRL re-syncs to the current
weights before each generation; letters are drawn from the menu with ``allowed_token_ids`` as in the
inference server. One optimizer step per generation keeps the update on-policy (importance ratio 1);
vLLM importance-sampling correction is off because menu-restricted letter log-probabilities are not
comparable with the trainer's full-vocabulary ones. loss_type "dapo" weights every trained token
equally within the batch, as the per-interview token mean of the earlier learner did.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import time

from .. import chat
from ..interview import msg
from .benchmark import STATES, SYSTEM, form, response, score, seed, start
from .rollout import decode
from .settings import STEPS

TEMP = 1.0
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_cases(schedule):
    from .study import round_cases

    by_id = {}
    for r in range(schedule["rounds"]):
        by_id.update({c["id"]: c for c in round_cases(r)})
    return by_id


def make_rollout(folder, rep, by_id, group):
    from vllm import SamplingParams

    def rollout(prompts, trainer):
        tok = trainer.processing_class
        menu = [tok.encode(c, add_special_tokens=False)[0] for c in "ABCDE"]
        forms = [tok.encode(c, add_special_tokens=False)[0] for c in "ABCDEFGHI"]
        k = trainer.state.global_step
        assert len(prompts) % group == 0
        for i in range(0, len(prompts), group):
            assert len(set(prompts[i:i + group])) == 1, "every process must hold whole groups"
        cache = folder / "rollouts" / f"{k:03}.cache.json"
        t0 = time.time()
        if cache.exists():
            eps = json.loads(cache.read_text())
            assert [e["row"] for e in eps] == prompts
        else:
            eps = []
            for i, p in enumerate(prompts):
                kind, case = p.split("|", 1)
                eps.append(dict(row=p, kind=kind, id=case, g=i % group, questions=[], calls=[],
                                history=[msg("user", start(by_id[case]))]))
            engine = trainer.vllm_generation
            if engine.enable_sleep_mode:
                engine.llm.wake_up(tags=["kv_cache"])

            def sample(histories, keys, allowed, limit):
                ids = [tok.encode(chat.prompt([msg("system", SYSTEM)] + h), add_special_tokens=False)
                       for h in histories]
                params = [SamplingParams(temperature=TEMP, top_p=1.0, max_tokens=limit, logprobs=0,
                                         allowed_token_ids=allowed, seed=seed("grpo-trl", rep, k, *key))
                          for key in keys]
                outs = engine.llm.generate([{"prompt_token_ids": x} for x in ids], params, use_tqdm=False)
                result = []
                for x, o in zip(ids, outs, strict=True):
                    s = o.outputs[0]
                    lp = [e[t].logprob for t, e in zip(s.token_ids, s.logprobs, strict=True)]
                    result.append(dict(prompt_ids=x, ids=list(s.token_ids), logprobs=lp, finish=s.finish_reason,
                                       text=tok.decode(s.token_ids, skip_special_tokens=True)))
                return result

            for turn in range(2):
                outs = sample([e["history"] for e in eps], [(e["row"], e["g"], turn) for e in eps], menu, 1)
                for e, o in zip(eps, outs, strict=True):
                    c = by_id[e["id"]]
                    pos = menu.index(o["ids"][0])
                    e["calls"].append(dict(letter=o["ids"][0], logprob=o["logprobs"][0]))
                    e["questions"].append(c["menus"][turn][pos])
                    e["history"] += [msg("assistant", "ABCDE"[pos]), msg("user", response(c, e["questions"], turn))]
            ask = [e for e in eps if e["kind"] == "ask"]
            filled = []
            for e in ask:
                h = list(e["history"])
                h[-1] = msg("user", h[-1]["content"] + "\n" + form(by_id[e["id"]]))
                filled.append(h)
            for e, o in zip(ask, sample(filled, [(e["row"], e["g"], 3) for e in ask], forms, 1), strict=True):
                c = by_id[e["id"]]
                e["decision"] = list(STATES[c["forms"][forms.index(o["ids"][0])]])
                e["reward"] = score(c, e["questions"], e["decision"])
            reply = [e for e in eps if e["kind"] == "reply"]
            outs = sample([e["history"] for e in reply], [(e["row"], e["g"], 9) for e in reply], None, 192)
            longer = [i for i, o in enumerate(outs) if o["finish"] == "length"]
            if longer:
                again = sample([reply[i]["history"] for i in longer], [(reply[i]["row"], reply[i]["g"], 9) for i in longer],
                               None, 384)
                for i, o in zip(longer, again, strict=True):
                    outs[i] = o
            meanings = decode([o["text"] for o in outs], [by_id[e["id"]]["focus"] for e in reply])
            for e, o, m in zip(reply, outs, meanings, strict=True):
                valid = bool(o["text"]) and o["finish"] == "stop"
                e.update(reply=o["text"], finish=o["finish"], meaning=m, valid=valid,
                         reward=score(by_id[e["id"]], e["questions"], m) if valid else 0,
                         prompt_ids=o["prompt_ids"], reply_ids=o["ids"], reply_logprobs=o["logprobs"])
            if engine.enable_sleep_mode:
                engine.llm.sleep(level=2)
                engine._llm_weights_sleeping = True
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(eps))
        out = dict(prompt_ids=[], completion_ids=[], logprobs=[], env_mask=[], doctor_reward=[])
        system = msg("system", SYSTEM)
        for e in eps:
            if e["kind"] == "ask":
                h = [system] + e["history"][:4]  # start, letter, first answer, letter
                prompt = tok.encode(chat.prompt(h[:2]), add_special_tokens=False)
                full = tok.encode(chat.conversation(h), add_special_tokens=False)
                if full[:len(prompt)] != prompt or tok.decode(full[-1:]) != "\n":
                    raise ValueError("Prefix mismatch")
                full = full[:-1]  # end on <|im_end|>
                where = [len(prompt), len(tok.encode(chat.prompt(h[:4]), add_special_tokens=False))]
                completion = full[len(prompt):]
                mask = [0] * len(completion)
                lps = [0.0] * len(completion)
                for pos, call in zip(where, e["calls"], strict=True):
                    if full[pos] != call["letter"]:
                        raise ValueError("Letter position mismatch")
                    mask[pos - len(prompt)] = 1
                    lps[pos - len(prompt)] = call["logprob"]
                out["prompt_ids"].append(prompt)
                out["completion_ids"].append(completion)
                out["logprobs"].append(lps)
                out["env_mask"].append(mask)
            else:
                out["prompt_ids"].append(e["prompt_ids"])
                out["completion_ids"].append(e["reply_ids"])
                out["logprobs"].append(e["reply_logprobs"])
                out["env_mask"].append([1] * len(e["reply_ids"]))
            out["doctor_reward"].append(float(e["reward"]))
        record_path = folder / "rollouts" / f"{k:03}.json"
        if not record_path.exists():
            record_path.write_text(json.dumps([{x: e.get(x) for x in ("id", "kind", "g", "questions", "decision", "reward",
                                                                      "reply", "finish", "meaning")} for e in eps]))
            asks = [e for e in eps if e["kind"] == "ask"]
            replies = [e for e in eps if e["kind"] == "reply"]
            rec = dict(step=k, round=k // STEPS, cases=len(asks) // group, paths=len(asks),
                       S=statistics.mean(e["reward"] for e in asks), Q=statistics.mean(e["reward"] for e in replies),
                       full=sum(e["reward"] == 10 for e in asks) / len(asks), seconds=round(time.time() - t0, 1))
            with (folder / "rollouts.jsonl").open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print("GRPO", rep, json.dumps(rec), flush=True)
        return out

    return rollout


def doctor_reward(completions, doctor_reward, **kwargs):
    return doctor_reward


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    folder = args.folder
    schedule = json.loads((folder / "schedule.json").read_text())
    group, micro = schedule["G"], schedule["micro"]
    per_step = len(schedule["rows"]) // schedule["steps"] * group
    if per_step % micro:
        raise ValueError("The microbatch must divide the generation batch")
    base = os.environ["DRSI_QWEN"]

    class RoundAdapters(TrainerCallback):
        """Adapter after every round (every STEPS updates), for the development curve and the test."""

        def on_step_end(self, a, state, control, model=None, **kwargs):
            if state.global_step % STEPS == 0:
                model.save_pretrained(str(folder / f"step-{state.global_step:03}"))

    config = GRPOConfig(
        output_dir=str(folder / "trainer"),
        per_device_train_batch_size=micro,
        gradient_accumulation_steps=per_step // micro,
        steps_per_generation=per_step // micro,  # one optimizer step per generation: on-policy
        num_generations=group,
        max_steps=schedule["steps"],
        learning_rate=schedule["lr"],
        lr_scheduler_type="constant",
        warmup_steps=0,
        weight_decay=0.0,
        max_grad_norm=1.0,
        beta=0.0,
        epsilon=0.2,
        loss_type="dapo",
        scale_rewards="group",
        temperature=TEMP,
        top_p=1.0,
        max_completion_length=384,
        vllm_importance_sampling_correction=False,
        shuffle_dataset=False,
        seed=args.seed,
        data_seed=args.seed,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        model_init_kwargs={"dtype": "bfloat16", "attn_implementation": "sdpa"},
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=float(os.getenv("DRSI_GRPO_VLLM_FRACTION", "0.2")),
        vllm_max_model_length=8192,
        vllm_enable_sleep_mode=os.getenv("DRSI_GRPO_SLEEP", "1") == "1",
        logging_steps=1,
        report_to="none",
        save_strategy="steps",
        save_steps=STEPS,
        dataloader_num_workers=0,
        remove_unused_columns=False,
    )
    trainer = GRPOTrainer(
        model=base,
        reward_funcs=doctor_reward,
        args=config,
        train_dataset=Dataset.from_dict({"prompt": schedule["rows"]}),
        processing_class=AutoTokenizer.from_pretrained(base),
        peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                               target_modules=TARGETS),
        rollout_func=make_rollout(folder, args.seed, load_cases(schedule), group),
        callbacks=[RoundAdapters()],
    )
    resume = any((folder / "trainer").glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=resume or None)
    (folder / f"done-{schedule['steps'] - 1:03}.json").write_text(
        json.dumps(dict(global_step=trainer.state.global_step, log_history=trainer.state.log_history)))


if __name__ == "__main__":
    main()
