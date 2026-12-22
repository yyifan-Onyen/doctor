"""Keep whole doctor-turn targets under an identical per-wave token budget."""
import argparse
import itertools
import json
import os
from pathlib import Path
import random

from datasets import Dataset, DatasetDict
from llamafactory.data.processor.supervised import SupervisedDatasetProcessor
from llamafactory.data.template import get_template_and_fix_tokenizer
from llamafactory.hparams import DataArguments
from transformers import AutoTokenizer

from . import chat
from .interview import SYSTEM, msg


def choose_targets(lengths, budget):
    rng = random.Random(6813)
    # Keep every source trajectory represented with at least one whole answer.
    mandatory = {(i, rng.randrange(len(items))) for i, items in enumerate(lengths)}
    if sum(lengths[i][j] for i, j in mandatory) > budget:
        mandatory = {(i, min(range(len(a)), key=a.__getitem__)) for i, a in enumerate(lengths)}
    left = budget - sum(lengths[i][j] for i, j in mandatory)
    if left < 0:
        raise ValueError("Budget too small to represent every trajectory")
    rest = [(i, j) for i, sizes in enumerate(lengths) for j in range(len(sizes)) if (i, j) not in mandatory]
    rng.shuffle(rest)
    reachable = {0: None}
    for i, j in rest:
        size = lengths[i][j]
        for total in list(reachable):
            if total + size <= left and total + size not in reachable:
                reachable[total + size] = (total, (i, j))
        if left in reachable:
            break
    if left not in reachable:
        raise ValueError(f"No complete-turn selection for {budget} tokens (available {sum(map(sum,lengths))})")
    keep = set(mandatory)
    while left:
        left, pair = reachable[left]
        keep.add(pair)
    return keep


def encode(path, proc, tokenizer, budget):
    winners = json.loads(path.read_text())
    examples, segments, audit = [], [], []
    for e in winners:
        history = e["history"]
        ids, labels = proc._encode_data_example(history[:-1], [history[-1]], SYSTEM, None, [], [], [])
        spans = [[j for j, _ in run] for active, run in itertools.groupby(enumerate(labels), lambda x: x[1] != -100)
                 if active]
        if len(spans) != 3:
            raise ValueError("Each training example needs three completed doctor turns")
        for t, span in enumerate(spans):
            prefix = tokenizer.encode(chat.prompt([msg("system", SYSTEM)] + history[:2*t+1]),
                                      add_special_tokens=False)
            expected = tokenizer.encode(history[2*t+1]["content"] + "<|im_end|>\n", add_special_tokens=False)
            if prefix != ids[:span[0]] or [labels[j] for j in span] != expected:
                raise ValueError(f"Conversation or loss mask mismatch for {e['id']} turn {t+1}")
        examples.append(dict(input_ids=ids, labels=labels, attention_mask=[1]*len(ids)))
        segments.append(spans)
    lengths = [[len(s) for s in row] for row in segments]
    keep = choose_targets(lengths, budget)
    for i, spans in enumerate(segments):
        for j, span in enumerate(spans):
            selected = (i, j) in keep
            audit.append(dict(id=winners[i]["id"], turn=j+1, selected=selected, tokens=len(span)))
            if not selected:
                for pos in span:
                    examples[i]["labels"][pos] = -100
    if sum(v != -100 for row in examples for v in row["labels"]) != budget:
        raise ValueError("Supervision budget mismatch")
    return examples, audit


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("waves", type=Path, nargs="+")
    p.add_argument("--budget", type=int, required=True)
    a = p.parse_args()
    tok = AutoTokenizer.from_pretrained(os.environ["DRSI_QWEN"])
    config = DataArguments(template="qwen3", enable_thinking=False, cutoff_len=3072, train_on_prompt=False,
                           mask_history=False)
    proc = SupervisedDatasetProcessor(get_template_and_fix_tokenizer(tok, config), tok, None, config)
    examples, audit = [], []
    for path in a.waves:
        new, records = encode(path, proc, tok, a.budget)
        examples.extend(new)
        audit.extend(records)
    DatasetDict(train=Dataset.from_list(examples)).save_to_disk(str(a.output / "tokenized"))
    (a.output / "mask_audit.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
