"""Encode each selected interview as one training row with assistant-only losses."""
import json
import os
from pathlib import Path
import sys
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer
from .. import chat
from ..interview import msg
from .benchmark import SYSTEM
from .settings import BATCH

def tokens(tok, text):
    return tok.encode(text, add_special_tokens=False)

def encode(rows, tok):
    examples=[]
    for ep in rows:
        # Amendment 1: a reply that contains thinking markers (leaked reasoning) cannot be a non-thinking
        # doctor turn; it counts as invalid, so only the two question letters are supervised.
        if "<think>" in ep["reply"] or "</think>" in ep["reply"]:
            ep=dict(ep,reply="",valid=False)
        history=[msg("system",SYSTEM)]+ep["history"]+[msg("assistant",ep["reply"])]
        chat.check(tok, history)
        ids=tokens(tok, chat.conversation(history))
        lab=[-100]*len(ids)
        for i in (2,4,6):
            # The prompt for turn i is exactly what the rollout worker sent to vLLM.
            begin=tokens(tok, chat.prompt(history[:i]))
            end=tokens(tok, chat.conversation(history[:i+1]))
            if begin != ids[:len(begin)] or end != ids[:len(end)]:
                raise ValueError("Training and inference prefixes differ")
            if i==6 and not ep["valid"]:
                continue
            target=tokens(tok, history[i]["content"]+"<|im_end|>\n")
            if ids[len(begin):len(end)]!=target:
                raise ValueError("Assistant mask includes non-response tokens")
            lab[len(begin):len(end)]=target
        if len(ids)>2048:
            raise ValueError("Interview exceeds training cutoff")
        examples.append(dict(input_ids=ids,labels=lab,attention_mask=[1]*len(ids)))
    return examples

if __name__=="__main__":
    folder,pool=map(Path,sys.argv[1:])
    records=json.loads(pool.read_text())
    if not records or len(records)%BATCH or len({r["id"] for r in records})!=len(records):
        raise ValueError(f"Training pools need unique cases in whole batches of {BATCH}")
    # The selection ablations without the full-score gate ("random", "nofilter") may train imperfect paths.
    if os.getenv("DRSI_VARIANT","rsi") in ("rsi","plain") and any(r["decision_score"]!=10 for r in records):
        raise ValueError("Only fully correct paths may be trained")
    examples=encode(records,AutoTokenizer.from_pretrained(os.environ["DRSI_QWEN"]))
    DatasetDict(train=Dataset.from_list(examples)).save_to_disk(str(folder/"tokens"))
    (folder/"audit.json").write_text(json.dumps(dict(n=len(records),tokens=sum(sum(x!=-100 for x in a["labels"]) for a in examples),
                                                    complete_prose=sum(e["valid"] for e in records),
                                                    thinking_masked=sum("think>" in e["reply"] for e in records))))
