"""Read each atomic assertion, including flipped versions, in both orders."""
from collections import Counter
import itertools
import os
import time
import re

from . import link_author as src, panel, seal
from .engine import checksum,identity
from .infer import key

FOLDER=src.ROOT
NAME="mistral"
LIMIT=10
LABELS=(src.SHAPES,src.COLORS)


def query(line,part,reverse):
    a,b=LABELS[part][::1-2*reverse]
    after=("Which symbol actually marked the map?" if part==0 else
           "What colour did the star actually have?")
    return ("Two different symbols marked two objects, one symbol on each. Each symbol "
            "had a different colour. Interpret what the speaker actually did. Ignore "
            "abandoned plans. Choose C if the sentence alone does not determine the "
            f"answer or contradicts itself.\nSpeaker: {line}.\n{after}\n"
            f"A. {a}\nB. {b}\nC. Insufficient or conflicting information\nReply only A, B or C.")


def checks():
    singles=[
        (0,0,"The map has a star and the ticket has a ring"),
        (0,1,"I used a star for the ticket, a ring for the map"),
        (1,0,"The star is green and the ring is yellow"),
        (1,1,"It is a green ring and a yellow star"),
        (0,2,"I used my pencil to mark the map and the ticket"),
        (1,2,"There is a green and a yellow shape, one star and one ring"),
        (0,0,"I thought of giving the map a ring but gave it a star, using the ring for the ticket"),
        (0,1,"It was a ring rather than a star that I put on the map"),
        (1,1,"I rejected green and used yellow for the star"),
        (1,0,"The ring was yellow and the star was not"),
    ]
    return [(query(s,part,j),i,j,y) for i,(part,y,s) in enumerate(singles) for j in (0,1)]


def tests(row):
    for side,swap,order in itertools.product((0,1),repeat=3):
        key_text=src.transform(row["key"],swap,swap)
        text=src.split(key_text)[side]
        yield query(text,side,order),side,swap,order


def specification():
    return dict(reader=NAME,config=panel.MODELS[NAME],code=identity(__file__),
                inherited=identity(panel.__file__),calibration=checksum(checks()),limit=LIMIT,
                selection="both isolated sentences, original and swapped, both orders")


def decode(answer,reverse):
    t=answer["text"].strip()
    if answer["finish"]!="stop":
        return -1
    m=re.fullmatch(r"\s*([ABC])\.?\s*",t)
    if m is None:
        return -1
    value="ABC".index(m[1])
    return value if value==2 else value^reverse


def order(rows):
    prompts={p for p,_,_,_ in checks()}
    prompts.update(p for r in rows for p,_,_,_ in tests(r))
    return sorted(prompts,key=lambda p:(key("link-blind",p),p))


def run(board):
    from .author2 import hardware
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    from vllm import LLM, SamplingParams
    import pathlib
    hardware({4:4,8:5}[board])
    seal.attest(NAME)
    rows=seal.read(FOLDER/"corpus.json")["rows"]
    spec=specification()
    identifiers=order(rows)
    path=FOLDER/"audit.json"
    assert seal.read(FOLDER/"procedure.json")["judge"]==checksum(spec)
    if path.exists():
        assert seal.read(path)["prompts"]==checksum(identifiers)
        return
    model=pathlib.Path(os.environ["R"])/"models"/panel.MODELS[NAME]
    tok=MistralTokenizer.from_file(str(model/"tekken.json"))
    # Small context and eager execution leave the other job's memory intact.
    net=LLM(model=str(model),tokenizer_mode="mistral",config_format="mistral",load_format="mistral",
            limit_mm_per_prompt={"image":0},dtype="bfloat16",max_model_len=512,
            max_num_seqs=64,gpu_memory_utilization=.66,enforce_eager=True,
            generation_config="vllm",disable_log_stats=True,seed=921)
    j=panel.Judge.__new__(panel.Judge)
    j.tok=tok
    j.mistral=True
    inputs=[dict(prompt_token_ids=j.tokens(p)) for p in identifiers]
    assert max(len(d["prompt_token_ids"]) for d in inputs)+LIMIT<=512
    now=time.monotonic()
    outs=net.generate(inputs,SamplingParams(temperature=0,max_tokens=LIMIT),use_tqdm=False)
    answers={}
    for p,result in zip(identifiers,outs,strict=True):
        z=result.outputs[0]
        answers[p]=dict(text=z.text,finish=z.finish_reason,tokens=len(z.token_ids))
    seal.commit(path,dict(seconds=time.monotonic()-now,design=checksum(spec),prompts=checksum(identifiers),answers=answers))
    print("Audit complete",len(inputs),flush=True)


def review(rows):
    archive=seal.read(FOLDER/"audit.json")
    assert archive["prompts"]==checksum(order(rows)) and archive["design"]==checksum(specification())
    ans=archive["answers"]
    checks_by_order=[[] for _ in range(2)]
    for p,i,j,y in checks():
        checks_by_order[j].append(int(decode(ans[p],j)==y))
    filters=[]
    tallies=Counter()
    for r in rows:
        agree=[]
        for prompt,side,swap,order_id in tests(r):
            answer=decode(ans[prompt],order_id)
            target=(r["a"] if not side else r["b"])^swap
            tallies["match" if answer==target else "invalid" if answer==-1 else
                    "uncertain" if answer==2 else "different"]+=1
            agree.append(answer==target)
        assert len(agree)==8
        filters.append(int(all(agree)))
    return dict(checks=checks_by_order,approved=filters,scores=dict(tallies))

