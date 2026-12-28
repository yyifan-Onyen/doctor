"""Cross-family, order-reversed judgments on individual speaker replies."""
from collections import Counter
import os
from pathlib import Path
import re
import time

from . import motive_text as src, panel, seal
from .engine import checksum,identity
from .infer import key

NAME="mistral"
LIMIT=10
FILE=src.ROOT/"review.json"


def query(q,s,goals,axis,order):
    if axis=="time":
        words=("The first look","The later look")
        request="For which occasion does the speaker actually give a reason?"
    else:
        assert axis=="motive"
        words=tuple("To "+t for t in goals)
        request="What purpose does the speaker mention, whether for the first look or a later one?"
    a,b=words[::1-2*order]
    return ("A person looked at one item twice. Read this reply. Judge the words alone. "
            "Use C if both options apply or if neither is established.\n"
            f"Question: {q}\nAnswer: {s}\n{request}\nA. {a}\nB. {b}\n"
            "C. Neither or both\nReply only A, B or C.")


def controls():
    q="Why did you first look at the poster?"
    goals=("learn the cost of admission","find a performance time")
    for text,ans in [
        ("I looked the first time to find out how much admission would be.",(0,0)),
        ("Only my return visit comes back to me. I was looking up what time the show was on.",(1,1)),
        ("The first time I looked to find out when the play started.",(0,1)),
        ("I looked again because I still needed to know the ticket price.",(1,0)),
        ("I have forgotten why I looked on both occasions.",(2,2)),
        ("It is a lovely poster.",(2,2)),
    ]:
        for k,axis in enumerate(("time","motive")):
            for order in (0,1):
                yield query(q,text,goals,axis,order),order,ans[k]


def requests(row):
    for x in src.variants(row):
        if x["distractor"]:
            continue
        for axis in ("time","motive"):
            gold=1-x["first"] if axis=="time" else 0
            for order in (0,1):
                s=query(x["question"],x["answer"],(row["goal"],row["foil"]),axis,order)
                yield s,axis,order,gold


def prompts(rows):
    texts={p for p,j,y in controls()}
    texts.update(p for r in rows for p,ax,j,y in requests(r))
    return sorted(texts,key=lambda p:(key("motive-blind",p),p))


def design():
    return dict(reader=NAME,model=panel.MODELS[NAME],code=identity(__file__),max_tokens=LIMIT,
                controls=checksum(list(controls())),condition="all sixteen answers match in both orders")


def judge(board):
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    from vllm import LLM,SamplingParams
    from .author2 import hardware
    hardware({4:4,8:5}[board])
    seal.attest(NAME)
    rows=seal.read(src.ROOT/"corpus.json")["rows"]
    questions=prompts(rows)
    if FILE.exists():
        assert seal.read(FILE)["inputs"]==checksum(questions)
        return
    position=Path(os.environ["R"])/"models"/panel.MODELS[NAME]
    j=panel.Judge.__new__(panel.Judge)
    j.mistral=True
    j.tok=MistralTokenizer.from_file(str(position/"tekken.json"))
    inputs=[dict(prompt_token_ids=j.tokens(p)) for p in questions]
    assert max(len(x["prompt_token_ids"]) for x in inputs)+LIMIT<=512
    net=LLM(model=str(position),tokenizer_mode="mistral",config_format="mistral",load_format="mistral",
            limit_mm_per_prompt={"image":0},dtype="bfloat16",max_model_len=512,max_num_seqs=64,
            gpu_memory_utilization=.66,enforce_eager=True,generation_config="vllm",disable_log_stats=True,seed=208)
    tic=time.monotonic()
    outs=net.generate(inputs,SamplingParams(temperature=0,max_tokens=LIMIT),use_tqdm=False)
    answers={}
    for question,o in zip(questions,outs,strict=True):
        z=o.outputs[0]
        answers[question]=dict(text=z.text,finish=z.finish_reason,tokens=len(z.token_ids))
    seal.commit(FILE,dict(inputs=checksum(questions),design=checksum(design()),answers=answers,seconds=time.monotonic()-tic))
    print("Motive review",len(answers),flush=True)


def decoded(item,j):
    if item["finish"]!="stop":return -1
    m=re.fullmatch(r"\s*([ABC])\.?\s*",item["text"])
    if not m:return -1
    v="ABC".index(m[1])
    return v^j if v<2 else v


def review(rows):
    archive=seal.read(FILE)
    assert archive["design"]==checksum(design()) and archive["inputs"]==checksum(prompts(rows))
    ans=archive["answers"]
    control=[int(decoded(ans[p],j)==v) for p,j,v in controls()]
    counts=Counter()
    checks=[]
    for row in rows:
        status=[]
        for p,axis,j,v in requests(row):
            value=decoded(ans[p],j)
            outcome=("invalid" if value<0 else "unclear" if value==2 else "match" if v==value else "other")
            counts[axis+"-"+outcome]+=1
            status.append(int(v==value))
        assert len(status)==16
        checks.append(dict(source=row["source"],passed=int(all(status)),votes=status))
    return dict(control=[sum(control),len(control)],passages=checks,counts=dict(counts))
