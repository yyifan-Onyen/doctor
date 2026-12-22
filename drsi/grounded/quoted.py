"""Require a verbatim supporting span for each assertion about the patient's selected object."""
import json
from ..interview import msg,row,rpc
from .reader import AXES

RULE=("You are an evidence annotator. Only the INTERVIEWER REPLY is evidence. Code ONE attribute of ONE target object. "
      "Find an exact contiguous phrase of the reply which supports a single label A, B, or C for that object. "
      "Look for positive evidence for the requested attribute. If none, return D. If the justification is about another named object, return D. "
      "A question presents no finding. Reporting that the patient has no memory of the requested fact is C. "
      "Not having discussed it, or not answering it, is D. Never transfer ignorance or a finding from another attribute. "
      "A pronoun can refer to the target. Return one JSON array [label, exact quotation]. For label D return [\"D\",\"\"] .")
def read_evidence(replies,focuses):
    jobs=[row([msg("system",RULE),msg("user",f"TARGET OBJECT: {f}\nATTRIBUTE: {axis}\nINTERVIEWER REPLY: {t}\nWhich finding about this attribute of {f} is actually present?")],314)
          for t,f in zip(replies,focuses,strict=True) for axis in AXES]
    verdict=[None]*len(jobs)
    for limit in (450,950):
        queue=[i for i,v in enumerate(verdict) if v is None]
        for start in range(0,len(queue),128):
            indices=queue[start:start+128]
            batch=rpc("reader",dict(rows=[jobs[i] for i in indices],temperature=0,max_tokens=limit,reason=True))
            for i,o in zip(indices,batch,strict=True):
                try:
                    label,quote=json.loads(o["text"])
                    if o["finish"]!="stop" or label not in list("ABCD") or not isinstance(quote,str): continue
                    if label!="D" and (not quote.strip() or quote not in replies[i//2]): continue
                    verdict[i]=dict(code=ord(label)-65,quote=quote)
                except (ValueError,TypeError):
                    continue
    return [[v if v is not None else dict(code=-1,quote="") for v in verdict[i:i+2]] for i in range(0,len(verdict),2)]
