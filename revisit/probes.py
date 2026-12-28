"""Diagnosis of the 32-scene pilot. Repeated views are not independent cases."""
from .pilot import examples,prompt
from .infer import OUT,key,decode
import sys,json,time
OPS={
    'trace':'Build a chronological ledger. One line per event. Track the person, item, visit and what each reference stands for. Keep the first look separate from subsequent ones. Strike through corrected details. Use only the text.',
    'reverse':'Work backwards from the last sentence, with special attention to corrections. Resolve which entity was seen again by the speaker alone. Quote the support for each step. Keep unknowns explicitly unknown.',
    'cards':'Produce parallel notes, one for each object, including marks, who looked at it and how often, the original purposes if supplied, and any limits on recall. Do not fill gaps.',
    'revision':'Find pairs of mutually incompatible statements. Mark old, new, and still valid facts. Rewrite the final corrected account in two sentences. Explain any pronouns or colour references in the final account.',
    'hypothesis':'Evaluate both possibilities for which object was revisited. List evidence for AND against each and reject contradictions using the final corrected account. End with the supported fact.',
    'neutral':'Paraphrase the speaker literally in the third person. Make indirect references explicit and do not add details.',
    'slot':'Identify what the speaker looked at TWICE. Resolve the last correction, if any. Contrast that with the item they looked at just once. State whether they provided the original purpose and whether they rule out further recall. Respond in three short lines.',
    'quote':'What exactly did the speaker say? Extract the key quotes about first looks, revisits and the possibility of further recall. Keep only verbatim excerpts.',
    'timeline':'Construct two columns for first looks and repeat looks, with a row for each item. Separate reasons the speaker stated from what they did not state. Use the final version of the story.',
    'factor':'Which item was revisited? What is the original purpose of looking at that item? Does the speaker explicitly say they cannot remember it? Treat not stated as different from unable to recall. Ground each answer in the final corrected story.'
}
def aid(r,t):
    return f"Patient: {r['opening']}\nInterviewer: What happened?\nPatient: {r['response']}\n{OPS[t]} Do not recommend any next action. Limit: 90 words."
def main(b):
    data=list(examples())
    for t in OPS:
        dest=OUT/f'probe-{b}-{t}.jsonl'
        n=sum(1 for _ in open(dest)) if dest.exists() else 0
        assert n%len(data)==0
        with dest.open('a') as f:
            start=time.time()
            for k in range(n//len(data),6):
                notes=decode(b,[aid(r,t) for r in data],('probe',k),0 if k==0 else .82,146)
                texts=[prompt(r,'direct').replace('\nA. ','\nFallible reading notes:\n'+x['text']+'\nA. ') for r,x in zip(data,notes)]
                result=decode(b,texts,('decide',k),0,1,'ABCDEF') if k==0 else [None]*len(notes)
                for r,x,o in zip(data,notes,result): print(json.dumps(dict(source=r['source'],kind=r['kind'],world=r['world'],variant=r['variant'],draw=k,note=x,choice=o)),file=f)
                f.flush()
                print(b,t,k,round(time.time()-start,1))
if __name__=='__main__': main(int(sys.argv[1]))
