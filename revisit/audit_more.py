"""Quality checks on verbatim generated prose, independent of the policy."""
import json,os,re,sys,time
from .author2 import Writer,OUT,key
from .review import A,source,event
from .voices import EVENTS
from .settings import prompts

def normal(s):
    return ' '.join(re.findall(r"[a-z0-9']+",s.lower()))
def clean(s):
    s=s.strip().strip('“”"').strip()
    if not 10<=len(s.split())<=56 or not re.fullmatch(r"[\w .,'’?!:;—\-–]+",s):return None
    if not all(len(re.findall(r'\b'+x+r'\b',s,re.I))==1 for x in ['red','blue']):return None
    if re.search(r'\b(?:reds|blues|green|crimson|scarlet|azure|version|paraphrase|speaker|word|written|bot)\b',s,re.I):return None
    if not re.search(r"\b(?:I|my|me|we)\b",s,re.I):return None
    return s
def singles(part):
    used=set()
    for d in source(part):
        s=clean(d['text'])
        if s and normal(s) not in used and d['finish']=='stop':
            used.add(normal(s))
            yield dict(id=d['seed'],text=s,kind=d['kind'],part=part)
def inspect_clauses(part,style=0):
    for d in singles(part):
        uid=d['id']
        text=d['text']
        rev=key('rev',uid,style)%2
        if rev: text=re.sub(r'\b(red|blue)\b',lambda m: 'blue' if m[0].lower()=='red' else 'red', text,flags=re.I)
        if style==0:
            p=f"""A speaker originally looked at both marked items. Consider this quote:
"{text}"
Which one did the speaker personally look at a second time? Pay attention to whether something was only a plan, withdrawn, or attributed to another person. Reject a fragment, an unnatural or unclear statement, an account giving a reason for the initial look, or if both or neither could be revisited. Explain in one short sentence. The final line must contain just BLUE, RED, or REJECT."""
        else:
            p=f"""An editor needs to verify a line of everyday English. It must unambiguously describe one object I personally came back to, while the other object did not receive a second glance from me. Other people can act differently. Quoted speech:
"{text}"
If the quote is inconsistent, implausible, refers to extra unmentioned objects or fails to support a unique interpretation, answer REJECT. Otherwise name the colour that got my repeat visit. In one sentence identify the evidence. Then print a last line consisting only of RED, BLUE or REJECT."""
        yield {'prompt':p,'id':uid,'reverse':rev,'seed':key('quality',style,uid)}
def inspect_events(part):
    for d in source(part):
        f=event(d)
        if not f:continue
        c,x,p,y,q=f
        yield dict(id=d['seed'],fields=f,part=part,seed=key('links',d['seed']),prompt=f"""Rate this memory for a conversation study. A person says, "I was at {c}. I looked at {x} to {p}. I looked at {y} to {q}." Check that these are distinct tangible objects and each glance could plausibly serve the stated purpose in this setting. A label or sign is a legitimate object. Do not require each detail to be inevitable. Reject a nonsensical phrase, a mismatched reason or broken English. Explain in one sentence, ending on its own line with PASS or FAIL.""")
def main():
    g=int(os.environ['CUDA_VISIBLE_DEVICES'])
    model=sys.argv[1]
    models={'32':'Qwen3-32B-9216db57','14':'Qwen3-14B-40c06982','oss':'gpt-oss-20b-6cee5e81'}
    engine=Writer(os.environ['R']+'/models/'+models[model],g)
    for name in sys.argv[2:]:
        if name=='q32-events':
            engine.write(name,[d|{'seed':key('more',d['seed'])} for d in prompts()],128,.88)
        elif name=='q32-clauses':
            from .rephrase import clauses
            engine.write(name,list(clauses(32,16384)),88,.91)
        else:
            assert (A/f'{name}.jsonl').is_file(),name
            stream=inspect_clauses(name,int(model!='32')) if name.endswith('clauses') else inspect_events(name)
            engine.write(f'judge{model}-'+name,list(stream),94,0)
if __name__=='__main__':main()
