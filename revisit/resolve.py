"""Decompose a two-event report into independent, auditable links.

All operations work only on exposed text. The option index is bound after
checking the evidence. No language model sees a second member of the quartet.
"""
import itertools,re,json,sys
from .intervention import public,read,evidence,sentences,purpose_sentence
from .ledger import cache
MARKS=r"\b(?:red|green|yellow|pink|blue|purple|white|black|orange|grey|gray|gold|silver|brown|violet|navy|coral|teal|maroon|turquoise|indigo|lime|amber|ochre|crimson|magenta|cyan|beige|bronze|lilac|lavender)\b"
def split(r):
    # "I remember going back" is visit evidence. Strip only a sentence
    # about reasons, or an explicit inability to recover a reason.
    keep=[]
    for sentence in sentences(r['response']):
        if not purpose_sentence(sentence,r['options']) or re.search(r"\bI remember (going|checking|looking|returning|seeing)",sentence,re.I):
            keep.append(sentence)
    return ' '.join(keep) or r['response'],[]
def partition(r):
    claims=sentences(split(r)[0])
    names=r['items']
    tagged=[]
    for s in claims:
        t=s.lower()
        for j,n in sorted(enumerate(names),key=lambda z:-len(z[1])):
            t=re.sub(r'(?<!\w)'+re.escape(n.lower())+r'(?!\w)',f'§{j}',t)
        tagged.append(t)
    # A pairing span is the shortest window containing both item mentions
    # and exactly two different marks. Minimising total link length strongly
    # prefers two local clauses to crossing dependencies.
    candidates=[]
    for i in range(len(tagged)):
        for width in [1,2]:
            group=' '.join(tagged[i:i+width])
            if not all(f'§{j}' in group for j in (0,1)): continue
            colors=list(re.finditer(MARKS,group))
            if len(set(z[0] for z in colors))!=2: continue
            for a,b in itertools.permutations(colors,2):
                if a[0]==b[0]:continue
                cost=sum(abs(group.index(f'§{j}')-mark.start()) for j,mark in enumerate((a,b)))
                candidates.append(((width,len(colors),cost,i),i,width,a[0],b[0]))
    if not candidates: return None,'',split(r)[0]
    _,i,w,x,y=min(candidates)
    before=' '.join(claims[i:i+w])
    residue=' '.join(claims[:i]+claims[i+w:])
    if not residue:return None,'',split(r)[0]
    return [x,y],before,residue
def links(r):
    labels,key,events=partition(r)
    if not labels:return None
    return dict(labels=labels,key=key,events=events)
def inquiry(r,kind,reverse,style):
    labels,chart,events=partition(r)
    names=r['items']
    if kind=='edit':
        # An edit of the visit, or a change of plans, need not change a label.
        text=split(r)[0]
        return f"""Decide if this speaker CORRECTS the correspondence between the markers and the physical items. A correction about which item was visited, without changing the key itself, does not count.
Speaker: "{text}"
A. The speaker withdraws the mapping of markers to physical items.
B. The mapping is not withdrawn.
Reply with only A or B."""
    if kind=='map':
        if not labels: return None
        a,b=names[::-1] if reverse else names
        return f"""The speaker initially described the labels this way: "{chart}"
According to that description, which item has the {labels[0]} mark?
A. {a}
B. {b}
Only A or B."""
    items=labels or names
    if kind=='literal':
        if labels:
            for j,x in enumerate(labels):
                events=re.sub(r'\b'+x+r'\b',names[j].removeprefix('the '),events,flags=re.I)
        items=names
    if kind=='focus':
        # Remove mention of unrelated identifiers. Supply their domain in
        # both orders and ask only for the speaker's repeat.
        instruction="Which one did the speaker personally return to?"
    elif kind=='actor':
        instruction="Which one was revisited by the OTHER PERSON? Identify the friend's item, not the speaker's."
    elif kind=='single':
        instruction="Which one did the speaker see only once, without looking at it a second time?"
    elif kind=='entail':
        instruction="Which of these two completions follows from the corrected evidence? 'I personally took a second look at ...'"
    else:
        instruction="Which one did the speaker look at a second time? Resolve all corrections first."
    a,b=items[::-1] if reverse else items
    lead=["The speaker looked at each of two things and then looked at only one again.",
          "One item was seen once and one twice by the speaker. Another person's actions do not count. A later repair supersedes the original claim.",
          "Resolve this reference. If the speaker retracts a claim, retain the corrected account only."][style]
    return f'{lead}\nSpeaker: "{events}"\n{instruction}\nA. {a}\nB. {b}\nSelect A or B.'
def output(b,name,kind,reverse=False,style=0):
    rows=[public(r) for r in read(name)]
    query=[inquiry(r,kind,reverse,style) for r in rows]
    use=[q for q in query if q]
    vals=iter(cache(b,name,f'link-{kind}-{int(reverse)}-{style}',use,'AB',limit=1))
    return [int(next(vals)['text']=='B')^int(reverse) if q else 0 for q in query]
def run(b):
    for splitname in ['dev','fit']:
        data=read(splitname)
        for kind in ['edit','map','focus','actor','single','literal','entail']:
            for flip in ([False,True] if kind!='edit' else [False]):
                for style in (range(3) if kind not in ('edit','map') else [0]):
                    out=output(b,splitname,kind,flip,style)
                    if splitname=='dev':
                        print(kind,flip,style,[sum(x==r['world'] for x,r in zip(out[k::32],data[k::32])) for k in [0,4,8,12,16,20,24,28]])
if __name__=='__main__':run(int(sys.argv[1]))
