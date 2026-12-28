"""Availability audit before constructing a split. No policy scores."""
from collections import defaultdict,Counter
import itertools,re,sys
from .assembly import A,Similarity,content,key,normal,votes,QUEUE
from .corpus import DIRECT,INDIRECT,mix,indirectbank,Reservoir
from .make import preference,voicebank
from .implicit import eligible


def test():
    earlier=Similarity()
    carry=[]
    used=set()
    for name,n in QUEUE:
        for r in carry:earlier.add(content(r))
        carry=[]
        allowed=votes('indirect14','q14')
        g=defaultdict(lambda:defaultdict(list))
        for d in eligible('14'):
            if d['id'] not in allowed or d['kind']==9:continue
            if re.search(r"\b(?:rule|wording|selected|mention\w*|statements?|indicat\w*|colour|color|reasons?|explain\w*|why|purpose|because|stated|name of|choosing|reveal\w*|supposed|didn.t pick|however|although|embarrassed|kept to|but I did not|repeated the same|explicit\w*|according to|chose|stick to|sticking to)\b",d['text'],re.I):continue
            if d['kind']==8 and not re.search(r"\b(?:long\w*|less|more|short\w*|least|most|brief\w*|few\w*)\b",d['text'],re.I):continue
            if d['latent'] in used or earlier.close(content(d),.57):continue
            g[d['latent']][d['first']].append(d)
        bank=defaultdict(list)
        for latent,items in g.items():
            if len(items)<2:continue
            opts=list(itertools.product(items['red'],items['blue']))
            opts.sort(key=lambda pair:(sum(preference(d)[0] for d in pair),key('tuple',latent,pair[0]['id'])))
            a=opts[0][0]
            bank[a['kind'],a['choice']].append(opts)
        for k in bank:bank[k].sort(key=lambda r:key('relay',r[0][0]['latent']))
        print(name,'supply',sorted((k,len(v)) for k,v in bank.items()),'need',n//16)
        p=Reservoir.__new__(Reservoir)
        p.used=used
        p.implicit=bank
        for k in (8,10,11):
            for j in range(n//8):
                choice=(j+key('high',name,k))%2
                side=(j//2+key('first',name,k))%2
                try:carry+=p.take(k,side,choice)
                except ValueError as e:
                    print(e,j,'of',n//8)
                    break


if __name__=='__main__':test()
