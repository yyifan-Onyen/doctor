"""Use ordinary spaces in place of narrow nonbreaking spaces before review."""
from collections import defaultdict
import re,os,sys
from .review import source
from .author2 import Writer,key
from .numwords import duration,collect


def fixed():
    checked={r['latent'] for r in collect('oss')}
    groups=defaultdict(list)
    for r in source('numbeross'):
        if r['id'] in checked:continue
        t=duration(r|dict(text=' '.join(r['text'].split())))
        if not t:continue
        assert t.split()==r['text'].strip().strip('“”"').strip().split()
        groups[r['id']].append(dict(id=r['seed'],part='spacing',raw_part='numbeross',first=('red','blue')[r['order']],
            latent=r['id'],choice=r['choice'],phase='test',kind=r['kind'],source=r['source'],text=t,writer='oss'))
    for rows in groups.values():
        if len(rows)==2:yield from rows


def readings(style):
    for d in fixed():
        rev=key('blanktype',style,d['id'])%2
        s=d['text']
        if rev:s=re.sub(r'\b(red|blue)\b',lambda m:'red' if m[0].lower()=='blue' else 'blue',s,flags=re.I)
        guide=('Find the two durations and resolve which item was checked twice.',
               'Compare the duration of each look and identify the personal return visit.')[style]
        yield dict(id=d['id'],reverse=rev,seed=key('whitespace',d['id'],style),prompt=f"""{guide}
"{s}"
Give a short justification. On the last line, write RED or BLUE, or REJECT if unclear, contradictory, or merely a plan.""")


if __name__=='__main__':
    m=sys.argv[1]
    path={'14':'Qwen3-14B-40c06982','32':'Qwen3-32B-9216db57'}[m]
    engine=Writer(os.environ['R']+'/models/'+path,int(os.environ['CUDA_VISIBLE_DEVICES']))
    engine.write('judge'+m+'-spacing',list(readings(int(m=='14'))),94,0)
