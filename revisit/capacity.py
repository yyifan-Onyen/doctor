"""Forecast remaining shortages while the last independent votes arrive.

This function cannot produce a corpus or invoke a scorer. Counts for unfinished
reviews are upper bounds before any additional quality and overlap checks.
"""
import itertools
from collections import Counter
from . import corpus,make
from .assembly import A,Similarity,votes,usable_voices,content
from .implicit import eligible
from .clocks import eligible_clock
from .circumstance import supplementary
from .numwords import collect
from .additions import candidates
from .spacing import fixed
from .held_time import candidates as elapsed


def projection(writer):
    alt='oss' if writer=='oss' else '32'
    for name,author,it in [
        ('additions','q32',candidates() if writer=='14' else []),
        ('spacing','oss',fixed() if writer=='oss' else []),
        ('elapsed','oss',elapsed() if writer=='oss' else []),
        ('number'+writer,'oss' if writer=='oss' else 'q14',collect(writer)),
        ('clock'+alt, 'oss' if alt=='oss' else 'q32',eligible_clock(alt)),
        ('indirect'+writer,'oss' if writer=='oss' else 'q14',(d for d in eligible(writer) if d['kind']!=9)),
        ('scene'+writer,'oss' if writer=='oss' else 'q14',supplementary(writer))]:
        if not (A/f'{name}.jsonl').exists():continue
        valid=votes(name,author,True)
        if valid is None: print('no reviews yet',name,flush=True)
        yield from (d for d in it if valid is None or d['id'] in valid)


if __name__=='__main__':
    archive=Similarity()
    carry=[]
    used=set()
    # The provisional paths are private to this read-only process.
    from functools import lru_cache
    make.usable_voices=lambda p,a:usable_voices(p,a,True)
    corpus.approved_quotes=lru_cache()(lambda writer:tuple(projection(writer)))
    for name,n in make.SPLITS:
        for v in carry:archive.add(content(v))
        carry=[]
        pool=corpus.Reservoir(name,archive,used)
        broken=Counter()
        for k in corpus.KINDS:
            for j in range(n//8):
                choice=(j+make.key('high',name,k))%2
                order=(j//2+make.key('first',name,k))%2
                try:carry+=pool.take(k,order,choice)
                except ValueError as exc:broken[exc.args[0]]+=1
        print('shortages',name,broken,flush=True)
