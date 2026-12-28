"""Deterministic regression checks on artificial episodes with known parity."""
import itertools
from .assembly import select_events,usable_events
from .counterorder import FIRST,SUPPORT
from .make import verify,nth
from .record import read,public,identity_check,grade
from .second import four


def mock(n=128):
    return list(itertools.islice(select_events(usable_events('q14-events','q14')),n))


def generated(sources,split):
    for i,f in enumerate(sources):
        voices=[dict(text=t,id=2*i+j,kind=nth(i)) for j,t in enumerate([SUPPORT[nth(i)],FIRST[nth(i)][0]])]
        yield from four(f,voices,i,split)


if __name__=='__main__':
    z=mock(1536)
    for split in ('fit','dev','test'):
        rows=list(generated(z,split))
        verify(rows)
        identity_check(rows)
        for r in rows:
            assert sum(grade(r,j)['hit'] for j in range(6))==1
            assert not grade(r,'')['hit']
        print(split,'ok',len(rows))
    print(public(rows[22]).dialog())
