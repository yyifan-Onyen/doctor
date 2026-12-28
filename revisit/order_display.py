"""Show fixed-order effects without treating replays as independent data."""
import argparse
import csv
from math import ceil
from pathlib import Path

import numpy as np

from . import order_effects as stats
from . import order_sweep as sweep
from . import seal
from .engine import checksum, identity

PAPER=Path('docs/paper/revisit')
NAMES={'joint':'All four','full':'Complete','hit':'Turn','unsupported':'Error'}


def head(b,part,raw):
    # For a given leading block, the remaining three can appear in
    # any of six orders. Restore the raw cube from the independent table.
    cfg,paths=stats.validate_paths(sweep.read(b),b)
    ids,data=stats.readout(b,part,cfg)
    assert ids==raw['src']
    scores=data.mean(1)
    w=paths[3:,...,0]
    n=len(sweep.old.REPEATS)
    assert n==256 and w.shape==(n,2,24,24)
    gap=scores[w[:,0]]-scores[w[:,1]]
    for j,k in enumerate(stats.METRICS):
        ref=raw['group']['diagnostic']['metrics'][k]
        assert abs(ref['average']-gap[...,j].mean())<1.e-12
        assert checksum(ref)==checksum(stats.describe(gap[...,j]))
    assert [p[0]for p in sweep.BLOCKS]==list(np.repeat(np.arange(4),6))
    display=gap.reshape(n,4,6,4,6,len(stats.METRICS)).mean((0,2,4))
    # Explicitly regroup the 576 block sequences to verify each cell.
    for i,j in np.ndindex(4,4):
        rows=[gap[:,a,c]for a,x in enumerate(sweep.BLOCKS)for c,y in enumerate(sweep.BLOCKS)
              if x[0]==i and y[0]==j]
        assert len(rows)==36
        np.testing.assert_allclose(display[i,j],np.mean(rows,axis=(0,1)),atol=1.e-12)
    return display


def material(part):
    panels=stats.collect(part)
    sig=seal.read(sweep.ROOT/f'{part}-uncertainty.json')
    assert sig['data']==[checksum(panels[b])for b in sweep.SIZES]
    assert sig['code']==identity(stats.__file__)
    blocks={b:head(b,part,panels[b]) for b in sweep.SIZES}
    rows=[]
    for b,d in panels.items():
        rec=d['group']['diagnostic']
        for k,x in rec['metrics'].items():
            v=sig['effects'][f'{b}-{k}']
            assert abs(v['gap']-x['average'])<1e-12
            z=d['group']['registered']['metrics'][k]
            f=x['block_averages']
            rows.append(dict(b=b,metric=k,left=rec['arms']['paired']['accuracy'][k],
                 right=rec['arms']['hidden']['accuracy'][k],registered=z['original_order'],
                 rotated=z['average'],fixed=x['original_order'],plus=f['win'],minus=f['loss'],range=f['quantiles'][::6],
                 deviation=np.sqrt(x['variance']),source=x['shares'],**v))
    return blocks,rows,panels


def num(x,sign=False):
    if x is None:return '--'
    if abs(x)<.00005:x=0.
    return ('$%+.2f$'%(100*x)) if sign else f'{100*x:.2f}'


def table(part,rows):
    split='Development'if part=='dev'else'Held-out'
    text=[r'\begin{table*}[t]',r'\centering\small',r'\setlength{\tabcolsep}{2pt}',
          r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrrrrr@{}}\toprule',
          r'& &\multicolumn{2}{c}{Three seeds}&\multicolumn{6}{c}{256 assignments}\\',
          r'\cmidrule(lr){3-4}\cmidrule(l){5-10}',
          r'Size & Metric & Fixed & Mean & Fixed & Mean [95\% SI] & Min & Max & SD & Positive\\\midrule']
    for b in sweep.SIZES:
        if b==8:text.append(r'\addlinespace[3pt]')
        for i,k in enumerate(stats.METRICS):
            v,=[v for v in rows if (v['b'],v['metric'])==(b,k)]
            band=num(v['gap'],True)
            if v['low'] is not None:
                band+=' $['+f"{100*v['low']:.2f}"+r',\,'+f"{100*v['high']:.2f}"+']$'
            text.append(' & '.join([f'{b}B' if i==0 else '',NAMES[k],num(v['registered'],True),num(v['rotated'],True),
                         num(v['fixed'],True),band,num(v['range'][0],True),num(v['range'][1],True),
                         num(v['deviation']),str(v['plus'])])+r'\\')
    text.extend([r'\bottomrule\end{tabular*}',
        r'\caption{'+split+r' differences in percentage points for linked minus turn ranking. '
        r'Fixed uses the original block order. Mean averages over all 576 pairs of screening and approval orders. '
        r'Min, Max and Positive summarize the 576 differences after averaging over 256 assignments. '
        r'SD uses all 147,456 combinations. Positive counts strict increases, which are undesirable for unsupported closures (Error). '
        r'Simultaneous intervals (SI) reflect variation across interview sources only.}',
        r'\label{tab:orders-'+part+'}',r'\end{table*}'])
    return '\n'.join(text)+'\n'

def matrix(part,blocks):
    scale=5*max(1,ceil(max(abs(x[:,:,0]).max() for x in blocks.values())*20))
    src=[r'\begin{figure*}[t]',r'\centering',
         r'\begin{tikzpicture}[x=1cm,y=1cm,font=\sffamily\footnotesize,text=ink]',
         r'\definecolor{warm}{HTML}{B04F1F}']
    def label(x,y,s,style=''):
        src.append(r'\node[inner sep=.7pt,'+style+f'] at ({x:.3f},{y:.3f})'+'{'+s+'};')
    def line(x,y,a,b):
        src.append(r'\draw[ink!65,line width=.55pt] '+f'({x:.3f},{y:.3f})--({a:.3f},{b:.3f});')
    bold=r'font=\sffamily\bfseries\footnotesize'
    label(7.98,3.87,'First screening block',bold)
    label(-.19,1.67,'First approval block',bold+',rotate=90')
    for i,b in enumerate(sweep.SIZES):
        a=100*blocks[b][:,:,0].T
        x=1.77+i*7.63
        label(x-1.02,3.32,str(b)+'B',bold)
        for c in range(5):
            plus=(c==4)
            label(x+c*1.29+(.15 if plus else 0),3.32,'Mean' if plus else str(c+1),bold if plus else '')
            y=2.76-c*.58-(.12 if plus else 0)
            label(x-1.02,y,'Mean' if plus else 'ABCD'[c],bold if plus else '')
            for j in range(5):
                z=np.mean(a[c if c<4 else slice(None),j if j<4 else slice(None)]).item()
                xo=x+1.29*j+(.15 if j==4 else 0)
                style=bold
                if j<4 and not plus:
                    ink='pine' if z>=0 else 'warm'
                    level=round(abs(z)*46/scale)+4
                    style=''
                    src.append(r'\fill['+ink+f'!{level}] ({xo-.62:.3f},{y-.265:.3f}) rectangle ({xo+.62:.3f},{y+.265:.3f});')
                label(xo,y,'$'+(f'{z:+.1f}' if abs(z)>=.05 else '0.0')+'$',style)
        line(x-.62,3.08,x+5.93,3.08)
        line(x+4.59,3.03,x+4.59,.74)
        line(x-.62,.72,x+5.93,.72)
    split='Development' if part=='dev' else 'Held-out'
    src.extend([r'\end{tikzpicture}',r'\caption{'+split+r' advantage of linked over turn ranking on four-decision success (points). '
              r'Each cell fixes the blocks used first for screening and approval, averaging over all 36 ways to order later blocks and all 256 discovery assignments. '
              r'Positive values favor links. Color encodes the sign and magnitude with a common scale.}',
              r'\label{fig:block-first-'+part+'}',r'\end{figure*}'])
    return '\n'.join(src)+'\n'


def publish(part):
    blocks,rows,panels=material(part)
    dest=sweep.ROOT/f'{part}-first.csv'
    with dest.open('w',newline='')as f:
        w=csv.writer(f)
        w.writerow(['size','first_screen','first_approval',*stats.METRICS])
        for b,x in blocks.items():
            for i,j in np.ndindex(4,4):
                w.writerow([b,i+1,'ABCD'[j],*x[i,j].tolist()])
    (PAPER/f'orders-{part}.tex').write_text(table(part,rows))
    (PAPER/f'blocks-{part}.tex').write_text(matrix(part,blocks))
    for b,x in blocks.items():
        print(b,np.round(100*x[:,:,0].T,2),panels[b]['group']['diagnostic']['metrics']['joint']['shares'])
    print(part,identity(str(dest)))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('part',choices=('dev','test'))
    publish(ap.parse_args().part)
