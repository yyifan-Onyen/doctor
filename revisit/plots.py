"""Data-backed vector figures for the evidence-intervention manuscript."""
import argparse
import json
from pathlib import Path
from statistics import mean
from .engine import RUN
from .search import SEEDS

PAPER=Path('docs/paper/revisit')
VIEWS=(('base','Six actions'),('target_swap','Two objects'),('whole','Whole record'),
       ('local','Local passages'),('canonical','Local names'),('symmetric','Three views'),
       ('rules','Hand program'),('key_reader','Parsed key'),('key_numbers','Key + numbers'))


def fields(split,b,method):
    folder=RUN/'analysis'/split/str(b)
    files=[folder/(method+'.json')]
    if not files[0].exists():files=[folder/f'{method}-{s}.json' for s in SEEDS]
    values=[json.loads(p.read_text())['means'] for p in files]
    return {k:mean(z[k] for z in values) for k in values[0]}


def intervention(split):
    # Mutually exclusive widths. A correct quartet necessarily switches the
    # chosen object in *both* corresponding pairs.
    out=[r'\begin{figure*}[t]',r'\centering',
         r'\begin{tikzpicture}[x=1cm,y=1cm,font=\sffamily\footnotesize,text=ink]',
         r'\definecolor{storm}{HTML}{D5E2E9}',r'\definecolor{pale}{HTML}{F0F3F5}',
         r'\definecolor{alert}{HTML}{DE9456}']
    for x,c,label in [(2.65,'pine','All four correct'),(6.14,'alert','Changed item, failed set'),(10.88,'storm','Missed a required change')]:
        out.append(r'\fill['+c+'] ('+str(x)+',5.24) rectangle ('+str(x+.35)+',5.45);')
        out.append(r'\node[anchor=west,inner sep=0pt] at '+f'({x+.47:.3f},5.344)'+'{'+label+'};')
    for col,b in enumerate((4,8)):
        x=2.83+6.65*col
        w=5.36
        out.append(r'\node[anchor=west,font=\sffamily\bfseries\small,inner sep=0pt] at '+f'({x},4.85)'+'{Qwen3-'+str(b)+'B};')
        out.append(r'\node[anchor=east,font=\sffamily\footnotesize\bfseries,inner sep=0pt] at '+f'({x+w+.87:.3f},4.85)'+'{Joint};')
        for j,(m,title) in enumerate(VIEWS):
            values=fields(split,b,m)
            h=4.45-.466*j-(.11 if j>=2 else 0)-(.11 if j>=6 else 0)
            joint=values['joint']
            change=values['flips_item']
            assert 0<=joint<=change<=1
            if not col:
                style='bfseries' if m in ('canonical','key_numbers') else 'mdseries'
                out.append(r'\node[anchor=east,inner sep=0pt,font=\sffamily\footnotesize'+chr(92)+style+'] at '+f'({x-.15:.2f},{h:.3f})'+'{'+title+'};')
            for a,z,c in ((0,joint,'pine'),(joint,change,'alert'),(change,1,'storm')):
                if z>a:
                    out.append(r'\fill['+c+'] '+f'({x+w*a:.5f},{h-.137:.3f}) rectangle ({x+w*z:.5f},{h+.137:.3f});')
            out.append(r'\node[anchor=east,inner sep=0pt,font=\sffamily\footnotesize] at '+f'({x+w+.87:.3f},{h:.3f})'+'{'+f'{100*joint:.1f}'+'};')
        for i in range(5):
            xx=x+w*i/4
            out.append(r'\draw[ink!34,line width=.33pt] '+f'({xx:.3f},.22)--({xx:.3f},.14);')
            out.append(r'\node[anchor=north,inner sep=1.3pt,font=\sffamily\footnotesize] at '+f'({xx:.3f},.14)'+'{'+str(25*i)+r'\%};')
    n=192 if split=='dev' else 1024
    name='development' if split=='dev' else 'held-out'
    out.extend([r'\end{tikzpicture}',
             r'\caption{Changing the object can still leave a wrong decision. Each bar partitions '+f'{n:,} {name}'+
             r' sources. The two darker segments count sources where the policy switches objects in both wordings. '
             r'Only the darkest segment counts four correct decisions. The last two rows replace the three-view key reader with '
             r'a task-specific parser and then add a numerical comparison rule.}',r'\label{fig:change}',r'\end{figure*}'])
    return '\n'.join(out)+'\n'


def comparison(split):
    s=[r'\begin{table}[t]',r'\centering\small',r'\setlength{\tabcolsep}{2pt}',
       r'\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrr@{}}',r'\toprule',
       r'Search & Joint & Per turn & Closed & Error\\',r'\midrule']
    for b in (4,8):
        if b==8:s.append(r'\addlinespace[2pt]')
        s.append(r'\multicolumn{5}{@{}l}{\textit{Qwen3-'+str(b)+r'B}}\\')
        for key,name in [('whole','Start'),('single','One round'),('prompt','Prompt edits'),
                         ('hidden','Turn'),('paired','Linked')]:
            z=fields(split,b,key)
            s.append(name+' & '+' & '.join(f"{100*z[m]:.1f}" for m in ['joint','hit','full','unsupported'])+r'\\')
    label='Development' if split=='dev' else 'Held-out'
    s.extend([r'\bottomrule',r'\end{tabular*}',
              r'\caption{'+label+r' results (\%). Closed requires all four decisions and subsequent summaries to be correct. '
              r'Error counts unsupported closures per turn. We average the three runs of each randomized search, using one fixed finalizer per size.}',
              r'\label{tab:proposal}',r'\end{table}'])
    return '\n'.join(s)+'\n'


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--split',choices=['dev','test'],default='dev')
    z=p.parse_args()
    if z.split=='test':
        from .seal import finished
        for b in (4,8):finished(b)
    (PAPER/'interventions.tex').write_text(intervention(z.split))
    (PAPER/'proposal.tex').write_text(comparison(z.split))
