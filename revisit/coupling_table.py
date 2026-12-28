"""Round after combining the sensitivity and coincidence terms."""
import argparse

from .attribution import HERE as STAGES
from .coupling import HERE
from .plots import PAPER
from .seal import read
from .search import SEEDS


def contributions(part):
    text = [r'\begin{table}[t]\centering\small',
            r'\setlength{\tabcolsep}{2pt}',
            r'\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrrr@{}}\toprule',
            r'Run & Item & Switch & Align & Joint & Full \\ \midrule']
    for b in (4,8):
        data=read(HERE/part/f"{b}.json")
        if b==8:
            text.append(r'\addlinespace[4pt]')
        text.append(r'\multicolumn{6}{@{}l}{\textit{Qwen3-'+str(b)+r'B}}\\')
        for trial,row in zip(SEEDS,data['trial_differences'],strict=True):
            text.append(format_row(str(trial),row))
        text.append(r'\cmidrule(lr){2-6}')
        text.append(format_row('Mean',{k:v['delta'] for k,v in data['contrasts'].items()}))
    stage='Development' if part=='dev' else 'Held-out'
    text.extend([r'\bottomrule\end{tabular*}',
                 r'\caption{'+stage+r' differences between ranking by complete sets and ranking by turns in percentage points. The three contributions sum to the joint gain before rounding. Full includes the subsequent summary. Each run uses a different search seed.}',
                 r'\label{tab:decomposition}\end{table}'])
    (PAPER/'contributions.tex').write_text('\n'.join(text)+'\n')


def format_row(title,row):
    keys=('accuracy','switch','coincidence','joint','full')
    assert abs(sum(row[k] for k in keys[:3])-row['joint'])<1.e-10
    def number(v):
        return '$'+(f'{v*100:+.1f}' if abs(v*100)>=.05 else '0.0')+'$'
    return title+' & '+' & '.join(number(row[k]) for k in keys)+r'\\'


def losses(part):
    text=[r'\begin{table*}[t]\centering\small',
          r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrr@{}}\toprule',
          r'Size & Decision & Neither & One & Reversed & Split & Action & Closing & Complete\\ \midrule']
    for b in (4,8):
        a=read(STAGES/part/f"{b}.json")
        first=True
        for k,title in [('base','Frozen'),('sft','SFT'),('grpo','GRPO'),('ppo','PPO'),
                        ('target-sft','Objects, SFT'),('target-grpo','Objects, GRPO'),
                        ('fused-sft','Local, SFT'),('fused-grpo','Local, GRPO'),
                        ('hidden','Turn'),('paired','Linked'),('key_numbers','Key and numbers')]:
            if k not in a:
                assert part=="dev"
                continue
            s=a[k]["rates"]
            names=['neither','one','reversed','mixed','operation','summary','complete']
            assert s['invalid']==0 and abs(sum(s[n] for n in names)-1)<1.e-9
            if not first and k in ('target-sft','hidden'):
                text.append(r'\addlinespace[2pt]')
            text.append(' & '.join([str(b)+'B' if first else '',title]+[f'{s[n]*100:.1f}' for n in names])+r'\\')
            first=False
        if b==4:
            text.append(r'\midrule')
    label="Development" if part=="dev" else "Held-out"
    text.extend([r'\bottomrule\end{tabular*}',
                 r'\caption{'+label+r' sources by outcome (\%). The first two columns of numbers count whether the item changes for neither or for only one wording. If the item changes twice, it can be wrong under both wordings (Reversed), right under just one (Split), or always right. We partition the last case into an action error, a subsequent closing error and complete success. Each source contributes once per run.}',
                 r'\label{tab:errors}\end{table*}'])
    (PAPER/'layers.tex').write_text('\n'.join(text)+'\n')


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('part', choices=('dev','test'))
    a=p.parse_args()
    contributions(a.part)
    losses(a.part)

