"""Tables for the signed mention features. Include all design cells."""

import argparse
from pathlib import Path
from statistics import mean

from . import local_vote as lv, local_checks as audit, seal
from .engine import checksum

PAPER=Path("docs/paper/revisit")
NAMES=dict(span="Window",span_lm="Window + model",language="Adaptive model",
           span_rules="Window + rules",constant="Fixed mixture",
           voters="Adaptive votes",conditional="Adaptive mixture")


def make(part):
    raw={b:seal.read(lv.ROOT/part/f"{b}.json")["rows"] for b in (4,8)}
    checked={b:seal.read(audit.ROOT/"joint"/part/f"{b}.json") for b in (4,8)}
    lines=[r"\begin{table*}[t]",r"\centering\small",r"\setlength{\tabcolsep}{3pt}",
           r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrrrr@{}}\toprule",
           r" & & \multicolumn{5}{c}{4B}&\multicolumn{5}{c}{8B}\\",
           r"\cmidrule(lr){3-7}\cmidrule(lr){8-12}",
           r"Candidate & Loss & Pass & Four & Full & Unsp. & Calls & Pass & Four & Full & Unsp. & Calls\\\midrule"]
    for j,(design,name) in enumerate(NAMES.items()):
        if j:
            lines.append(r"\addlinespace[2pt]")
        for objective,abbr in (("individual","Turn"),("joint","Set")):
            tag=design+"-"+objective
            row=[name if objective=="individual" else "",abbr]
            for b in (4,8):
                trial=raw[b][tag]
                assert len(trial)==3
                if tag in audit.VARIANTS:
                    v=checked[b]["table"][tag]
                    assert [r["approved"]["actions"] for r in trial]==[r["decisions"] for r in v]
                vals=[mean(r["raw"]["scores"][key] for r in trial) for key in ("joint","full","unsupported")]
                row.extend([str(sum(int(r["accepted"]) for r in trial)), *(f"{100*x:.2f}" for x in vals),
                            f"{mean(r['raw']['mean_calls'] for r in trial):.2f}"])
            lines.append(" & ".join(row)+r"\\")
    partition="Development" if part=="dev" else "Held-out"
    lines.extend([r"\bottomrule\end{tabular*}",
      r"\caption{"+partition+r" results for every candidate, before applying the approval rule. "
      r"Pass counts approvals out of three runs on a separate confirmation set. A rejection leaves the original reader in place. "
      r"Four and Full give percentages of sources with all four decisions and all four complete interviews correct. "
      r"Unsp. is the percentage of turns with an unsupported decision. Calls counts model readings of the account per turn "
      r"with exact stopping. All candidates use the same parser for the key and the same closing reader.}",
      r"\label{tab:local-vote}\end{table*}"])
    p=PAPER/"local-results.tex"
    p.write_text("\n".join(lines)+"\n")
    print(p,checksum(lines))
    for b in (4,8):
        for k in ("constant-joint","conditional-joint"):
            for other in ("static",k.replace("joint","individual")):
                d=checked[b]["comparisons"][k+" vs "+other]["joint"]
                print(b,k,other,*[round(100*d[h],2) for h in ("delta","lo","hi")],
                      d["repairs"],d["breaks"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("part",choices=("dev","test"))
    make(p.parse_args().part)
