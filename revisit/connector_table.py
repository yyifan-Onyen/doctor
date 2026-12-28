"""Paper table for the observed intermediate-name diagnostic."""
from pathlib import Path
from . import connector_audit as ca


HEAD = r"""\begin{table*}[t]\centering\small
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrrrr@{}}
\toprule
& \multicolumn{6}{c}{All 142 keys} & \multicolumn{4}{c}{33 checked keys}\\
\cmidrule(lr){2-7}\cmidrule(l){8-11}
Selection & Return & Pair & Order & 4B & 8B & Calls & Return & Pair & 4B & 8B\\\midrule"""
TAIL = r"""\bottomrule\end{tabular*}
\caption{Which two words connect two sentences? Return counts keys where all four inputs yield a pair.
Pair requires the intended pair on all four. Order counts keys solved by matching in order,
treating abstentions as failures. Columns 4B and 8B use two whole readings on an abstention.
Calls is the mean number of model calls per input after adding this fallback.
The analysis reuses the sentence pairs of Table~\ref{tab:key-transfer}.}
\label{tab:find-pair}\end{table*}"""


def line(row, keys):
    return [str(row[key]) for key in keys]


def table():
    obj = ca.seal.read(ca.ROOT / "separate.json")
    assert ca.checksum(ca.plan()) == obj["plan"]
    rows = obj["records"]
    results = obj["summary"]
    assert results["all"] == ca.totals(rows)
    assert results["checked"] == ca.totals([r for r in rows if r["reviewed"]])
    assert (results["all"]["n"], results["checked"]["n"]) == (142, 33)
    lines = [HEAD]
    for key, title in (("unique","Only available pair"),("short","Minimum sum"),
                       ("stable","Minimum sum, stable"),("together","Both sentences agree"),
                       ("minimal","Stable, all words")):
        d = results["all"][key]
        q = results["checked"][key]
        cols = [title] + line(d, ("full","recovery","pure","4","8"))
        cols.append(f"{d['calls']:.3f}")
        cols.extend(line(q, ("full","recovery","4","8")))
        lines.append(" & ".join(cols) + r"\\")
    lines.append(TAIL)
    out = Path("docs/paper/revisit/find-pair.tex")
    out.write_text("\n".join(lines) + "\n")
    print(out)


if __name__ == "__main__":
    table()
