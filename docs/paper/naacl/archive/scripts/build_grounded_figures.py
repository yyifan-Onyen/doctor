"""Draw the large-batch training curve from exported results without accessing model weights."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"results"/"grounded"
STEPS=range(0,73,6)
SEEDS=(6221,1731,9083)
METHODS=(("raw","Raw 4B"),("prompt","Raw 4B + prompt"),("oracle","Raw 4B, oracle questions"),
         ("position","Raw 4B, first menu item"),("20b","Raw 20B"),("on-r1","RSI round 1"),
         ("on-r2","RSI round 2"),("on-r3","RSI round 3"),("static-r3","Frozen collector, round 3"),
         ("verified-r3","Verified decisions, round 3"))


def lookup(name):
    with (DATA/name).open() as stream:
        return {(r["split"],r["arm"],r["metric"]):r for r in csv.DictReader(stream)}


def arm(step,seed=None):
    if not step:
        return "raw"
    round_id=(step-1)//24+1
    local=step-24*(round_id-1)
    suffix="" if local==24 else f"-step{local}"
    return (f"s{seed}-" if seed is not None else "")+f"on-r{round_id}"+suffix


def figure(means,by_seed):
    fig,axs=plt.subplots(1,2,figsize=(7.05,2.78),layout="constrained")
    for axis,(metric,title) in zip(axs,(("structured","A   Evidence-grounded decision"),("structured_twins","B   Both variants fully correct"))):
        for s in SEEDS:
            axis.plot(STEPS,[float(by_seed["dev",arm(t,s),metric]["mean"]) for t in STEPS],
                      lw=.7,color="#639bc2",alpha=.57)
        axis.plot(STEPS,[float(means["dev",arm(t),metric]["mean"]) for t in STEPS],
                  color="#175b85",marker="o",ms=3,lw=1.6,label="Updated collector")
        end=(0,24,48,72)
        static=("raw","on-r1","static-r2","static-r3")
        axis.plot(end,[float(means["dev",a,metric]["mean"]) for a in static],
                  color="#bc5b23",marker="s",mfc="white",ms=4,lw=1.3,ls="--",label="Frozen collector")
        for x in end[1:-1]:
            axis.axvline(x,lw=.6,alpha=.4,color="#6f7880",zorder=-1)
        axis.set(xlabel="Cumulative optimizer steps",title=title,xlim=(-2,74),
                 ylabel="Development score / 10" if metric=="structured" else "Development pairs (%)",
                 ylim=(-.2,10.3) if metric=="structured" else (-2,103))
        axis.set_xticks([0,12,24,36,48,60,72])
        axis.yaxis.set_major_locator(MultipleLocator(2 if metric=="structured" else 20))
        axis.grid(axis="y",color="#dfe3e5",lw=.6,zorder=-2)
        axis.spines[["top","right"]].set_visible(False)
        axis.tick_params(length=2)
    for axis,metric in zip(axs,("structured","structured_twins")):
        point=means.get(("dev","verified-r3",metric))
        if point:
            axis.scatter([72],[float(point["mean"])],marker="D",s=25,lw=.9,facecolor="white",
                         edgecolor="#75437b",zorder=5,label="Verified decisions at R3")
    axs[0].legend(loc="lower right",fontsize=7,frameon=True,framealpha=.9)
    for ext in ("pdf","png"):
        fig.savefig(ROOT/"figures"/f"rsi_b256_curve.{ext}",dpi=220)
    plt.close(fig)


def confidence_figure():
    from statistics import mean
    with (DATA/"confidence.csv").open() as stream:
        cells={(r["arm"],int(r["seed"]),int(r["steps"])):r for r in csv.DictReader(stream)}
    fig,axes=plt.subplots(1,2,figsize=(6.8,2.65),layout="constrained")
    for ax,(name,title) in zip(axes,(("nll","A   Negative log probability (nats)"),("brier","B   Brier score"))):
        for s in SEEDS:
            each=[float(cells[("on",s,t) if t else ("raw",0,0)][name]) for t in STEPS]
            ax.plot(STEPS,each,color="#86adbf",lw=.75)
        central=[mean(float(cells[("on",s,t) if t else ("raw",0,0)][name]) for s in SEEDS) for t in STEPS]
        ax.plot(STEPS,central,color="#175b85",lw=1.6,marker="o",ms=3,label="Updated collector")
        for a,label,marker,color in (("static","Frozen collector","s","#bc5b23"),
                                     ("verified","Verified decisions","D","#75437b")):
            ax.scatter([72],[mean(float(cells[a,s,72][name]) for s in SEEDS)],facecolor="white",
                       edgecolor=color,marker=marker,s=27,zorder=5,label=label)
        ax.set_title(title)
        ax.set(xlabel="Cumulative optimizer steps",xlim=(-2,74))
        ax.set_ylim(bottom=0)
        ax.set_xticks([0,12,24,36,48,60,72])
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",lw=.6,color="#dfe3e5")
    axes[0].legend(fontsize=6.5,frameon=False)
    for ext in ("pdf","png"):
        fig.savefig(ROOT/"figures"/f"rsi_b256_confidence.{ext}",dpi=220)
    plt.close(fig)


def tables(means):
    rows=[r"\begin{tabular}{lrrrr}",r"\hline",
          r"& Decision & Both twins & English reply & Reworded \\",
          r"Method & /10 & (\%) & /10 & decision /10 \\",r"\hline"]
    for a,label in METHODS:
        keys=(("test","structured"),("test","structured_twins"),("test","prose"),("stress","structured"))
        vals=[]
        for split,m in keys:
            rec=means.get((split,a,m))
            vals.append("--" if rec is None else format(float(rec["mean"]),".1f" if m.endswith("twins") else ".2f"))
        rows.append(label+" & "+" & ".join(vals)+r" \\")
    rows += [r"\hline",r"\end{tabular}"]
    (DATA/"main_rows.tex").write_text("\n".join(rows)+"\n")


def main():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.titlesize":9,"axes.titlelocation":"left",
                         "axes.labelsize":8,"pdf.fonttype":42,"ps.fonttype":42,"axes.edgecolor":"#74828a"})
    means=lookup("means.csv")
    figure(means,lookup("by_seed.csv"))
    tables(means)
    confidence_figure()


if __name__=="__main__":
    main()
