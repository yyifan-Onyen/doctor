"""Publish primary and follow-up rows together while preserving their analysis groups."""
from pathlib import Path

from .report import csv_write, verification
from .study import OUT, CHECKPOINT, DATA, read, filehash


LABELS = {
    "raw": ("Raw 4B", "primary"),
    "once": ("One-shot SFT", "primary"),
    "r1": ("RSI round 1", "primary"),
    "r2": ("RSI round 2", "primary"),
    "r3-resample": ("RSI round 3, unguided resampling", "development follow-up"),
    "r3-feedback": ("RSI round 3, feedback revision", "development follow-up"),
    "raw_card": ("Raw 4B + interview skill prompt", "prompt comparison"),
    "once_card": ("One-shot SFT + interview skill prompt", "prompt comparison"),
    "r2_card": ("RSI round 2 + interview skill prompt", "prompt comparison"),
    "raw_20b": ("Raw 20B", "model reference"),
}


def main():
    verification()
    primary={r["method"]:r for r in read(OUT/"summary.json")["test"]["main"]}
    revision=read(OUT/"revision-summary.json")["test"]
    source=read(DATA/"test.json")
    table=[]
    for arm,(name,group) in LABELS.items():
        rows=read(OUT/"test"/(arm+".json"))
        if len(rows)!=len(source) or {e["id"] for e in rows}!={c["id"] for c in source}:
            raise RuntimeError("Missing or duplicate cases")
        score=primary.get(arm) or revision[arm]
        if score["scored"]!=sum(e["score"] is not None for e in rows):
            raise RuntimeError("Reported coverage mismatch")
        if arm.startswith("r3-"):
            meta=read(CHECKPOINT/(arm+".json"))
            adapter=Path(meta["adapter"])
            audit=read(adapter.parent/"mask_audit.json")
            if (meta["inputs"]["parent"]!=read(CHECKPOINT/"r2.json")["sha256"] or meta["steps"]!=24
                or meta["sha256"]!=filehash(adapter/"adapter_model.safetensors")
                or sum(r["tokens"] for r in audit if r["selected"])!=3072
                or any(not r["id"].startswith("train-") for r in audit)):
                raise RuntimeError("Third-round training provenance mismatch")
        table.append(dict(method=arm,label=name,analysis=group,mean=score["mean"],ci_low=score["lo"],
                          ci_high=score["hi"],scored=score["scored"],assigned=score["assigned"]))
    csv_write(OUT/"main-table.csv",table)


if __name__=="__main__":
    main()
