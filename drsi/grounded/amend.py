"""Record a protocol amendment for a run: hashed source files whose content changed after freezing.

    DRSI_RUN=<run> ... python -m drsi.grounded.amend "reason" data.py study.py
Each entry stores the frozen and current hash of every listed file; study.freeze() then accepts exactly
these changes. Existing pools, checkpoints and evaluations keep their recorded inputs.
"""
import sys
import time
from .study import HERE, OUT, filehash, read, save


def main():
    reason, names = sys.argv[1], sys.argv[2:]
    frozen = read(OUT / "protocol.json")["sources"]
    path = OUT / "amendments.json"
    items = read(path) if path.exists() else []
    change = {}
    for name in names:
        current = filehash(HERE / name) if name != "chat.py" else filehash(HERE.parent / "chat.py")
        if current != frozen[name]:
            change[name] = dict(old=frozen[name], new=current)
    if not change:
        print("no change"); return
    items.append(dict(when=time.strftime("%Y-%m-%d %H:%M %Z"), reason=reason, sources=change))
    save(path, items)
    print("AMENDED", OUT.name, sorted(change))


if __name__ == "__main__":
    main()
