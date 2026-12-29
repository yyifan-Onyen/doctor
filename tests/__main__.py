"""Run every test_* function in this folder without extra packages: python -m tests [test_sim ...]. Every file runs in a process of its own, all at once."""

import importlib
import pathlib
import subprocess
import sys
import traceback


def run(stem: str) -> int:
    bad = n = 0
    for name, fn in list(vars(importlib.import_module(f"tests.{stem}")).items()):
        if name.startswith("test_") and callable(fn):
            n += 1
            try:
                fn()
            except Exception:
                bad += 1
                print(f"FAILED {stem}.{name}")
                traceback.print_exc()
    print(f"{n - bad} of {n} passed in {stem}")
    return bool(bad)


if len(sys.argv) == 2:
    sys.exit(run(sys.argv[1]))
stems = sys.argv[1:] or sorted(f.stem for f in pathlib.Path(__file__).parent.glob("test_*.py"))
jobs = [
    subprocess.Popen(
        [sys.executable, "-m", "tests", s], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    for s in stems
]
for job in jobs:
    print(job.communicate()[0], end="")
sys.exit(any(job.returncode for job in jobs))
