"""Run every test_* function in this folder without extra packages: python -m tests"""

import importlib
import pathlib
import sys
import traceback

bad = n = 0
for f in sorted(pathlib.Path(__file__).parent.glob("test_*.py")):
    for name, fn in vars(importlib.import_module(f"tests.{f.stem}")).items():
        if name.startswith("test_") and callable(fn):
            n += 1
            try:
                fn()
            except Exception:
                bad += 1
                print(f"FAILED {f.stem}.{name}")
                traceback.print_exc()
print(f"{n - bad} of {n} passed")
sys.exit(bool(bad))
