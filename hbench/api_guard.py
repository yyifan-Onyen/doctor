"""Kill switch for paid API use (user instruction relayed by the coordinator, 2026-12-03).

While <RAID>/runs/hbench/NO_API exists, no process may call a remote (paid) endpoint:
- enforce(entry) at every command-line entry point: refuses outright (exit 5) when the process was started with
  HBENCH_ALLOW_REMOTE=1, otherwise removes OPENAI_API_KEY / HBENCH_ALLOW_REMOTE from the environment and sets
  HBENCH_REMOTE_BUDGET_USD=0, so hbench.core refuses to build or call any non-local role client;
- check(what) before each Batch API upload / submission (hbench/openai_batch.py).
The paid wrappers (hbench/scripts/paid_formal.sh, hb_paid.sh, hrsi/scripts/hrsi_paid.sh) refuse on the same file.
Remove the file only when the user explicitly re-enables the API.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

FLAG = Path(os.environ.get("HBENCH_RAID", "/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor")) / "runs" / "hbench" / "NO_API"


def api_disabled() -> bool:
    return FLAG.exists()


def message(what: str) -> str:
    return f"{what}: refusing: the OpenAI API is disabled by user instruction ({FLAG} exists)"


def check(what: str) -> None:
    if api_disabled():
        raise PermissionError(message(what))


def enforce(entry: str) -> None:
    if not api_disabled():
        return
    if os.environ.get("HBENCH_ALLOW_REMOTE") == "1":
        sys.stderr.write(message(entry) + "\n")
        raise SystemExit(5)
    for k in ("OPENAI_API_KEY", "HBENCH_ALLOW_REMOTE"):
        os.environ.pop(k, None)
    os.environ["HBENCH_REMOTE_BUDGET_USD"] = "0"
