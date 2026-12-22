"""Identical-system rule (amendment Am37): a learning run whose frozen harness is byte-identical to H_0 (same content
hash as hrsi.harness.initial) is the fixed row 1 system (Qwen3-8B, official prompt). It gets no separate test; its
test numbers are row 1's at the paired seed (run seed 6221 / 1731 / 9083 -> row 1 seed 1 / 2 / 3), marked
"identical system".

  python -m hrsi.identical                 # writes runs/hrsi/identical_systems.json, prints it
  python -m hrsi.identical --check RUN_DIR # exit 0 if RUN_DIR's frozen harness equals H_0, 1 if it differs, 2 if not frozen
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from hbench import core

from . import harness as hz

RUNS = core.RAID / "runs" / "hrsi"
TEST = core.RAID / "runs" / "hbench" / "test"
OUT = RUNS / "identical_systems.json"
TSEED = {6221: 1, 1731: 2, 9083: 3}


def h0_sha(bench: str) -> str:
    return hz.Harness(hz.initial(bench)).sha256()


def status(run_dir: Path) -> dict | None:
    fz_path = Path(run_dir) / "frozen.json"
    if not fz_path.exists():
        return None
    fz = json.loads(fz_path.read_text())
    h = hz.Harness.load(fz["harness_file"])
    if h.sha256() != fz.get("content_sha256"):
        raise SystemExit(f"{run_dir}: harness file does not match frozen.json")
    bench, seed = fz["bench"], int(fz["seed"])
    same = h.sha256() == h0_sha(bench)
    out = {"run": str(run_dir), "bench": bench, "seed": seed, "method": fz.get("method", "rsi"),
           "final_version": fz.get("final_version"), "harness_sha256": h.sha256(), "h0_sha256": h0_sha(bench), "identical_to_h0": same}
    if same and seed in TSEED:
        t = TSEED[seed]
        splits = ("id", "x") if bench == "maque" else ("main", "hard")
        pre = "mq" if bench == "maque" else "hb"
        out["stands_in"] = {"row": 1, "test_seed": t, "stack_A_runs": [str(TEST / f"{pre}-{s}-row1-s{t}.A") for s in splits]}
    return out


def collect() -> dict:
    rows = [s for d in sorted(RUNS.glob("*-rsi-s*")) + sorted(RUNS.glob("*-gepa-s*")) + sorted(RUNS.glob("*-ace-s*")) + sorted(RUNS.glob("*-er-*"))
            if not d.name.startswith("pilot") and (s := status(d)) is not None]
    return {"written_at": core.now_iso(), "rule": __doc__.split("\n\n")[0], "runs": rows}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--check"]:
        s = status(Path(argv[1]))
        return 2 if s is None else (0 if s["identical_to_h0"] else 1)
    res = collect()
    OUT.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
