"""Doctor RSI entry point.

    <doctor-rsi env>/bin/python -m drsi --model 1.7b|4b [--run NAME] [--protocol grounded|interview]

``grounded`` (default) runs the paired evidence-use study end to end (drsi/grounded/run.sh);
``interview`` runs the earlier free-interview protocol (drsi/run.sh). Device assignment and the
individual jobs of the Qwen3 study are described in drsi/README.md.
"""
import argparse
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(prog="python -m drsi")
    parser.add_argument("--model", choices=("1.7b", "4b"), help="Qwen3 doctor size; otherwise DRSI_MODEL must be set")
    parser.add_argument("--run", help="New or existing doctor RAID run name")
    parser.add_argument("--protocol", choices=("grounded", "interview"), default="grounded")
    args = parser.parse_args()
    env = os.environ.copy()
    if args.model:
        env["DRSI_MODEL"] = args.model
    if args.run:
        env["DRSI_RUN"] = args.run
    here = Path(__file__).resolve().parent
    script = here / "grounded" / "run.sh" if args.protocol == "grounded" else here / "run.sh"
    return subprocess.run(["bash", str(script)], env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
