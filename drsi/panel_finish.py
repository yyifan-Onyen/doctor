"""Finish the blinded menu-free assessment on the original local judges."""
import argparse
from drsi.scope import validate
from revisit import panel, seal, exit_spoken


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=panel.MODELS)
    p.add_argument("parts", nargs="+", choices=("dev","test"))
    args = p.parse_args()
    validate()
    exit_spoken.check()
    if "test" in args.parts:
        seal.authorize_panel(args.model, ("source","review"))
    judge = panel.Judge(args.model)
    for part in args.parts:
        for phase in ("source","review"):
            judge.assess(part,phase)
        exit_spoken.collect(judge,part)


if __name__=="__main__":
    main()
