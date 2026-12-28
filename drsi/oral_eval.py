"""Evaluate only after the corresponding main experiment has finished."""
import argparse
from .scope import validate
from revisit.engine import Engine
from revisit.oral_eval import authorization,collect


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('size',type=int,choices=[4,8])
    a=cli.parse_args()
    validate()
    authorization(a.size,'dev')
    engine=Engine(a.size)
    for split in ('dev','test'):
        collect(engine,split)
