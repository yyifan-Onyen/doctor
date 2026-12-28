"""Local independent audit with no external data transfer."""
import argparse
from revisit.panel import Judge,MODELS
from drsi.scope import validate


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=MODELS)
    p.add_argument('split',choices=('dev','test'))
    p.add_argument('phases',nargs='+',choices=('calibration','source','review'))
    a=p.parse_args()
    validate()
    if a.split=='test':
        from revisit.seal import authorize_panel
        authorize_panel(a.model,a.phases)
    judge=Judge(a.model)
    for phase in a.phases:judge.assess('fit' if phase=='calibration' else a.split,phase)
