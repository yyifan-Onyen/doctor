"""Development only. No model is selected by these scores."""
import os
import sys
from .scope import unmarked_schedule, validate
from revisit.engine import Engine
from revisit import actor_control, transfer, orbit

if __name__=='__main__':
    validate()
    os.environ['VLLM_USE_V2_MODEL_RUNNER']='0'
    b=int(sys.argv[1])
    worker=Engine(b)
    actor_control.generate(worker,'dev')
    with unmarked_schedule():
        transfer.run(worker,'dev')
    orbit.report(b,'dev')
