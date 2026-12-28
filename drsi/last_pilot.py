"""Free-response instrument calibration on the 32 original training scenes."""
import sys
from revisit.pilot import examples
from revisit.record import public
from revisit.policy import free,first_pass
from revisit.engine import Engine


def free_examples(engine):
    turns=[public(r) for r in examples()]
    p=[free(t) for t in turns]
    engine.run('pilot','open-original',p,None,limit=96)
    notes=engine.run('pilot','open-notes',[first_pass(t) for t in turns],None,limit=112)
    revised=[q+'\nCheck this tentative note for errors before replying.\n'+
             (n['text'] if n['finish']=='stop' else '(no note)')+'\nReply to the speaker directly.'
             for q,n in zip(p,notes,strict=True)]
    engine.run('pilot','open-after-notes',revised,None,limit=96)


if __name__=='__main__':free_examples(Engine(int(sys.argv[1])))
