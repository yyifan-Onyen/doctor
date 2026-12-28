"""Binary answer availability and matched scalar readings.

Withholding rule and history are only controls on the *previous* trained
students. No gradients or labels are supplied to these new frozen readers.
"""
from itertools import product

import numpy as np
from . import possible as task, context_views as base, sharc_calibration as folds

PROBES=("direct","binary","joint")
VOTES=("direct","yes","no","project")
FAMILY={"direct":("direct",),"binary":("yes","no","project"),"joint":VOTES}
PANELS=("4","8","large")
READER={"4":("4",),"8":("8",),"large":("8","oss120")}
SIZES={"4":4,"8":8,"large":8}
FACETS=("free","supported")
DESIGNATED="large/with-joint/supported"
SECOND="8/with-joint/supported"


def settings():
    out={}
    for r,m in product(task.READERS,PROBES):
        out[r+"/only-"+m]=(None,None,(r,),m)
    for group in PANELS:
        q=SIZES[group]
        out[group+"/baseline"]=(q,"context",(),None)
        for m in PROBES:
            out[group+"/with-"+m]=(q,"context",READER[group],m)
        out[group+"/shuffle"]=(q,"pseudo",READER[group],"joint")
        out[group+"/plain"]=(q,"direct",READER[group],"joint")
    # Reproduce the two-technology system without the adapted readers.
    for m in PROBES:out["large/only-"+m]=(None,None,READER["large"],m)
    # Duplicated rows would add no information.
    assert out.pop("large/baseline")==out["8/baseline"]
    return out


def design(setting,banks,columns):
    b,kind,people,method=setting
    n=len(next(iter(columns.values()))["direct"])
    if kind is not None:
        names,x=banks[b].design(kind)
    else:
        names=list(task.data.LABELS)
        x=np.broadcast_to(np.eye(4),(n,4,4))
    assert x.shape==(n,4,len(names))
    if people:
        added={f"{r}/{v}":columns[r][v] for r in people for v in FAMILY[method]}
        names=names+list(added)
        x=np.concatenate([x,np.stack(list(added.values()),axis=2)],axis=2)
    assert len(names)==len(set(names))
    return names,x


def calibrate(names,x,y,fold):
    ids=np.arange(len(y))
    return dict(names=names,full=base.fit(x,y,ids),
                split=[base.fit(x,y,ids[fold!=j])for j in range(folds.N)])


def predict(names,x,trained,fold=None):
    assert trained["names"]==names
    if fold is None:
        out=x@np.asarray(trained["full"])
    else:
        out=np.einsum("ijm,im->ij",x,np.asarray(trained["split"])[fold])
    assert np.isfinite(out).all() and out.shape==x.shape[:2]
    return out


def run(part,rows,audits,banks,parameters=None):
    support,_=base.prior([u.turn for u in rows])
    dev=part=="dev"
    assert dev==(parameters is None)
    if dev:
        parameters={}
        fold=folds.folds(rows)
        y=np.array([r.outcome for r in rows])
    else:
        fold=None
    pred={}
    diag={}
    columns={}
    for r in task.READERS:
        columns[r],output,z=task.signals(audits[r],support)
        for tag,v in output.items():pred[r+"/raw-"+tag]=v[None]
        diag[r]={tag:int(v.sum()) for tag,v in z.items()}
    for key,setting in settings().items():
        names,x=design(setting,banks,columns)
        if dev:parameters[key]=calibrate(names,x,y,fold)
        logits=predict(names,x,parameters[key],fold)
        a,b,_=base.project(logits,support)
        for tag,values in zip(FACETS,(a,b),strict=True):
            pred[key+"/"+tag]=values[None,:]
    assert set(parameters)==set(settings()) and len(pred)==76
    return pred,parameters,diag
