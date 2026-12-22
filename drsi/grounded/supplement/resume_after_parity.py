"""Move the pretest diagnostic aside, validate the serving fix, and continue the registered run."""
import errno
import os
from pathlib import Path
import socket
import time
from ..study import OUT,ROOT,CHECKPOINT,read,save
from ...interview import rpc

def quarantine():
    if (OUT/"test").exists(): raise RuntimeError("Expected a pre-test correction")
    dest=OUT/"backend-diagnostic"
    dest.mkdir(exist_ok=True)
    for name in ("dev","eval-inputs/dev","reader-controls-evaluation.json","reader-controls-selection.json","reader-status.json"):
        old=OUT/name
        away=dest/name
        if not away.exists() and old.exists():
            away.parent.mkdir(parents=True,exist_ok=True)
            old.rename(away)
    if not (dest/"dev/s6221-on-r1-step6.json").exists(): raise RuntimeError("Missing diagnosis inputs")
    for role in ("doctor","reader"):
        address=Path(os.environ["TMPDIR"])/os.environ["DRSI_RUN"]/(role+".sock")
        if address.exists():
            with socket.socket(socket.AF_UNIX) as sock:
                if sock.connect_ex(str(address))!=errno.ECONNREFUSED: raise RuntimeError("Existing worker still active")
            address.rename(address.with_suffix(".abandoned-v2-socket"))

def main():
    import fcntl
    # The old controller holds this file lock through completion of its two already-running R1 trainers.
    with (OUT/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        quarantine()
    from . import backend
    backend.main()

if __name__=="__main__":
    main()
