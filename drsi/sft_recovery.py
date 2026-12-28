"""Run the six original binary SFT cells as one finite recovery batch.

Interlock with the existing stage-3 driver. That shell is waiting for
its active GRPO process. Only that exact shell, identified by launch id,
parent-child relationship and process start time, is held while the SFT jobs run.
The trainer is never paused. The original queue will see the completed
cells and skip them using its existing done marker.
"""
import argparse
from datetime import datetime, timezone
import itertools
import json
import os
from pathlib import Path
import time
import signal
import subprocess

from drsi.binary_sft_v2 import DATA, HUB, contract
from revisit.engine import RUN, identity


def require(pid, argv):
    d=Path("/proc")/str(pid)
    assert d.owner()==Path("/proc/self").resolve().owner()
    assert (d/"cwd").resolve()==Path.cwd()
    assert (d/"cmdline").read_bytes().decode().rstrip("\x00").split("\x00")==argv


def stamp(*args):
    print(datetime.now(timezone.utc).isoformat(),*args,flush=True)


def guard(b,shell,child,arm,phase):
    out=Path(os.environ["OUT"])
    assert shell==int((out/f"third-scope-{b}.pid").read_text())
    proc=Path("/proc")/str(child)
    root=HUB/f"grpo-{b}-27-{arm}"
    launch=json.loads((root/"launch.json").read_bytes())
    card={4:4,8:5}[b]
    assert child==int((root/"driver.pid").read_text())==launch["pid"]
    assert str(card)==launch["gpu"]==os.environ["CUDA_VISIBLE_DEVICES"]
    assert int((proc/"stat").read_text().split()[3])==shell
    width=128//b if arm=="fused" else 64//b
    require(shell,["bash","drsi/third_scope.sh",str(b)])
    require(child,[os.environ["PY"],"-m","drsi.binary_scope","grpo",str(b),"27",
                   "--steps","128","--tag",arm,"--micro",str(width),"--lr","3e-5"])
    jobs=list(itertools.product((27,37,47),("fused","target")))
    for t,tag in jobs:
        name,args,code=contract(b,t,tag)
        spec=json.loads((DATA/name/"spec.json").read_bytes())
        assert spec["code"]==code and spec["args"]==args
        assert (DATA/name/"tokens").is_dir() and (DATA/name/"counts.json").is_file()
    stamp("Validated waiting shell and active GRPO child",b,shell,child,arm,identity(__file__))
    if phase=="check":return
    assert phase=="run"
    controller=Path("/proc")/str(shell)
    token=(controller/"stat").read_text().split()[21]
    child_token=(proc/"stat").read_text().split()[21]
    def driver_signal(kind):
        require(shell,["bash","drsi/third_scope.sh",str(b)])
        assert (controller/"stat").read_text().split()[21]==token and shell>1
        assert int((out/f"third-scope-{b}.pid").read_text())==shell
        os.kill(shell,kind)

    def active():
        try:
            state=(proc/"stat").read_text().split()
        except FileNotFoundError:
            return False
        return state[21]==child_token and state[2]!="Z"
    assert active()
    # No other process or process group receives a signal.
    def interrupted(sig,frame):
        raise SystemExit(128+sig)
    for sig in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,interrupted)
    stamp("Holding the waiting shell only")
    try:
        driver_signal(signal.SIGSTOP)
        while active():
            time.sleep(2)
        assert (root/"done.json").is_file()
        stamp("GRPO complete")
        for t,tag in jobs:
            dest=RUN/"logs"/f"{b}-v2-sft-{tag}-{t}.log"
            stamp("SFT",t,tag,dest)
            args=["bash","drsi/binary_sft_v2.sh",str(b),str(t),tag,"train"]
            with dest.open("x") as f:
                subprocess.run(args,check=True,stdout=f,stderr=subprocess.STDOUT)
            assert (HUB/f"sft-{b}-{t}-{tag}"/"done.json").is_file()
            stamp("complete",t,tag)
    finally:
        driver_signal(signal.SIGCONT)
        stamp("Released original stage 3")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("size",type=int,choices=(4,8))
    p.add_argument("driver",type=int)
    p.add_argument("child",type=int)
    p.add_argument("arm",choices=("target","fused"))
    p.add_argument("phase",choices=("check","run"))
    a=p.parse_args()
    guard(a.size,a.driver,a.child,a.arm,a.phase)
