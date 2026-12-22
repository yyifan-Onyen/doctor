"""Own the two inference subprocesses for one complete study."""
from contextlib import ExitStack, contextmanager
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .interview import rpc
from .study import HERE, OUT, freeze, train_all, evaluate_split


def available(gpu):
    info = subprocess.check_output(
        ["nvidia-smi","-i",str(gpu),"--query-gpu=memory.total,memory.free","--format=csv,noheader,nounits"],
        text=True)
    return [int(s) for s in info.strip().split(",")]


def authorized():
    """Physical GPUs assigned to this job (DRSI_GPUS)."""
    return {int(g) for g in os.environ.get("DRSI_GPUS", "0,1,2,3").split(",")}


def release(proc):
    # Only this launcher starts these process groups. Other jobs can share the GPU.
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


@contextmanager
def workers():
    def stop(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGHUP, stop)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    with ExitStack() as stack:
        lock = stack.enter_context((OUT/"controller.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        children = []
        defaults = {"doctor": (0, .34), "reader": (1, .46)}
        for role in ("doctor", "reader"):
            if os.environ.get("DRSI_SOCKET_RUN_" + role.upper()):
                continue  # served by another run's worker
            default, fraction = defaults[role]
            gpu = int(os.getenv("DRSI_"+role.upper()+"_GPU", default))
            fraction = float(os.getenv("DRSI_"+role.upper()+"_FRACTION", fraction))
            if gpu not in authorized():
                raise ValueError(f"GPU {gpu} is not in DRSI_GPUS={os.environ.get('DRSI_GPUS')}")
            total, free = available(gpu)
            if free < total*fraction+2048:
                raise RuntimeError(f"GPU {gpu} has {free} MiB free for {role}; choose another authorized GPU")
            socket = Path(os.environ["TMPDIR"])/os.environ["DRSI_RUN"]/(role+".sock")
            if socket.exists():
                raise RuntimeError(f"Worker socket is already present at {socket}")
            log = stack.enter_context((OUT/f"{role}-{stamp}.log").open("x"))
            proc = subprocess.Popen(["bash",str(HERE/"worker.sh"),role,str(gpu),"--fraction",str(fraction)],
                                    stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            stack.callback(release,proc)
            children.append((role,proc,socket))
            # Start workers one at a time so two engines sharing a device profile memory separately.
            until=time.monotonic()+900
            while not socket.exists():
                if proc.poll() is not None or time.monotonic()>until:
                    raise RuntimeError(f"{role} startup failed; see {OUT}/{role}-{stamp}.log")
                time.sleep(1)
            if rpc(role,"info")["pid"] != proc.pid:
                raise RuntimeError("Socket does not belong to this launcher")
        yield
        for role,proc,_ in children:
            if proc.poll() is None and rpc(role,"info")["pid"] == proc.pid:
                rpc(role,"end")
                proc.wait(timeout=90)


def main():
    from . import report, oss_reference, transfer
    from .purpose_check import register
    with workers():
        freeze()
        register()
        oss_reference.register()
        transfer.register()
        subprocess.run([sys.executable,"-m","drsi.select","--register"],check=True)
        train_all()
        evaluate_split("dev")
        evaluate_split("test")
        subprocess.run([sys.executable,"-m","drsi.purpose_check"],check=True)
        for split in ("dev", "test"):
            if not (OUT/split/"raw_20b.json").exists():
                oss_reference.run(split)
        subprocess.run([sys.executable,"-m","drsi.transfer"],check=True)
        report.main()
        subprocess.run([sys.executable,"-m","drsi.revision","all"],check=True)
        subprocess.run([sys.executable,"-m","drsi.main_table"],check=True)
        subprocess.run([sys.executable,"-m","drsi.select"],check=True)


if __name__=="__main__":
    main()
