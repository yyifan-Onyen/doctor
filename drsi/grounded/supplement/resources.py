"""Share one physical GPU between the alternating inference roles when it has room."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack,contextmanager
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import time
from ..study import CHECKPOINT,OUT,SEEDS,evaluate,read,train,wave_pool
from ...interview import rpc
from ...launch import available,release,workers
from ...study import HERE,save

@contextmanager
def inference():
    card=int(os.getenv("DRSI_READER_GPU","1"))
    if card not in range(4): raise ValueError("Unauthorized inference device")
    # The two roles alternate. Both KV caches stay bounded, leaving other tasks a margin.
    total,free=available(card)
    if free < .61*total + 4096:
        with workers():
            yield [int(os.getenv("DRSI_TRAIN_GPU","2")),int(os.getenv("DRSI_STATIC_GPU","3"))]
        return
    def stop(signum,frame): raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGHUP,stop)
    stamp=time.strftime("%Y%m%d-%H%M%S")
    with ExitStack() as stack:
        lock=stack.enter_context((OUT/"controller.lock").open("a"))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        children=[]
        for role,fraction in (("doctor",.26),("reader",.35)):
            total,free=available(card)
            if free < fraction*total+3072: raise RuntimeError("Insufficient headroom for second inference process")
            address=Path(os.environ["TMPDIR"])/os.environ["DRSI_RUN"]/(role+".sock")
            if address.exists(): raise RuntimeError(f"Unexpected active socket {address}")
            log=stack.enter_context((OUT/f"{role}-{stamp}-shared.log").open("x"))
            child=subprocess.Popen(["bash",str(HERE/"worker.sh"),role,str(card),"--fraction",str(fraction)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            stack.callback(release,child)
            until=time.monotonic()+900
            while not address.exists():
                if child.poll() is not None or time.monotonic()>until: raise RuntimeError(f"{role} failed startup, see {log.name}")
                time.sleep(1)
            if rpc(role,"info")["pid"]!=child.pid: raise RuntimeError("Socket ownership mismatch")
            children.append((role,child))
        devices=[g for g in (0,2,3,1) if g!=card]
        save(OUT/"resource-allocation.json",dict(inference=card,training_devices=devices,doctor_fraction=.26,reader_fraction=.35,
                                                  training="One trainer per device. Skip a device without room. Existing jobs continue."))
        yield devices
        for role,child in children:
            if child.poll() is None and rpc(role,"info")["pid"]==child.pid:
                rpc(role,"end")
                child.wait(timeout=90)

def schedule(devices):
    # Adopt completed shared R1s, including the already-running external seed on GPU 2.
    complete={}
    pending={(rep,w,arm) for rep in SEEDS for w in (1,2) for arm in ("on","static")}
    pending.update((rep,2,"verified") for rep in SEEDS)
    data={}
    jobs={}
    checked=set()
    baselines=[("raw","plain","doctor"),("prompt","card","doctor"),("oracle","oracle","doctor"),
               ("position","position","doctor"),("20b","plain","reader")]
    def previous(rep,w,arm): return (rep,w-1,"on" if w==1 or arm=="verified" else arm)
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        while pending or jobs:
            for rep in SEEDS:
                ck=CHECKPOINT/f"s{rep}-on-r1.json"
                if ck.exists(): complete[rep,0,"on"]=read(ck)["adapter"]
            for job,key in list(jobs.items()):
                if job.done():
                    complete[key[:3]]=job.result()
                    del jobs[job]
            ready=sorted((k for k in pending if previous(*k) in complete),key=lambda k:(-k[1],SEEDS.index(k[0]),k[2]))
            busy={v[3] for v in jobs.values()}
            if (9083,0,"on") not in complete: busy.add(2)
            free=[g for g in devices if g not in busy and available(g)[1]>=54000]
            prepared=[k for k in ready if k in data]
            if prepared and free:
                k=prepared[0]
                rep,w,arm=k
                gpu=free[0]
                jobs[pool.submit(train,rep,w,arm,data[k],complete[previous(*k)],gpu)]=(*k,gpu)
                pending.remove(k)
                continue
            # Raw frozen-collector data do not depend on a parent weight.
            raw_pending=sorted((k for k in pending if k[2]=="static"),key=lambda k:(k[1],SEEDS.index(k[0])))
            todo=[k for k in ready+raw_pending if k not in data]
            if todo:
                k=todo[0]
                rep,w,arm=k
                if arm=="verified":
                    from .verified import dataset
                    base=(rep,w,"on")
                    if base not in data:
                        data[base]=wave_pool(rep,w,"on",complete[previous(*k)])
                    data[k]=dataset(rep)
                else:
                    collector=complete[previous(*k)] if arm=="on" else None
                    data[k]=wave_pool(rep,w,arm,collector)
                continue
            if baselines:
                n,mode,role=baselines.pop(0)
                evaluate("dev",n,mode=mode,role=role)
                continue
            dev=[k for k in complete if k not in checked]
            if dev:
                k=dev[0]
                rep,w,arm=k
                adapter=complete[k]
                name=f"s{rep}-{arm}-r{w+1}"
                if arm=="on":
                    for step in (6,12,18):
                        evaluate("dev",name+f"-step{step}",str(Path(adapter)/f"checkpoint-{step}"))
                evaluate("dev",name,adapter)
                checked.add(k)
                continue
            if jobs: wait(jobs,timeout=15,return_when=FIRST_COMPLETED)
            elif pending: time.sleep(10)
