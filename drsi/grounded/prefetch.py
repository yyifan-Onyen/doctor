"""Collect a run's fixed-collector (base-model) pools ahead of its controller, through another server.

The controller collects pools one at a time. Fixed-collector pools use the base model, so they can be
collected early and in parallel. This helper calls the controller's own ``collect`` (same cases, seeds,
selection and chunk files) on those pools from the end of the controller's order, and stops before it
would reach the pool the controller is working on or will start next. The controller later finds the
chunks, rebuilds the identical pool and trains on it.

    DRSI_RUN=grounded-qwen3-1p7b DRSI_SOCKET_RUN_DOCTOR=srv-1p7b2 DRSI_SOCKET_RUN_READER=srv-4b \
        bash drsi/grounded/gpu_job.sh prefetch
"""
import os
from . import study


def main():
    study.freeze()
    order = sorted((k for k in study.keys() if k[2] == "static"), key=lambda k: (k[1], study.SEEDS.index(k[0])))
    # DRSI_PREFETCH_PART=k/n: this helper only takes pools whose position from the end is k mod n.
    part, parts = map(int, os.getenv("DRSI_PREFETCH_PART", "0/1").split("/"))
    mine = set()
    for back, key in enumerate(reversed(order)):
        index = order.index(key)
        if back % parts != part:
            continue
        if (study.OUT / "collection" / study.pool_name(key) / "summary.json").exists():
            continue
        # The controller's frontier: started pools without a helper marker.
        folder = lambda k: study.OUT / "collection" / study.pool_name(k)
        started = [i for i, k in enumerate(order) if folder(k).exists() and not (folder(k) / "prefetch.marker").exists()]
        frontier = max(started, default=-1)
        if index <= frontier + 2:
            print("PREFETCH stop at", study.pool_name(key), "controller frontier", frontier, flush=True)
            return
        mine.add(key)
        folder(key).mkdir(parents=True, exist_ok=True)
        (folder(key) / "prefetch.marker").write_text(os.getenv("DRSI_PREFETCH_PART", "0/1") + "\n")
        study.collect(key, None)
        print("PREFETCH done", study.pool_name(key), flush=True)


if __name__ == "__main__":
    main()
