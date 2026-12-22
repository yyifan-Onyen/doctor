"""Hold a doctor (and, unless DRSI_SOCKET_RUN_READER points elsewhere) reader worker for a server run
until terminated, so study, GRPO and ablation controllers can share them and restart independently.

    DRSI_RUN=srv-4b DRSI_MODEL=4b DRSI_DOCTOR_GPU=6 DRSI_READER_GPU=6 ... gpu_job.sh serve
Clients set DRSI_SOCKET_RUN=srv-4b (or DRSI_SOCKET_RUN_DOCTOR / DRSI_SOCKET_RUN_READER).
"""
import os
import time
from ..launch import workers


def main():
    os.environ["DRSI_WORKER_MODULE"] = "drsi.grounded.worker"
    with workers():
        print("SERVING", os.environ["DRSI_RUN"], flush=True)
        while True:
            time.sleep(3600)


if __name__ == "__main__":
    main()
