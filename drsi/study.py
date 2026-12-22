"""Freeze a benchmark, run rollouts and LoRA training, then evaluate on the locked cases."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile

from .benchmark import cases, digest
from .calibrate import check
from .interview import rollout, rpc


HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ["DRSI_ROOT"])
RUN = os.environ["DRSI_RUN"]
OUT = Path(os.environ["DRSI_DIR"])
DATA = ROOT / "data" / RUN
CHECKPOINT = ROOT / "checkpoints" / RUN
BUDGET = 3072
ARMS = {"raw": (None, "plain"), "raw_card": (None, "card"), "once": ("once", "plain"),
        "r1": ("r1", "plain"), "r2": ("r2", "plain"), "once_card": ("once", "card"),
        "r2_card": ("r2", "card")}


def filehash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def immutable(path, data):
    if path.exists() and read(path) != data:
        raise RuntimeError(f"Frozen inputs changed at {path}. Use a new run name.")
    if not path.exists():
        save(path, data)


def freeze():
    for d in (DATA, CHECKPOINT, OUT):
        d.mkdir(parents=True, exist_ok=True)
    manifests = {"train0": cases("train"), "train1": cases("train", 1),
                 "dev": cases("dev"), "test": cases("test")}
    for key, records in manifests.items():
        immutable(DATA / f"{key}.json", records)
    # Model hashes refer to the exact local bytes, including all six shards.
    models = {}
    for key in ("DRSI_QWEN", "DRSI_READER_MODEL"):
        model = Path(os.environ[key])
        models[key] = {f.name: filehash(f) for f in sorted(model.iterdir()) if f.is_file()}
    config = dict(models=models, manifests={k:digest(v) for k,v in manifests.items()},
                  sources={p.name:filehash(p) for p in [HERE / n for n in
                           ("benchmark.py","interview.py","worker.py","study.py","train.sh","sft_data.py","calibrate.py","chat.py")]},
                  llama_factory=subprocess.check_output(["git","-C","third_party/LlamaFactory","rev-parse","HEAD"],
                                                        text=True).strip(),
                  arms=ARMS, paired_primary=["r2","raw"], training_contrast=["r2","once"],
                  inference_contrast=["r2_card","raw_card"], epoch_count=4, tokens_per_wave_per_epoch=BUDGET,
                  training_candidates=["plain","card","card"], steps_per_wave=24,
                  checkpoint_rule="Report both fixed rounds; primary is r2 evaluated without the skill prompt.",
                  inference=f"Local {Path(os.environ['DRSI_QWEN']).name} with thinking disabled and frozen {Path(os.environ['DRSI_READER_MODEL']).name}, separate contexts.",
                  scoring="Two disclosure flags worth 2 points each plus three blinded 0-2 clinical interview ratings.",
                  uncertainty="Paired bootstrap over held-out activity families; technical missingness reported.",
                  seed=6221)
    immutable(OUT / "protocol.json", json.loads(json.dumps(config)))
    if not (OUT / "calibration.json").exists():
        calibration = check(OUT / "calibration.json")
    else:
        calibration = read(OUT / "calibration.json")
    anchors = defaultdict(list)
    for e in calibration["final"]:
        anchors[e["anchor"]].append(e["score"])
    if (sum(x["expected"] == x["observed"] for x in calibration["routes"]) < 7 or
        any(x is None for a in anchors.values() for x in a) or
        min(anchors["matched"]) <= max(anchors["opposite"]) or
        min(anchors["matched"]) <= max(anchors["generic"])):
        raise RuntimeError("Development controls failed. Inspect calibration before formal use.")
    print("Protocol frozen, calibration verified.", flush=True)


def cached_rollout(key, jobs, adapter, training=False):
    # Commit each finished batch atomically; bind its prompts, checkpoint and protocol.
    directory = OUT / "trajectories" / key
    signature = digest([filehash(OUT/"protocol.json"), jobs,
                        filehash(Path(adapter)/"adapter_model.safetensors") if adapter else None, training])
    immutable(directory / "input.json", {"signature":signature, "size":len(jobs)})
    values = []
    for start in range(0, len(jobs), 48):
        part = directory / f"{start:04d}.json"
        if not part.exists():
            eps = rollout(jobs[start:start+48], adapter, training=training)
            save(part, eps)
        values.extend(read(part))
    return values


def collect(name, wave, parent=None):
    source = read(DATA / f"train{wave}.json")
    jobs = [(c, m, j) for c in source for j, m in enumerate(("plain","card","card"))]
    random.Random(501 + wave).shuffle(jobs)
    episodes = cached_rollout("collect-" + name, jobs, parent, True)
    by_case = defaultdict(list)
    for ep in episodes:
        if ep["score"] is not None:
            by_case[ep["id"]].append(ep)
    best = []
    for c in source:
        group = by_case[c["id"]]
        if not group:
            raise RuntimeError(f"No completed candidate for {c['id']}")
        best.append(max(group, key=lambda ep:(ep["score"], -ep["sample"])))
    path = DATA / f"selected-{name}.json"
    immutable(path, best)
    print(name, "selected", len(best), "mean", round(sum(e["score"] for e in best)/len(best),2), flush=True)
    return path


def train(name, waves, parent=None):
    args = dict(inputs=[filehash(p) for p in waves], protocol=filehash(OUT/"protocol.json"),
                parent=filehash(Path(parent)/"adapter_model.safetensors") if parent else None)
    manifest = CHECKPOINT / f"{name}.json"
    if manifest.exists():
        record = read(manifest)
        adapter = Path(record["adapter"])
        if record["inputs"] != args or filehash(adapter/"adapter_model.safetensors") != record["sha256"]:
            raise ValueError("Checkpoint provenance mismatch")
        return str(adapter)
    folder = Path(tempfile.mkdtemp(prefix=f"{name}-", dir=CHECKPOINT))
    print("Training", name, folder, flush=True)
    with (folder/"train.log").open("w") as f:
        subprocess.run(["bash",str(HERE/"train.sh"),str(folder),parent or "base",str(BUDGET), *map(str,waves)],
                       stdout=f, stderr=subprocess.STDOUT, check=True)
    adapter = folder / "adapter"
    state = read(adapter/"trainer_state.json")
    if state["global_step"] != 24 * len(waves):
        raise RuntimeError(f"Incorrect number of optimizer steps: {state['global_step']}")
    weights = filehash(adapter/"adapter_model.safetensors")
    if weights == args["parent"]:
        raise RuntimeError("No weight update")
    save(manifest, dict(adapter=str(adapter), inputs=args, sha256=weights, steps=state["global_step"]))
    return str(adapter)


def train_all():
    w1 = collect("shared", 0)
    r1 = train("r1", [w1])
    w2 = collect("on-policy", 1, r1)
    train("r2", [w2], r1)
    offline = collect("static", 1)
    train("once", [w1, offline])


def evaluate_split(split):
    records = read(DATA / f"{split}.json")
    for name, (checkpoint, mode) in ARMS.items():
        adapter = read(CHECKPOINT/f"{checkpoint}.json")["adapter"] if checkpoint else None
        jobs = [(c,mode,0) for c in records]
        random.Random(909).shuffle(jobs)
        episodes = cached_rollout(split + "-" + name, jobs, adapter)
        immutable(OUT / split / f"{name}.json", episodes)
        print("Completed", split, name, len(episodes), flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["freeze","train","dev","test","all"])
    stage = cli.parse_args().stage
    freeze()
    if stage in {"train","all"}:
        train_all()
    if stage in {"dev","all"}:
        evaluate_split("dev")
    if stage in {"test","all"}:
        evaluate_split("test")


if __name__ == "__main__":
    main()
