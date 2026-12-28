"""Extract two paired readings of ONE interview at a time.

The only intervention is a renaming of the two public marks in its account.
Recording both argument orders allows us to distinguish sensitivity to a
binding from the answer bias on identical prompts. No menu, source identifier,
other interview, reward or held-out statistic enters the transformer.
"""
from argparse import ArgumentParser
from pathlib import Path
import os
import time

import numpy as np

from .engine import MODELS, RAID, checksum, identity, prompt
from .make import load
from .policy import replace
from .record import public, passages
from .seal import commit, read as get

ROOT = RAID / "runs" / "binding-probe"
COLORS = ("red", "blue")
STYLES = ("question", "verify", "bare")
OPEN = ("fit", "dev", "screen", "confirm")
PARTS = OPEN + ("reserve",)
BATCH = 16


def canon(t):
    e = passages(t.opening, t.response)
    first = e.marker_order("account")[0]
    return replace(e.account, e.marks[::1-2*first], COLORS)


def questions(s, style):
    assert style in STYLES
    for order in (COLORS, COLORS[::-1]):
        account = replace(s, COLORS, order)
        if style == "question":
            body = (f'I looked at both red and blue. Here is my account.\n"{account}"\n'
                    'Which one did I personally go back to, according to my final account? '
                    'Answer A for red or B for blue. Give just the letter.')
        elif style == "verify":
            body = (f'First I looked at two things, marked red and blue. I said,\n"{account}"\n'
                    'Is it true that I myself actually looked at red a second time? '
                    'Answer A if yes and B if no. Give just the letter.')
        else:
            body = account
        yield prompt(body)


def corpus(part):
    if part in OPEN:
        return load(part)
    assert part == "reserve"
    from .probe_plan import verify
    from .reserve import read
    verify()
    return read()


def directory(b, part, style):
    return ROOT / f"{b}" / part / style


def index(part):
    accounts = [canon(public(row)) for row in corpus(part)]
    key = {s: j for j, s in enumerate(dict.fromkeys(accounts))}
    return list(key), np.array([key[s] for s in accounts], dtype=int)


def signature(b, part, style, texts):
    return dict(size=b, part=part, style=style, extractor=identity(__file__),
                prompt=checksum(texts), path=MODELS[b].name,
                config=identity(str(MODELS[b] / 'config.json')),
                tokenizer=identity(str(MODELS[b] / 'tokenizer.json')))


def collect(b, part, style):
    folder = directory(b, part, style)
    strings, inverse = index(part)
    prompts = [z for s in strings for z in questions(s, style)]
    log = get(folder / "log.json")
    assert log["stamp"] == signature(b, part, style, prompts)
    assert log["array"] == identity(str(folder / "records.npz"))
    with np.load(folder / "records.npz", allow_pickle=False) as z:
        assert z["state"].shape[:3] == (len(strings), 2, len(log["depths"]))
        assert z["score"].shape == (len(strings), 2)
        return z["state"], z["score"], z["length"], inverse, log


class Model:
    def __init__(self, b):
        import torch
        import transformers as hf
        self.torch = torch
        cpu = os.environ['CUDA_VISIBLE_DEVICES'] == ''
        if cpu:
            assert not torch.cuda.is_available()
        else:
            assert os.environ["CUDA_VISIBLE_DEVICES"] in ("4", "5", "6", "7")
            assert torch.cuda.device_count() == 1
        self.device = 'cpu' if cpu else 'cuda:0'
        self.b = b
        self.tokenizer = tok = hf.AutoTokenizer.from_pretrained(
            MODELS[b], local_files_only=True, trust_remote_code=False)
        self.model = full = hf.AutoModelForCausalLM.from_pretrained(
            MODELS[b], local_files_only=True, dtype=torch.bfloat16,
            trust_remote_code=False, attn_implementation='sdpa',
        ).to(self.device).eval().requires_grad_(False)
        ids = [tok.encode(s, add_special_tokens=False) for s in 'AB']
        assert all(len(v) == 1 for v in ids)
        self.readout = full.lm_head.weight[[v[0] for v in ids], :].float()
        n = len(full.model.layers)
        self.depths = [round(n*x/8) for x in (2, 4, 5, 6, 7, 8)]
        self.meta = dict(device=self.device, dtype=str(full.dtype), cpu_threads=torch.get_num_threads(),
                         torch=torch.__version__, transformers=hf.__version__, batch=BATCH)
        print(self.meta, self.depths, flush=True)

    def forward(self, batch, rows):
        torch = self.torch
        ends = torch.tensor([len(x)-1 for x in batch], device=self.device)
        idx = torch.arange(len(batch), device=self.device)
        width = (max(map(len, batch))+15)//16*16
        ids = torch.tensor([x + [self.tokenizer.pad_token_id]*(width-len(x)) for x in batch],
                           device=self.device)
        # Right padding can only affect later tokens in a causal decoder.
        # Read the final pre-normalization residual at each selected block.
        def select(layer, inp, out):
            value = out[0] if isinstance(out, tuple) else out
            rows.append(value[idx, ends].float().cpu().numpy())
        handles = [self.model.model.layers[d-1].register_forward_hook(select) for d in self.depths]
        try:
            z = self.model.model(input_ids=ids, use_cache=False).last_hidden_state[idx, ends]
            logits = z.float() @ self.readout.T
        finally:
            for hook in handles:
                hook.remove()
        assert len(rows) == len(self.depths)
        return (logits[:, 0] - logits[:, 1]).cpu().numpy()

    def run(self, part, style):
        out = directory(self.b, part, style)
        if (out / "log.json").exists():
            collect(self.b, part, style)
            print("verified", self.b, part, style, flush=True)
            return
        texts, inverse = index(part)
        prompts = [z for s in texts for z in questions(s, style)]
        stamp = signature(self.b, part, style, prompts)
        ids = self.tokenizer(prompts, add_special_tokens=False)["input_ids"]
        assert min(map(len, ids)) >= 4 and max(map(len, ids)) < 320
        lengths = np.array(list(map(len, ids)), dtype=np.int32)
        order = np.argsort(lengths, kind="stable")
        undo = np.argsort(order)
        start = time.time()
        states, scores = [], []
        with self.torch.inference_mode():
            for i in range(0, len(order), BATCH):
                rows = []
                score = self.forward([ids[j] for j in order[i:i+BATCH]], rows)
                states.append(np.stack(rows, axis=1))
                scores.append(score)
                if i % (BATCH*10) == 0 or i+BATCH >= len(order):
                    print(self.b, style, part, i, len(order), round(time.time()-start, 2), flush=True)
        duration = time.time()-start
        state = np.concatenate(states)[undo].reshape(len(texts),2,len(self.depths),-1)
        score = np.concatenate(scores)[undo].reshape(len(texts),2)
        assert np.isfinite(state).all() and np.isfinite(score).all()
        out.mkdir(exist_ok=True, parents=True)
        tmp = out / f"tmp-{os.getpid()}.npz"
        np.savez(tmp, state=state, score=score, length=lengths.reshape(-1,2))
        path = out / "records.npz"
        if path.exists():
            assert identity(str(tmp)) == identity(str(path))
        else:
            os.link(tmp, path)
        tmp.unlink()
        commit(out / "log.json", dict(stamp=stamp, depths=self.depths, meta=self.meta,
                                       n_unique=len(texts), n_inputs=len(inverse),
                                       tokens=int(lengths.sum()), seconds=duration,
                                       array=identity(str(path))))
        collect(self.b, part, style)


if __name__ == "__main__":
    arg = ArgumentParser()
    arg.add_argument("size", type=int, choices=MODELS)
    arg.add_argument("parts", nargs="+", choices=PARTS)
    arg.add_argument("--styles", nargs="+", choices=STYLES, default=["question"])
    args = arg.parse_args()
    model = Model(args.size)
    for style in args.styles:
        for split in args.parts:
            model.run(split, style)
