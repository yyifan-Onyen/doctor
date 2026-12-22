"""Local batch inference. Keep the Qwen3 base resident while evaluating distinct LoRAs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socketserver
import subprocess
import traceback


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("role", choices=["doctor", "reader"])
    cli.add_argument("gpu", type=int, choices=range(8))
    cli.add_argument("--fraction", type=float, default=0.36)
    args = cli.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from . import chat

    expected = subprocess.check_output(["nvidia-smi", "-i", str(args.gpu), "--query-gpu=uuid",
                                        "--format=csv,noheader"], text=True).strip().lower()
    if str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-") != expected[4:]:
        raise ValueError("CUDA mask and physical GPU disagree")
    doctor = args.role == "doctor"
    model = os.environ["DRSI_QWEN" if doctor else "DRSI_READER_MODEL"]
    tok = AutoTokenizer.from_pretrained(model)
    # gpt-oss-20b answers in Harmony's final channel; a Qwen3-14B reader runs with thinking disabled.
    oss = json.loads((Path(model) / "config.json").read_text())["model_type"] == "gpt_oss"
    if doctor:
        chat.check(tok, [dict(role="system", content="S"), dict(role="user", content="U")])
    opts = dict(enable_lora=True, max_lora_rank=32, max_loras=1) if doctor else {}
    engine = LLM(model=model, max_model_len=3072, dtype="bfloat16", max_num_seqs=64,
                 gpu_memory_utilization=args.fraction, disable_log_stats=True,
                 compilation_config={"cudagraph_capture_sizes": [1, 4, 8, 16, 32, 64]},
                 generation_config="vllm", **opts)
    address = Path(os.environ["TMPDIR"]) / os.environ["DRSI_RUN"] / (args.role + ".sock")

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            try:
                batch = json.loads(self.rfile.readline())
                if batch == "info":
                    result = {"pid": os.getpid(), "gpu": args.gpu, "model": model}
                elif batch == "end":
                    self.server.ending = True
                    result = "closing"
                else:
                    prompts = []
                    params = []
                    for row in batch["rows"]:
                        if doctor:
                            prompt = chat.prompt(row["messages"])
                        elif oss:
                            prompt = tok.apply_chat_template(row["messages"], tokenize=False,
                                                             add_generation_prompt=True, reasoning_effort="low")
                            if not batch.get("reason"):
                                prompt += "<|channel|>final<|message|>"
                        else:
                            prompt = tok.apply_chat_template(row["messages"], tokenize=False,
                                                             add_generation_prompt=True, enable_thinking=False)
                            if not prompt.endswith("<think>\n\n</think>\n\n"):
                                raise ValueError("Incorrect Qwen3 generation prefix")
                        prompts.append(prompt)
                        params.append(SamplingParams(temperature=batch["temperature"],
                                                     top_p=0.92 if batch["temperature"] else 1.0,
                                                     seed=row["seed"], max_tokens=batch["max_tokens"],
                                                     skip_special_tokens=not (oss and batch.get("reason", False))))
                    adapter = batch.get("adapter")
                    lora = None
                    if adapter:
                        name = Path(adapter).resolve().as_posix()
                        index = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16) + 1
                        lora = LoRARequest(name, index, name)
                    outputs = engine.generate(prompts, params, lora_request=lora, use_tqdm=False)
                    result = []
                    for output in outputs:
                        seq = output.outputs[0]
                        visible = seq.text
                        if oss and batch.get("reason"):
                            # Discard private analysis inside the model process.
                            _, marker, visible = visible.rpartition("<|channel|>final<|message|>")
                            visible = visible.removesuffix("<|return|>") if marker else ""
                        result.append(dict(text=visible.strip(), finish=seq.finish_reason, tokens=len(seq.token_ids)))
            except Exception:
                result = {"error": traceback.format_exc()}
            self.wfile.write((json.dumps(result) + "\n").encode())

    with socketserver.UnixStreamServer(str(address), Handler) as server:
        print(f"READY {args.role} {expected}", flush=True)
        server.ending = False
        try:
            while not server.ending:
                server.handle_request()
        finally:
            address.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
