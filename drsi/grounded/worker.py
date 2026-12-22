"""Serve single-token menu actions and natural replies using the same policy."""
import argparse
import json
import os
from pathlib import Path
import socketserver
import subprocess
import traceback
from functools import lru_cache

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=["doctor","reader"])
    parser.add_argument("gpu", type=int, choices=range(8))
    parser.add_argument("--fraction", type=float, required=True)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from ..benchmark import digest
    from .. import chat

    expected = subprocess.check_output(["nvidia-smi","-i",str(args.gpu),"--query-gpu=uuid","--format=csv,noheader"],text=True).strip().lower()
    if str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-") != expected.removeprefix("gpu-"):
        raise RuntimeError("CUDA device mismatch")
    doctor = args.role == "doctor"
    model = os.environ["DRSI_QWEN" if doctor else "DRSI_READER_MODEL"]
    tok = AutoTokenizer.from_pretrained(model)
    if doctor:
        chat.check(tok, [dict(role="system", content="S"), dict(role="user", content="U")])
    # gpt-oss-20b (r4 and earlier) answers in Harmony's final channel; the Qwen3-14B reader (r5) runs with
    # thinking disabled, so a "reason" request is answered directly.
    oss = json.loads((Path(model)/"config.json").read_text())["model_type"] == "gpt_oss"
    engine = LLM(model=model,max_model_len=2048 if doctor or oss else 4096,max_num_seqs=128,dtype="bfloat16",
                 gpu_memory_utilization=args.fraction,enable_lora=doctor,max_lora_rank=32,
                 generation_config="vllm",disable_log_stats=True)
    @lru_cache
    def allowed(alphabet):
        ids = [tok.encode(c,add_special_tokens=False) for c in alphabet]
        if any(len(v)!=1 for v in ids):
            raise ValueError("Each option must map to one token")
        return [v[0] for v in ids]

    def generate(req):
        adapter = req.get("adapter")
        lr = LoRARequest(adapter, int(digest(adapter)[:8],16)+1, adapter) if adapter else None
        prompts, params = [], []
        for r in req["rows"]:
            if doctor:
                p = chat.prompt(r["messages"])
            elif oss:
                p = tok.apply_chat_template(r["messages"], tokenize=False,add_generation_prompt=True,reasoning_effort="low")
                if not req.get("reason"):
                    p += "<|channel|>final<|message|>"
            else:
                p = tok.apply_chat_template(r["messages"], tokenize=False,add_generation_prompt=True,enable_thinking=False)
                if not p.endswith("<think>\n\n</think>\n\n"):
                    raise ValueError("Incorrect Qwen3 generation prefix")
            prompts.append(p)
            alphabet = req.get("alphabet")
            params.append(SamplingParams(seed=r["seed"],temperature=req["temperature"],top_p=1.0,
                          max_tokens=1 if alphabet else req["max_tokens"],
                          allowed_token_ids=allowed(alphabet) if alphabet else None,
                          skip_special_tokens=not (oss and req.get("reason",False))))
        result=engine.generate(prompts,params,lora_request=lr,use_tqdm=False)
        public=[]
        for output in result:
            seq=output.outputs[0]
            text=seq.text
            if oss and req.get("reason"):
                _,marker,text=text.rpartition("<|channel|>final<|message|>")
                text=text.removesuffix("<|return|>") if marker else ""
            item=dict(text=text.strip(),finish=seq.finish_reason,tokens=len(seq.token_ids))
            if req.get("ids"):
                item["ids"]=list(seq.token_ids)
            public.append(item)
        return public

    address=Path(os.environ["TMPDIR"])/os.environ["DRSI_RUN"]/(args.role+".sock")
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            try:
                request=json.loads(self.rfile.readline())
                if request=="info":
                    result=dict(pid=os.getpid(),gpu=args.gpu,model=model)
                elif request=="end":
                    self.server.finished=True
                    result="closing"
                else:
                    result=generate(request)
            except Exception:
                result=dict(error=traceback.format_exc())
            self.wfile.write((json.dumps(result)+"\n").encode())
    with socketserver.UnixStreamServer(str(address),Handler) as srv:
        srv.finished=False
        print("READY",args.role,args.gpu,flush=True)
        try:
            while not srv.finished:
                srv.handle_request()
        finally:
            address.unlink(missing_ok=True)

if __name__=="__main__":
    main()
