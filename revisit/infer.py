"""Use a private, single-device grounded worker. No labels in the RPC."""
from pathlib import Path
from hashlib import sha256
import json, os, socket, time
OUT = Path(os.environ['OUT'])
def key(*parts):
    return int.from_bytes(sha256(str(parts).encode()).digest()[:4], 'big')
def rpc(b,job):
    path = Path(os.environ["TMPDIR"])/f"rev27-{b}b"/"doctor.sock"
    with socket.socket(socket.AF_UNIX) as s:
        s.settimeout(2400)
        s.connect(str(path))
        s.sendall((json.dumps(job)+"\n").encode())
        v=json.loads(s.makefile("rb").readline())
    if isinstance(v,dict) and 'error' in v: raise RuntimeError(v)
    return v
def decode(b, prompts, seed, temperature=.0, limit=128, alphabet=None, adapter=None):
    rows=[dict(messages=[dict(role='user',content=p)],seed=key(seed,i)) for i,p in enumerate(prompts)]
    return rpc(b,dict(rows=rows,temperature=temperature,max_tokens=limit,alphabet=alphabet,adapter=adapter))
