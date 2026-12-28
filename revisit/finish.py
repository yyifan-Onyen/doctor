"""Stop the single private RPC worker recorded for this run, after verifying ownership."""
from .infer import rpc,OUT
import os,sys
b=int(sys.argv[1])
assert b in (4,8)
g=4 if b==4 else 5
info=rpc(b,'info')
pid=int((OUT/f'start{g}.pid').read_text())
assert info['pid']==pid and info['gpu']==g and info['model']==os.environ['DRSI_QWEN']
assert f'drsi.grounded.worker'.encode() in open(f'/proc/{pid}/cmdline','rb').read()
print(info,rpc(b,'end'))
