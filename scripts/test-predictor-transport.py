"""CPU-only transport regression using a real child process."""
import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(sys.argv[1]).resolve()))
from comfyui_anima_metal.predictor import Predictor
import json

child=r"""
import sys,json
r=sys.stdin.buffer;w=sys.stdout.buffer
w.write(b"ready\n");w.flush()
cache=[]
while line:=r.readline():
    h=json.loads(line)
    data=r.read(h["width"]*h["height"])
    slot=h.get("context_slot")
    if slot is None:
        ctx=r.read(h["tokens"]*1024*2)
        if ctx in cache:cache.remove(ctx)
    else:
        ctx=cache.pop(slot)
        assert len(ctx)==h["tokens"]*2048
    cache.insert(0,ctx);del cache[2:]
    w.write(data);w.flush()
"""
p=Predictor([sys.executable,"-c",child])
x=torch.arange(64,dtype=torch.float32).reshape(1,16,1,2,2)
ctx=torch.zeros(1,2,1024)
def reject(fn,kind):
    try:fn()
    except kind:return
    raise AssertionError("invalid request accepted")
reject(lambda:p.evaluate(x,1,ctx),RuntimeError)
with p.session():
    reject(lambda:p.session().__enter__(),RuntimeError)
    for bad in (float("nan"),float("inf"),-1,2):
        reject(lambda:p.evaluate(x,bad,ctx),ValueError)
    reject(lambda:p.evaluate(x[:,:,:,:,:1],1,ctx),ValueError)
    reject(lambda:p.evaluate(x*float("nan"),1,ctx),ValueError)
    reject(lambda:p.evaluate(x,1,ctx+float("inf")),ValueError)
    reject(lambda:p.evaluate(x,1,ctx[:,:,:10]),ValueError)
    assert torch.equal(p.evaluate(x,1,ctx),x)
    assert torch.equal(p.evaluate(x+1,0.5,ctx),x+1)
    for value in (1,0,1,2,0,2):
        assert torch.equal(p.evaluate(x,.5,ctx+value),x)
    assert len(p.contexts)==2
assert p.child is None and not p.contexts
print("PASS: session ownership, invalid frame rejection, two exact subprocess round trips and cleanup")
