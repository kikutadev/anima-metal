#!/usr/bin/env python3
"""Real Metal regression: alternate exact BF16 context cache references."""
import argparse,json,subprocess,tempfile
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
p.add_argument("binary",type=Path);p.add_argument("dit",type=Path)
a=p.parse_args()
cmd=[str(a.binary.resolve()),"predict-server",str(a.dit.resolve())]
rng=np.random.default_rng(83)
# Finite BF16 patterns, with different token lengths.
contexts=[(rng.normal(size=(t,1024)).astype("<f4").view("<u4")>>16).astype("<u2").tobytes() for t in (32,48,32)]
frames=[]
for i,w,h in [(0,128,128),(1,128,128),(0,128,128),(1,160,128),(2,128,128),(0,128,128),(2,128,128)]:
    frames.append((i,w,h,rng.normal(size=(16,h//8,w//8)).astype("<f4").tobytes()))
def run(reuse):
    with tempfile.TemporaryFile() as log:
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)
        try:
            assert proc.stdout.read(6)==b"ready\n"
            cache=[];out=[];saved=0
            for i,w,h,x in frames:
                ctx=contexts[i]
                slot=cache.index(i) if reuse and i in cache else None
                if slot is not None:saved+=len(ctx)
                head=dict(width=w,height=h,tokens=len(ctx)//2048,sigma=.5,context_slot=slot)
                proc.stdin.write(json.dumps(head).encode()+b"\n"+x+(ctx if slot is None else b""))
                proc.stdin.flush()
                y=proc.stdout.read(len(x));assert len(y)==len(x)
                assert np.isfinite(np.frombuffer(y,dtype="<f4")).all()
                out.append(y)
                if i in cache:cache.remove(i)
                cache.insert(0,i);del cache[2:]
            proc.stdin.close();assert proc.wait()==0
            log.seek(0);report=json.loads(log.read().decode().splitlines()[-1])
            assert report["omitted_context_bytes"]==saved
            return out,saved,report
        finally:
            if proc.poll() is None:proc.kill();proc.wait()
            proc.stdout.close()
base,_,_=run(False)
new,saved,report=run(True)
assert base==new
assert saved==229376, saved
print("PASS",len(new),"bit-exact predictions; omitted",saved,"bytes; report",report,flush=True)
# Invalid references must fail instead of reading a new full context or
# dereferencing an empty cache.
with tempfile.TemporaryFile() as log:
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)
    try:
        assert proc.stdout.read(6)==b"ready\n"
        frame=dict(width=128,height=128,tokens=32,sigma=.5,context_slot=0)
        proc.stdin.write(json.dumps(frame).encode()+b"\n"+frames[0][3]);proc.stdin.close()
        assert proc.wait()!=0
        log.seek(0);assert b"missing cached context slot" in log.read()
    finally:
        if proc.poll() is None:proc.kill();proc.wait()
        proc.stdout.close()
print("PASS missing slot rejected")
