#!/usr/bin/env python3
"""Real exact predictor comparison across token lengths and padding."""
import argparse,json,subprocess,tempfile
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
for k in ("baseline","candidate","dit"):p.add_argument(k)
a=p.parse_args()
rng=np.random.default_rng(901)
contexts=[]
for length,active in [(32,32),(96,39),(64,64)]:
    x=np.zeros((length,1024),dtype="<f4")
    x[:active]=rng.normal(0,.1,(active,1024))
    contexts.append((x.view("<u4")>>16).astype("<u2"))
frames=[]
for i,w,h in [(0,128,128),(1,128,128),(0,128,128),(2,128,128),(1,128,128),(2,160,128),(0,160,128)]:
    ctx=contexts[i]
    x=rng.normal(0,.5,(16,h//8,w//8)).astype("<f4")
    header=dict(width=w,height=h,tokens=len(ctx),sigma=.5)
    frames.append((json.dumps(header).encode()+b"\n"+x.tobytes()+ctx.tobytes(),x.nbytes))
def run(binary):
    with tempfile.TemporaryFile() as log:
        proc=subprocess.Popen([binary,"predict-server",a.dit],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)
        try:
            assert proc.stdout.read(6)==b"ready\n"
            out=[]
            for packet,n in frames:
                proc.stdin.write(packet);proc.stdin.flush()
                y=proc.stdout.read(n)
                assert len(y)==n and np.isfinite(np.frombuffer(y,"<f4")).all()
                out.append(y)
            proc.stdin.close();assert proc.wait()==0
            log.seek(0);report=json.loads(log.read().decode().splitlines()[-1])
            return out,report
        finally:
            if proc.poll() is None:proc.kill();proc.wait()
            proc.stdout.close()
base,_=run(a.baseline)
new,report=run(a.candidate)
assert base==new
assert report["geometry_builds"]==2 and report["geometry_growths"]==1,report
print("PASS seven bit-exact predictions, geometry builds 7 -> 2, one token scratch growth",report)
