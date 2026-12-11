#!/usr/bin/env python3
"""Real DiT load-time adapter packing regression, baseline/candidate ABBA."""
import argparse,hashlib,json,subprocess,tempfile,time
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
for key in ("baseline","candidate","dit","report"):p.add_argument(key)
p.add_argument("adapters",nargs="+")
a=p.parse_args()
rng=np.random.default_rng(317)
x=rng.normal(0,.5,(16,16,16)).astype("<f4")
ctx=(rng.normal(0,.1,(32,1024)).astype("<f4").view("<u4")>>16).astype("<u2")
packet=json.dumps(dict(width=128,height=128,tokens=32,sigma=.5)).encode()+b"\n"+x.tobytes()+ctx.tobytes()
rows=[]
for binary in (a.baseline,a.candidate,a.candidate,a.baseline):
    cmd=[binary,"predict-server",a.dit,*[s for i,f in enumerate(a.adapters) for s in (f"--lora={f}",f"--lora-scale={.35 if i==0 else -.25}")]]
    with tempfile.TemporaryFile() as log:
        t=time.monotonic()
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)
        try:
            assert proc.stdout.read(6)==b"ready\n"
            ready=time.monotonic()
            proc.stdin.write(packet);proc.stdin.flush()
            output=proc.stdout.read(x.nbytes)
            assert len(output)==x.nbytes and np.isfinite(np.frombuffer(output,"<f4")).all()
            done=time.monotonic()
            proc.stdin.close();assert proc.wait()==0
            log.seek(0);diagnostics=log.read().decode()
            row=dict(binary=binary,ready=ready-t,first_prediction=done-ready,sha256=hashlib.sha256(output).hexdigest(),diagnostics=diagnostics)
            rows.append(row);print(row,flush=True)
        finally:
            if proc.poll() is None:proc.kill();proc.wait()
            proc.stdout.close()
    Path(a.report).write_text(json.dumps(rows,indent=2)+"\n")
assert len({r["sha256"] for r in rows})==1
print("PASS real active LoRA stack identical")
