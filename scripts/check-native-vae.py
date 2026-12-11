#!/usr/bin/env python3
"""Exact raw RGB batch/single parity, old normalized PNG parity and preflight."""
import argparse,json,subprocess,tempfile
from pathlib import Path
import numpy as np
from PIL import Image
p=argparse.ArgumentParser()
for name in ("baseline","candidate","vae"):p.add_argument(name)
p.add_argument("--width",type=int,default=384);p.add_argument("--height",type=int,default=512)
a=p.parse_args()
h,w=a.height//8,a.width//8
rng=np.random.default_rng(734)
# BF16-exact normalized values, then the same F32 affine transform.
raw=rng.normal(0,.5,(2,16,h,w)).astype("<f4")
raw=((raw.view("<u4")>>16)<<16).view("<f4")
mean=np.array([-.7571,-.7089,-.9113,.1075,-.1745,.9653,-.1517,1.5508,.4134,-.0715,.5517,-.3632,-.1922,-.9497,.2503,-.2921],dtype="<f4")[None,:,None,None]
std=np.array([2.8184,1.4541,2.3275,2.6558,1.2196,1.7708,2.6052,2.0743,3.2687,2.1526,2.8652,1.5579,1.6382,1.1253,2.8251,1.916],dtype="<f4")[None,:,None,None]
unnormalized=raw*std+mean
def run(exe,mode,source,output,count=None,ok=True):
    cmd=[exe,mode,a.vae,str(source),str(a.width),str(a.height)]
    if count is not None:cmd.append(str(count))
    cmd.extend((str(output),"--vae-reuse"))
    r=subprocess.run(cmd,capture_output=True,text=True)
    assert (r.returncode==0)==ok,r.stderr[-2000:]
    return json.loads(r.stdout) if ok else None
with tempfile.TemporaryDirectory() as d:
    d=Path(d)
    batch=d/"batch.f32";unnormalized.tofile(batch)
    report=run(a.candidate,"decode-batch",batch,d/"rgb.f32",2)
    rgb=np.fromfile(d/"rgb.f32",dtype="<f4").reshape(2,a.height,a.width,3)
    assert np.isfinite(rgb).all() and rgb.min()>=0 and rgb.max()<=1
    loads=0
    for i in range(2):
        source=d/f"input{i}.f32";unnormalized[i].tofile(source)
        single=d/f"single{i}.f32"
        loads+=run(a.candidate,"decode-batch",source,single,1)["weight_loads"]
        assert np.array_equal(np.fromfile(single,dtype="<f4").reshape(rgb[i].shape),rgb[i])
        norm=d/f"norm{i}.f32";raw[i].tofile(norm)
        old=d/f"old{i}.png";new=d/f"new{i}.png"
        run(a.baseline,"decode",norm,old)
        run(a.candidate,"decode",norm,new)
        old_rgb=np.array(Image.open(old))
        assert np.array_equal(old_rgb,np.array(Image.open(new)))
        assert np.array_equal(old_rgb,np.floor(rgb[i]*255+.5).astype(np.uint8))
    assert report["weight_loads"]<loads,report
    for bad in (np.zeros(1,dtype="<f4"),np.full(raw.shape,np.nan,dtype="<f4")):
        path=d/"bad.f32";bad.tofile(path);dest=d/"bad-rgb.f32"
        run(a.candidate,"decode-batch",path,dest,2,ok=False);assert not dest.exists()
    print("PASS two raw images exact vs single and old normalized PNG; weight loads",loads,"->",report["weight_loads"],"hits",report["weight_cache_hits"],"batch seconds",report["seconds"],flush=True)
