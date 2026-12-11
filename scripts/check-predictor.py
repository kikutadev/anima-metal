#!/usr/bin/env python3
"""Real-model predictor regression against native one-step Euler."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np

def main():
    p=argparse.ArgumentParser()
    for field in ("binary","dit","qwen","qwen_tokenizer","t5_tokenizer"):
        p.add_argument(field,type=Path)
    p.add_argument("--adapter",type=Path,action="append",default=[])
    args=p.parse_args()
    binary=str(args.binary.resolve())
    flags=[flag for a in args.adapter for flag in (f"--lora={a.resolve()}","--lora-scale=0.8")]
    with tempfile.TemporaryDirectory(prefix="anima-predictor-qa-") as d:
        root=Path(d)
        def encode(text,name):
            src=root/(name+".txt");src.write_text(text)
            dest=root/(name+".bf16")
            subprocess.run([binary,"encode",str(args.qwen),str(args.dit),str(args.qwen_tokenizer),str(args.t5_tokenizer),str(src),str(dest),*flags],check=True,stdout=subprocess.DEVNULL)
            return dest
        a=encode("adult woman, silver hair, quiet garden","a")
        b=encode("low quality, blurry","b")
        c=encode("winter landscape, distant mountains","c")
        rng=np.random.default_rng(83)
        def latent(w,h):return rng.normal(size=(16,h//8,w//8)).astype("<f4")
        x=latent(256,256);y=latent(384,256)
        with (root/"predict.log").open("w+") as log:
            proc=subprocess.Popen([binary,"predict-server",str(args.dit),*flags],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)
            try:
                assert proc.stdout.read(6)==b"ready\n"
                def predict(ctx,raw,w,h):
                    context=ctx.read_bytes()
                    head=json.dumps(dict(width=w,height=h,tokens=len(context)//2048,sigma=1)).encode()+b"\n"
                    proc.stdin.write(head);proc.stdin.write(raw.tobytes());proc.stdin.write(context);proc.stdin.flush()
                    result=proc.stdout.read(raw.nbytes)
                    assert len(result)==raw.nbytes, "incomplete prediction"
                    return np.frombuffer(result,dtype="<f4").reshape(raw.shape)
                pa=predict(a,x,256,256);pb=predict(b,x,256,256)
                assert np.array_equal(pa,predict(a,x,256,256))
                pc=predict(c,x,256,256)
                assert not np.array_equal(pa,pb) and not np.array_equal(pa,pc)
                assert np.array_equal(pb,predict(b,x,256,256))
                py=predict(a,y,384,256)
                assert np.array_equal(pa,predict(a,x,256,256))
                proc.stdin.close();assert proc.wait()==0
                for label,ctx,raw,w,h,vel in [("a",a,x,256,256,pa),("b",b,x,256,256,pb),("geometry",a,y,384,256,py)]:
                    noise=root/(label+".noise");raw.tofile(noise)
                    out=root/(label+".f32")
                    subprocess.run([binary,"denoise",str(args.dit),str(ctx),str(w),str(h),"1","42",str(out),str(noise),"--preset=exact","--sampler=euler",*flags],check=True,stdout=subprocess.DEVNULL)
                    ref=np.fromfile(out,dtype="<f4").reshape(raw.shape)
                    result=raw-vel
                    max_error=float(np.abs(ref-result).max())
                    assert np.array_equal(ref,result),(label,max_error)
                    print(label,"exact equality",max_error,flush=True)
                log.seek(0);print(log.read(),flush=True)
            finally:
                if proc.poll() is None:
                    proc.terminate();proc.wait()
    print("PASS")

if __name__=="__main__":main()
